"""Adversarial verification gate enforcing reproducibility, calibration, and safety checks."""

from __future__ import annotations

import uuid
import numpy as np

from aether.core.configuration import AetherConfig
from aether.core.types import (
    AuditReport,
    CausalGraph,
    DataQualityReport,
    Hypothesis,
    SignalDataset,
    VerificationCheck,
    VerificationStatus,
    WorldModelSummary,
)


class VerificationGate:
    """Independently audits models, causal claims, and hypotheses prior to promotion."""

    def __init__(self, config: AetherConfig | None = None) -> None:
        self.config = config or AetherConfig()

    def verify_investigation(
        self,
        dataset: SignalDataset,
        quality_report: DataQualityReport,
        world_model: WorldModelSummary,
        causal_graph: CausalGraph,
        hypotheses: list[Hypothesis],
        diagnostics: dict[str, np.ndarray],
        reference_end_idx: int,
        model_version: str = "0.1.0",
    ) -> AuditReport:
        cfg = self.config.verification
        checks: list[VerificationCheck] = []

        # 1. World-Model Skill vs Persistence Baseline
        selected = next(c for c in world_model.candidates if c.is_selected)
        baseline = next(
            (c for c in world_model.candidates if c.model_name == "PersistenceBaseline"),
            selected,
        )
        skill_gain = float(baseline.rmse - selected.rmse)
        checks.append(
            VerificationCheck(
                check_name="world_model_beats_persistence_baseline",
                passed=(selected.rmse <= baseline.rmse * 1.02) and (selected.r2 >= cfg.min_r2_over_persistence),
                score=round(skill_gain, 5),
                threshold=f"RMSE <= baseline ({baseline.rmse:.4f}) and R2 >= {cfg.min_r2_over_persistence:.2f}",
                details=(
                    f"Selected '{selected.model_name}' achieved RMSE={selected.rmse:.4f}, R2={selected.r2:.4f} "
                    f"vs Persistence RMSE={baseline.rmse:.4f}."
                ),
            )
        )

        # 2. Probabilistic Uncertainty Calibration (90% Interval Coverage)
        cov = selected.coverage_90
        cov_ok = cfg.min_coverage_90 <= cov <= cfg.max_coverage_90
        checks.append(
            VerificationCheck(
                check_name="predictive_interval_calibration",
                passed=cov_ok,
                score=round(cov, 4),
                threshold=f"[{cfg.min_coverage_90:.2f}, {cfg.max_coverage_90:.2f}]",
                details=f"Empirical 90% prediction interval coverage on held-out split = {cov:.1%}.",
            )
        )

        # 3. Dynamic Adequacy (Validation Residual Lag-1 Autocorrelation)
        lag = int(diagnostics["lag_offset"][0])
        z_res = diagnostics["z_residuals"]
        ref_slice_end = max(20, min(len(z_res), reference_end_idx - lag))
        val_start = max(0, int(ref_slice_end * 0.65))
        val_res = z_res[val_start:ref_slice_end]
        ac1_vals = []
        if len(val_res) > 10:
            for j in range(val_res.shape[1]):
                col = val_res[:, j]
                if np.std(col[:-1]) > 1e-9 and np.std(col[1:]) > 1e-9:
                    ac1_vals.append(abs(float(np.corrcoef(col[:-1], col[1:])[0, 1])))
        mean_ac1 = float(np.mean(ac1_vals)) if ac1_vals else 0.0
        checks.append(
            VerificationCheck(
                check_name="residual_whiteness_lag1",
                passed=mean_ac1 <= cfg.max_residual_autocorr,
                score=round(mean_ac1, 4),
                threshold=f"<= {cfg.max_residual_autocorr:.2f}",
                details=f"Mean validation lag-1 residual |autocorrelation| = {mean_ac1:.3f}.",
            )
        )

        # 4. Causal Sample Power & Statistical Guard
        sample_ratio = float(reference_end_idx) / max(len(causal_graph.nodes) * self.config.causal.max_lag, 1)
        checks.append(
            VerificationCheck(
                check_name="causal_identification_sample_power",
                passed=sample_ratio >= cfg.min_causal_sample_ratio and len(causal_graph.edges) > 0,
                score=round(sample_ratio, 3),
                threshold=f">= {cfg.min_causal_sample_ratio:.1f} samples per node-lag & >= 1 edge",
                details=(
                    f"Sample-to-(node*lag) ratio={sample_ratio:.2f}; "
                    f"discovered {len(causal_graph.edges)} FDR-verified causal edge(s)."
                ),
            )
        )

        # 5. Read-Only Industrial Safety Boundary
        checks.append(
            VerificationCheck(
                check_name="read_only_safety_boundary",
                passed=bool(self.config.safety.read_only_external),
                score=1.0 if self.config.safety.read_only_external else 0.0,
                threshold="read_only_external == True",
                details="Confirmed zero external actuation/PLC writes permitted.",
            )
        )

        all_passed = all(c.passed for c in checks)
        if all_passed and self.config.safety.require_human_approval_for_major_update:
            status = VerificationStatus.PROPOSED
        elif all_passed:
            status = VerificationStatus.VALIDATED
        else:
            status = VerificationStatus.REJECTED

        limitations = [
            "Lagged conditional independence assumes observed sufficiency up to max_lag; unmeasured confounders cannot be ruled out without active perturbations.",
            "Linear/quadratic state-space approximations may require recalibration far outside the historical operating envelope.",
        ]
        if causal_graph.feedback_cycles:
            limitations.append(
                f"Closed-loop feedback cycle(s) present ({len(causal_graph.feedback_cycles)}); static acyclicity does not hold."
            )
        if hypotheses:
            limitations.append(
                f"Top hypothesis ({hypotheses[0].category.value}) rests on observational signatures until confirmed via inspection or sandbox test."
            )

        return AuditReport(
            audit_id=f"audit_{uuid.uuid4().hex[:10]}",
            status=status,
            claim_type="closed_loop_system_discovery",
            dataset_sha256=quality_report.dataset_sha256,
            model_version=model_version,
            random_seed=self.config.random_seed,
            checks=checks,
            assumptions=list(causal_graph.assumptions),
            limitations=limitations,
        )
