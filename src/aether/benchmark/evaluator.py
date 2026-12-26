"""Ground-truth benchmark suite evaluating all 7 JK AETHER capabilities."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from pydantic import BaseModel


def _adjusted_rand_score(labels_true: list[int], labels_pred: list[int]) -> float:
    """Exact Hubert-Arabie Adjusted Rand Index in pure NumPy."""
    n = len(labels_true)
    if n < 2:
        return 1.0
    t_vals = {v: i for i, v in enumerate(set(labels_true))}
    p_vals = {v: i for i, v in enumerate(set(labels_pred))}
    cont = np.zeros((len(t_vals), len(p_vals)), dtype=float)
    for t, p in zip(labels_true, labels_pred):
        cont[t_vals[t], p_vals[p]] += 1.0

    def _comb2(arr: np.ndarray) -> float:
        return float(np.sum(arr * (arr - 1.0) / 2.0))

    sum_comb = _comb2(cont)
    sum_rows = _comb2(np.sum(cont, axis=1))
    sum_cols = _comb2(np.sum(cont, axis=0))
    total_comb = n * (n - 1.0) / 2.0
    expected = (sum_rows * sum_cols) / max(total_comb, 1.0)
    max_idx = 0.5 * (sum_rows + sum_cols)
    denom = max_idx - expected
    if abs(denom) < 1e-12:
        return 1.0 if sum_comb == expected else 0.0
    return float((sum_comb - expected) / denom)

from aether.core.configuration import AetherConfig
from aether.core.orchestration import AetherInvestigationEngine
from aether.core.types import HypothesisCategory, VerificationStatus
from aether.environments.industrial_plant.simulator import (
    FaultScenario,
    IndustrialPlantSimulator,
    PlantSimulationConfig,
)
from aether.knowledge.versioning import KnowledgeStore


class ScenarioBenchmarkResult(BaseModel):
    scenario: str
    true_fault_category: str | None
    predicted_fault_category: str | None
    top1_hypothesis_prob: float | None
    hypothesis_correct: bool | None
    anomaly_precision: float
    anomaly_recall: float
    anomaly_f1: float
    detection_delay_steps: int | None
    causal_edge_precision: float
    causal_edge_recall: float
    causal_edge_f1: float
    entity_ari: float
    world_model_selected: str
    world_model_rmse: float
    baseline_rmse: float
    world_model_r2: float
    coverage_90: float
    top_eig_nats: float
    drift_detected: bool
    audit_status: str


class FullBenchmarkReport(BaseModel):
    scenarios: list[ScenarioBenchmarkResult]
    mean_causal_f1: float
    mean_anomaly_f1: float
    hypothesis_accuracy: float
    mean_world_model_r2: float
    rollback_verified: bool
    overall_passed: bool


def _evaluate_causal_pairs(
    discovered_edges: list[tuple[str, str]],
    true_edges: list[tuple[str, str, int]],
) -> tuple[float, float, float]:
    disc_set = set(discovered_edges)
    true_set = {(s, t) for s, t, _ in true_edges}
    tp = len(disc_set & true_set)
    prec = tp / len(disc_set) if disc_set else 0.0
    rec = tp / len(true_set) if true_set else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return round(prec, 4), round(rec, 4), round(f1, 4)


def _evaluate_anomaly_mask(
    n_steps: int,
    episodes: list,
    fault_start: int | None,
    fault_end: int | None,
    eval_start: int,
) -> tuple[float, float, float, int | None]:
    pred_mask = np.zeros(n_steps, dtype=bool)
    for ep in episodes:
        pred_mask[ep.start_idx : ep.end_idx + 1] = True

    true_mask = np.zeros(n_steps, dtype=bool)
    if fault_start is not None and fault_end is not None:
        true_mask[fault_start : fault_end + 1] = True

    # Evaluate on post-training region
    p = pred_mask[eval_start:]
    t = true_mask[eval_start:]
    tp = int(np.sum(p & t))
    fp = int(np.sum(p & ~t))
    fn = int(np.sum(~p & t))

    if fault_start is None:
        # Healthy baseline: 1.0 precision/recall if zero false alarms
        fp_rate = fp / max(len(p), 1)
        score = max(0.0, 1.0 - fp_rate * 10.0)
        return round(score, 4), 1.0, round(score, 4), None

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    # Detection delay: first anomalous episode overlapping or starting after fault_start - 5
    delay: int | None = None
    for ep in episodes:
        if ep.end_idx >= fault_start:
            delay = max(0, ep.start_idx - fault_start)
            break
    return round(prec, 4), round(rec, 4), round(f1, 4), delay


def run_industrial_benchmark(seed: int = 42) -> FullBenchmarkReport:
    """Execute end-to-end discovery & fault-diagnosis benchmark across all 5 plant scenarios."""
    scenarios = [
        FaultScenario.HEALTHY_BASELINE,
        FaultScenario.SENSOR_DRIFT,
        FaultScenario.EQUIPMENT_DEGRADATION,
        FaultScenario.OPERATING_REGIME_SHIFT,
        FaultScenario.STRUCTURAL_COUPLING_CHANGE,
    ]

    results: list[ScenarioBenchmarkResult] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        store = KnowledgeStore(Path(tmpdir))
        cfg = AetherConfig(random_seed=seed)
        engine = AetherInvestigationEngine(config=cfg, knowledge_store=store)

        baseline_version_id: str | None = None
        last_version_id: str | None = None

        for scen in scenarios:
            sim = IndustrialPlantSimulator(
                PlantSimulationConfig(
                    n_steps=820,
                    seed=seed,
                    scenario=scen,
                    fault_start_step=560,
                    fault_magnitude=1.0,
                    include_metadata_hints=False,  # Fully blinded variable roles & units!
                )
            )
            dataset, gt = sim.simulate()
            report = engine.run_investigation(
                dataset,
                reference_end_idx=520,
                sandbox_simulator=sim,
                execute_top_experiment=True,
                promote_knowledge=True,
            )

            # 1. Entity ARI
            var_order = sorted(dataset.signal_columns)
            true_lbl_map = {
                v: idx
                for idx, (_, vars_in_unit) in enumerate(gt.true_subsystems.items())
                for v in vars_in_unit
            }
            pred_lbl_map = {
                v: idx
                for idx, ent in enumerate(report.system_graph.entities)
                for v in ent.variables
            }
            ari = float(
                _adjusted_rand_score(
                    [true_lbl_map[v] for v in var_order],
                    [pred_lbl_map[v] for v in var_order],
                )
            )

            # 2. World model metrics
            sel = next(c for c in report.world_model.candidates if c.is_selected)
            base = next(
                c for c in report.world_model.candidates if c.model_name == "PersistenceBaseline"
            )

            # 3. Causal metrics
            c_prec, c_rec, c_f1 = _evaluate_causal_pairs(
                [(e.source, e.target) for e in report.causal_graph.edges],
                gt.true_causal_edges,
            )

            # 4. Anomaly metrics
            a_prec, a_rec, a_f1, delay = _evaluate_anomaly_mask(
                n_steps=dataset.n_samples,
                episodes=report.anomalies,
                fault_start=gt.fault_start_step,
                fault_end=gt.fault_end_step,
                eval_start=520,
            )

            # 5. Hypothesis accuracy
            pred_cat: str | None = None
            top_prob: float | None = None
            hyp_ok: bool | None = None
            if gt.true_fault_category is not None:
                if report.hypotheses:
                    pred_cat = report.hypotheses[0].category.value
                    top_prob = report.hypotheses[0].posterior_probability
                    hyp_ok = pred_cat == gt.true_fault_category.value
                else:
                    hyp_ok = False

            if report.knowledge_version is not None:
                if baseline_version_id is None:
                    baseline_version_id = report.knowledge_version.version_id
                last_version_id = report.knowledge_version.version_id

            top_eig = (
                report.recommended_experiments[0].expected_information_gain
                if report.recommended_experiments
                else 0.0
            )

            results.append(
                ScenarioBenchmarkResult(
                    scenario=scen.value,
                    true_fault_category=gt.true_fault_category.value if gt.true_fault_category else None,
                    predicted_fault_category=pred_cat,
                    top1_hypothesis_prob=top_prob,
                    hypothesis_correct=hyp_ok,
                    anomaly_precision=a_prec,
                    anomaly_recall=a_rec,
                    anomaly_f1=a_f1,
                    detection_delay_steps=delay,
                    causal_edge_precision=c_prec,
                    causal_edge_recall=c_rec,
                    causal_edge_f1=c_f1,
                    entity_ari=round(ari, 4),
                    world_model_selected=sel.model_name,
                    world_model_rmse=sel.rmse,
                    baseline_rmse=base.rmse,
                    world_model_r2=sel.r2,
                    coverage_90=sel.coverage_90,
                    top_eig_nats=round(top_eig, 4),
                    drift_detected=bool(report.drift_report and report.drift_report.drift_detected),
                    audit_status=report.audit_report.status.value,
                )
            )

        # Verify Knowledge Rollback works cleanly
        rollback_ok = False
        if baseline_version_id and last_version_id and baseline_version_id != last_version_id:
            restored = store.rollback(
                baseline_version_id,
                reason="Benchmark verification rollback to healthy baseline version",
            )
            rollback_ok = (
                restored.status == VerificationStatus.VALIDATED
                and restored.parent_version_id == baseline_version_id
            )

    fault_hyps = [r.hypothesis_correct for r in results if r.hypothesis_correct is not None]
    hyp_acc = float(np.mean(fault_hyps)) if fault_hyps else 0.0
    mean_c_f1 = float(np.mean([r.causal_edge_f1 for r in results]))
    mean_a_f1 = float(np.mean([r.anomaly_f1 for r in results if r.true_fault_category is not None]))
    mean_r2 = float(np.mean([r.world_model_r2 for r in results]))

    overall_passed = (
        mean_c_f1 >= 0.50
        and mean_a_f1 >= 0.70
        and hyp_acc >= 0.75
        and mean_r2 >= 0.75
        and rollback_ok
    )

    return FullBenchmarkReport(
        scenarios=results,
        mean_causal_f1=round(mean_c_f1, 4),
        mean_anomaly_f1=round(mean_a_f1, 4),
        hypothesis_accuracy=round(hyp_acc, 4),
        mean_world_model_r2=round(mean_r2, 4),
        rollback_verified=rollback_ok,
        overall_passed=overall_passed,
    )
