"""Distribution shift (PSI) and world-model residual drift detection."""

from __future__ import annotations

import numpy as np

from aether.core.configuration import KnowledgeConfig
from aether.core.types import DriftReport, SignalDataset


def _compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 8) -> float:
    """Population Stability Index (PSI) between baseline and evaluation arrays."""
    if len(expected) < 10 or len(actual) < 10 or np.std(expected) < 1e-12:
        return 0.0
    quantiles = np.linspace(0.0, 100.0, bins + 1)
    edges = np.percentile(expected, quantiles)
    edges[0] = -np.inf
    edges[-1] = np.inf
    # Deduplicate edges if tied values occur
    edges = np.unique(edges)
    if len(edges) < 3:
        return 0.0
    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)
    exp_pct = np.clip(exp_counts / max(len(expected), 1), 1e-4, 1.0)
    act_pct = np.clip(act_counts / max(len(actual), 1), 1e-4, 1.0)
    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return max(0.0, psi)


def detect_distribution_and_model_drift(
    dataset: SignalDataset,
    diagnostics: dict[str, np.ndarray],
    reference_end_idx: int,
    config: KnowledgeConfig | None = None,
) -> DriftReport:
    """Evaluate covariate PSI and world-model prediction error drift on post-reference window."""
    cfg = config or KnowledgeConfig()
    df = dataset.dataframe
    cols = dataset.signal_columns
    lag = int(diagnostics["lag_offset"][0])
    z_res = diagnostics["z_residuals"]

    ref_end = min(max(reference_end_idx, lag + 30), len(df) - 10)
    ref_slice = max(15, ref_end - lag)

    psi_by_var: dict[str, float] = {}
    for col in cols:
        arr = df[col].to_numpy(dtype=float)
        psi_by_var[col] = round(_compute_psi(arr[:ref_end], arr[ref_end:]), 4)

    psi_max = max(psi_by_var.values(), default=0.0)
    affected = [v for v, p in psi_by_var.items() if p >= cfg.psi_drift_threshold]

    ref_rms = float(np.sqrt(np.mean(z_res[:ref_slice] ** 2))) + 1e-6
    eval_res = z_res[ref_slice:]
    eval_rms = float(np.sqrt(np.mean(eval_res ** 2))) if len(eval_res) > 0 else ref_rms
    rmse_ratio = eval_rms / ref_rms

    drift_detected = (psi_max >= cfg.psi_drift_threshold) or (
        rmse_ratio >= cfg.rmse_degradation_ratio
    )

    if rmse_ratio >= cfg.rmse_degradation_ratio and psi_max >= cfg.psi_drift_threshold:
        rec = (
            "Distribution shift and prediction error inflation detected; "
            "hold knowledge promotion for root-cause verification or rollback/retrain on verified regime."
        )
    elif rmse_ratio >= cfg.rmse_degradation_ratio:
        rec = (
            "World-model residual inflation detected without wide covariate shift; "
            "investigate equipment degradation or sensor drift before model update."
        )
    elif psi_max >= cfg.psi_drift_threshold:
        rec = (
            "Covariate regime shift detected with stable residual physics; "
            "candidate for controlled incremental calibration."
        )
    else:
        rec = "System distribution and model residuals remain stationary; safe to maintain/promote."

    return DriftReport(
        drift_detected=drift_detected,
        psi_max=round(psi_max, 4),
        psi_by_variable=psi_by_var,
        rmse_ratio=round(rmse_ratio, 4),
        affected_variables=affected,
        recommendation=rec,
    )
