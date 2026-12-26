"""Data validation, timestamp alignment, statistical profiling, and variable role inference."""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

from aether.core.exceptions import InsufficientDataError
from aether.core.types import (
    DataQualityReport,
    SignalDataset,
    SignalProfile,
    VariableRole,
    VariableType,
)


def _infer_variable_type(series: pd.Series) -> VariableType:
    clean = series.dropna().to_numpy(dtype=float)
    unique_vals = np.unique(clean)
    if len(unique_vals) <= 2 and set(np.round(unique_vals, 6)).issubset({0.0, 1.0}):
        return VariableType.BINARY
    if len(unique_vals) <= 10 and np.allclose(clean, np.round(clean)):
        return VariableType.DISCRETE
    diffs = np.diff(clean)
    if len(diffs) > 10 and np.all(diffs >= -1e-9) and np.sum(diffs > 0) > 0.5 * len(diffs):
        return VariableType.COUNTER
    return VariableType.CONTINUOUS


def _infer_variable_role(
    name: str,
    series: pd.Series,
    dataset: SignalDataset,
) -> VariableRole:
    if name in dataset.setpoint_variables:
        return VariableRole.SETPOINT
    if name in dataset.control_variables:
        return VariableRole.CONTROL_ACTUATOR
    lower = name.lower()
    if any(tok in lower for tok in ("setpoint", "_sp", "target")):
        return VariableRole.SETPOINT
    if any(tok in lower for tok in ("valve", "cmd", "speed", "actuator", "control")):
        return VariableRole.CONTROL_ACTUATOR
    if any(tok in lower for tok in ("ambient", "inlet", "feed_temp", "disturb")):
        return VariableRole.DISTURBANCE_PROXY
    if any(tok in lower for tok in ("kpi", "efficiency", "yield", "vibration")):
        return VariableRole.DERIVED_KPI
    clean = series.dropna().to_numpy(dtype=float)
    if len(clean) >= 20:
        # Stepwise piecewise-constant signals behave like setpoints
        diffs = np.abs(np.diff(clean))
        near_zero_ratio = float(np.mean(diffs < 1e-6))
        if near_zero_ratio > 0.75:
            return VariableRole.SETPOINT
    return VariableRole.OBSERVED_STATE


def _safe_adf_test(values: np.ndarray) -> tuple[bool, float]:
    if len(values) < 25 or np.std(values) < 1e-10:
        return True, 0.0
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = adfuller(values, autolag="AIC")
        pval = float(res[1])
        return pval < 0.05, pval
    except Exception:
        return False, 1.0


def validate_and_align(
    dataset: SignalDataset,
) -> tuple[SignalDataset, DataQualityReport]:
    """Validate timestamps, profile every signal, and return a clean aligned dataset."""
    df = dataset.dataframe.copy()
    if len(df) < 30:
        raise InsufficientDataError(
            f"Dataset '{dataset.dataset_id}' has only {len(df)} samples; >= 30 required."
        )

    ts_col = dataset.timestamp_col
    cadence_seconds = float(dataset.metadata.get("cadence_seconds", 1.0))
    regularity = 1.0
    global_warnings: list[str] = []

    if ts_col in df.columns:
        parsed_ts = pd.to_datetime(df[ts_col], errors="coerce", utc=True)
        if parsed_ts.isna().any():
            global_warnings.append("Some timestamps failed ISO parsing; falling back to row index order.")
        else:
            order = np.argsort(parsed_ts.to_numpy())
            df = df.iloc[order].reset_index(drop=True)
            parsed_ts = parsed_ts.iloc[order].reset_index(drop=True)
            deltas = parsed_ts.diff().dt.total_seconds().dropna()
            if len(deltas) > 0 and deltas.median() > 0:
                cadence_seconds = float(deltas.median())
                tol = 0.05 * cadence_seconds + 1e-6
                regularity = float(np.mean(np.abs(deltas - cadence_seconds) <= tol))
                if regularity < 0.90:
                    global_warnings.append(
                        f"Irregular sampling cadence detected (regularity={regularity:.2f})."
                    )
    else:
        df[ts_col] = pd.RangeIndex(start=0, stop=len(df))

    signal_cols = [c for c in df.columns if c != ts_col]
    if len(signal_cols) < 2:
        raise InsufficientDataError("At least 2 signal variables are required for discovery.")

    profiles: list[SignalProfile] = []
    missing_fractions: list[float] = []

    for col in signal_cols:
        raw_series = pd.to_numeric(df[col], errors="coerce")
        n_total = len(raw_series)
        n_missing = int(raw_series.isna().sum())
        miss_frac = float(n_missing / max(n_total, 1))
        missing_fractions.append(miss_frac)

        filled = raw_series.interpolate(method="linear", limit_direction="both").ffill().bfill()
        df[col] = filled
        arr = filled.to_numpy(dtype=float)

        diffs = np.abs(np.diff(arr))
        flat_frac = float(np.mean(diffs < 1e-9)) if len(diffs) > 0 else 0.0

        q25, q50, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
        iqr = float(q75 - q25)
        if iqr > 1e-12:
            outliers = int(np.sum((arr < q25 - 2.5 * iqr) | (arr > q75 + 2.5 * iqr)))
        else:
            outliers = 0

        is_stat, adf_p = _safe_adf_test(arr)
        col_warnings: list[str] = []
        if miss_frac > 0.05:
            col_warnings.append(f"High missingness ({miss_frac:.1%}).")
        if flat_frac > 0.50:
            col_warnings.append(f"High flatline/stuck-sensor fraction ({flat_frac:.1%}).")
        if np.std(arr) < 1e-9:
            col_warnings.append("Near-zero variance signal.")

        quality = float(
            np.clip(
                1.0 - 0.5 * miss_frac - 0.35 * max(0.0, flat_frac - 0.25) - 0.15 * min(1.0, outliers / max(n_total, 1) * 5.0),
                0.0,
                1.0,
            )
        )

        profiles.append(
            SignalProfile(
                name=col,
                variable_type=_infer_variable_type(filled),
                inferred_role=_infer_variable_role(col, filled, dataset),
                unit=dataset.units.get(col, ""),
                n_samples=n_total,
                missing_fraction=round(miss_frac, 6),
                flatline_fraction=round(flat_frac, 6),
                outlier_count=outliers,
                mean=float(np.mean(arr)),
                std=float(np.std(arr)),
                min_val=float(np.min(arr)),
                max_val=float(np.max(arr)),
                median=float(q50),
                iqr=iqr,
                is_stationary=is_stat,
                adf_pvalue=round(adf_p, 6),
                quality_score=round(quality, 4),
                warnings=col_warnings,
            )
        )

    cleaned_dataset = dataset.copy_with_df(df)
    total_missing = float(np.mean(missing_fractions)) if missing_fractions else 0.0
    overall_quality = float(
        np.clip(
            0.5 * regularity + 0.5 * float(np.mean([p.quality_score for p in profiles])),
            0.0,
            1.0,
        )
    )

    report = DataQualityReport(
        dataset_id=cleaned_dataset.dataset_id,
        dataset_sha256=cleaned_dataset.sha256(),
        n_samples=len(df),
        n_variables=len(signal_cols),
        cadence_seconds=round(cadence_seconds, 4),
        timestamp_regularity=round(regularity, 4),
        total_missing_fraction=round(total_missing, 6),
        overall_quality_score=round(overall_quality, 4),
        warnings=global_warnings,
        variable_profiles=profiles,
    )
    return cleaned_dataset, report
