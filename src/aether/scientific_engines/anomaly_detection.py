"""Engine 04 — Anomaly & Novelty Detection Engine (pure NumPy/SciPy).

Combines:
  1. World-Model 1-step standardized prediction residuals
  2. Two-sided tabular CUSUM change-point tracking on prediction residuals
  3. Pure-NumPy Isolation Forest ensemble on reference states
  4. Robust MAD-trimmed Mahalanobis covariance novelty distance
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aether.core.configuration import AnomalyConfig
from aether.core.types import AnomalyEpisode, SignalDataset
from aether.world_model.base import BaseWorldModel


def _two_sided_cusum(z_series: np.ndarray, k: float = 0.5) -> np.ndarray:
    """Compute max(S+, S-) two-sided tabular CUSUM statistic per timestep."""
    n = len(z_series)
    s_pos = np.zeros(n, dtype=float)
    s_neg = np.zeros(n, dtype=float)
    for t in range(1, n):
        s_pos[t] = max(0.0, s_pos[t - 1] + z_series[t] - k)
        s_neg[t] = max(0.0, s_neg[t - 1] - z_series[t] - k)
    return np.maximum(s_pos, s_neg)


def _c_factor(n: int) -> float:
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return 2.0 * (np.log(n - 1) + 0.5772156649) - (2.0 * (n - 1) / n)


@dataclass
class _IsoNode:
    feature: int = -1
    split: float = 0.0
    left: "_IsoNode | None" = None
    right: "_IsoNode | None" = None
    size: int = 0


class _NumpyIsolationForest:
    """Lightweight deterministic Isolation Forest (Liu et al. 2008) in pure NumPy."""

    def __init__(self, n_trees: int = 80, max_samples: int = 128, seed: int = 42) -> None:
        self.n_trees = n_trees
        self.max_samples = max_samples
        self.seed = seed
        self.trees: list[_IsoNode] = []
        self.c_norm_: float = 1.0

    def _build_tree(
        self,
        X: np.ndarray,
        depth: int,
        max_depth: int,
        rng: np.random.Generator,
    ) -> _IsoNode:
        n, d = X.shape
        if depth >= max_depth or n <= 1:
            return _IsoNode(size=n)
        feat = int(rng.integers(0, d))
        col = X[:, feat]
        lo, hi = float(np.min(col)), float(np.max(col))
        if hi - lo < 1e-12:
            return _IsoNode(size=n)
        split = float(rng.uniform(lo, hi))
        left_mask = col < split
        return _IsoNode(
            feature=feat,
            split=split,
            left=self._build_tree(X[left_mask], depth + 1, max_depth, rng),
            right=self._build_tree(X[~left_mask], depth + 1, max_depth, rng),
            size=n,
        )

    def fit(self, X: np.ndarray) -> "_NumpyIsolationForest":
        rng = np.random.default_rng(self.seed)
        n = len(X)
        sub_n = min(self.max_samples, n)
        max_depth = int(np.ceil(np.log2(max(sub_n, 2))))
        self.c_norm_ = max(_c_factor(sub_n), 1e-6)
        self.trees = []
        for _ in range(self.n_trees):
            idx = rng.choice(n, size=sub_n, replace=False)
            self.trees.append(self._build_tree(X[idx], 0, max_depth, rng))
        return self

    def _path_len(self, x: np.ndarray, node: _IsoNode, depth: int) -> float:
        if node.left is None or node.right is None:
            return float(depth) + _c_factor(node.size)
        if x[node.feature] < node.split:
            return self._path_len(x, node.left, depth + 1)
        return self._path_len(x, node.right, depth + 1)

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        """Return score in (0, 1); higher indicates greater structural novelty."""
        scores = np.zeros(len(X), dtype=float)
        for i in range(len(X)):
            avg_h = float(np.mean([self._path_len(X[i], t, 0) for t in self.trees]))
            scores[i] = 2.0 ** (-avg_h / self.c_norm_)
        return scores


def _robust_mahalanobis(X_ref: np.ndarray, X_all: np.ndarray) -> np.ndarray:
    """Compute shrunk robust Mahalanobis distances using MAD-trimmed covariance."""
    med = np.median(X_ref, axis=0)
    mad = np.maximum(1.4826 * np.median(np.abs(X_ref - med), axis=0), 1e-4)
    z_ref = (X_ref - med) / mad
    norms = np.sum(z_ref ** 2, axis=1)
    keep = norms <= np.percentile(norms, 90.0)
    clean_ref = X_ref[keep] if np.sum(keep) > X_ref.shape[1] + 5 else X_ref
    center = np.mean(clean_ref, axis=0)
    cov = np.cov(clean_ref, rowvar=False) + 0.05 * np.eye(X_ref.shape[1])
    inv_cov = np.linalg.pinv(cov)
    diff = X_all - center
    d2 = np.einsum("ij,jk,ik->i", diff, inv_cov, diff)
    return np.sqrt(np.maximum(d2, 0.0))


def detect_anomalies(
    dataset: SignalDataset,
    world_model: BaseWorldModel,
    config: AnomalyConfig | None = None,
    reference_end_idx: int | None = None,
    seed: int = 42,
) -> tuple[list[AnomalyEpisode], dict[str, np.ndarray]]:
    """Run multi-detector anomaly & novelty scoring across the dataset."""
    cfg = config or AnomalyConfig()
    df = dataset.dataframe
    cols = world_model.columns
    lag = world_model.lag_order
    n = len(df)
    ref_end = reference_end_idx if reference_end_idx is not None else int(n * 0.65)
    ref_end = min(max(ref_end, lag + 30), n)

    pred = world_model.predict_sequence(df)
    y_true = df[cols].to_numpy(dtype=float)[lag:]
    raw_residuals = y_true - pred.mean

    ref_slice_end = max(15, ref_end - lag)
    cal_start = max(0, int(ref_slice_end * 0.55))
    cal_res = raw_residuals[cal_start:ref_slice_end]
    cal_std = np.maximum(np.std(cal_res, axis=0), 1e-4)
    denom_std = np.maximum(pred.std_total, cal_std[None, :])
    z_res = raw_residuals / denom_std

    max_abs_z = np.max(np.abs(z_res), axis=1)
    rms_z = np.sqrt(np.mean(z_res ** 2, axis=1))

    cusum_mat = np.column_stack(
        [_two_sided_cusum(z_res[:, j], k=cfg.cusum_k) for j in range(len(cols))]
    )
    max_cusum = np.max(cusum_mat, axis=1)

    raw_vals = df[cols].to_numpy(dtype=float)[lag:]
    ref_mean = np.mean(raw_vals[:ref_slice_end], axis=0)
    ref_scale = np.maximum(np.std(raw_vals[:ref_slice_end], axis=0), 1e-6)
    norm_vals = (raw_vals - ref_mean) / ref_scale

    iso = _NumpyIsolationForest(n_trees=80, max_samples=128, seed=seed).fit(
        norm_vals[:ref_slice_end]
    )
    iso_score = iso.anomaly_score(norm_vals)
    iso_ref_thresh = float(np.percentile(iso_score[:ref_slice_end], 99.0)) + 0.04

    mahal = _robust_mahalanobis(norm_vals[:ref_slice_end], norm_vals)
    mahal_thresh = max(float(np.percentile(mahal[:ref_slice_end], 99.0)) * 1.25, 4.5)

    res_thresh = max(
        cfg.residual_z_threshold,
        float(np.percentile(max_abs_z[:ref_slice_end], 99.5)) + 0.5,
    )
    cusum_thresh = max(
        cfg.cusum_h,
        float(np.max(max_cusum[:ref_slice_end])) * 1.25 + 1.5,
    )

    flag_res = (max_abs_z > res_thresh) | (rms_z > max(2.2, res_thresh * 0.68))
    flag_cusum = max_cusum > cusum_thresh
    flag_iso = iso_score > iso_ref_thresh
    flag_mahal = mahal > mahal_thresh

    is_anom = flag_res | flag_cusum | (flag_iso & flag_mahal)

    unified_score = (
        0.40 * (max_abs_z / max(res_thresh, 1e-6))
        + 0.35 * (max_cusum / max(cusum_thresh, 1e-6))
        + 0.25 * (mahal / max(mahal_thresh, 1e-6))
    )

    anom_indices = np.where(is_anom)[0]
    episodes: list[AnomalyEpisode] = []
    if len(anom_indices) > 0:
        segments: list[tuple[int, int]] = []
        seg_start = int(anom_indices[0])
        seg_prev = int(anom_indices[0])
        for idx in anom_indices[1:]:
            idx_i = int(idx)
            if idx_i - seg_prev <= cfg.merge_gap_steps:
                seg_prev = idx_i
            else:
                segments.append((seg_start, seg_prev))
                seg_start = idx_i
                seg_prev = idx_i
        segments.append((seg_start, seg_prev))

        ts_series = (
            df[dataset.timestamp_col].astype(str).tolist()
            if dataset.timestamp_col in df.columns
            else [str(i) for i in range(n)]
        )

        ep_num = 0
        for s_rel, e_rel in segments:
            length = e_rel - s_rel + 1
            if length < cfg.min_episode_length:
                continue
            ep_num += 1
            s_abs = s_rel + lag
            e_abs = e_rel + lag

            ep_z2 = np.mean(z_res[s_rel : e_rel + 1] ** 2, axis=0)
            ep_cus = np.max(cusum_mat[s_rel : e_rel + 1], axis=0)
            attr_raw = 0.65 * ep_z2 + 0.35 * (ep_cus ** 2) / max(cusum_thresh, 1.0)
            total_attr = float(np.sum(attr_raw)) + 1e-12
            contributions = {
                cols[j]: round(float(attr_raw[j] / total_attr), 4)
                for j in range(len(cols))
            }
            sorted_vars = sorted(contributions.items(), key=lambda kv: kv[1], reverse=True)
            affected = [v for v, share in sorted_vars if share >= 0.10] or [sorted_vars[0][0]]

            detectors: list[str] = []
            if bool(np.any(flag_res[s_rel : e_rel + 1])):
                detectors.append("prediction_residual")
            if bool(np.any(flag_cusum[s_rel : e_rel + 1])):
                detectors.append("cusum_changepoint")
            if bool(np.any(flag_iso[s_rel : e_rel + 1])):
                detectors.append("isolation_forest")
            if bool(np.any(flag_mahal[s_rel : e_rel + 1])):
                detectors.append("robust_covariance")

            peak = float(np.max(unified_score[s_rel : e_rel + 1]))
            if peak < 1.05 and not bool(np.any(flag_res[s_rel : e_rel + 1])):
                continue
            mean_s = float(np.mean(unified_score[s_rel : e_rel + 1]))
            severity = "critical" if peak >= 2.2 else ("high" if peak >= 1.4 else "medium")

            episodes.append(
                AnomalyEpisode(
                    episode_id=f"ep_{ep_num:03d}",
                    start_idx=s_abs,
                    end_idx=e_abs,
                    start_time=ts_series[s_abs],
                    end_time=ts_series[e_abs],
                    peak_score=round(peak, 4),
                    mean_score=round(mean_s, 4),
                    severity=severity,
                    affected_variables=affected,
                    residual_contributions=contributions,
                    detectors_triggered=detectors,
                    summary=(
                        f"{severity.upper()} deviation from step {s_abs} to {e_abs}; "
                        f"primary residual concentration in {', '.join(affected[:3])}."
                    ),
                )
            )

    diagnostics = {
        "z_residuals": z_res,
        "raw_residuals": raw_residuals,
        "cusum": cusum_mat,
        "unified_score": unified_score,
        "lag_offset": np.array([lag]),
    }
    return episodes, diagnostics
