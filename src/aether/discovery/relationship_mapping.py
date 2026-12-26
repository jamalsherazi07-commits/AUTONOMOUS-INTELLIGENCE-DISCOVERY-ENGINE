"""Cross-correlation, quantile mutual information, and dependency graph mapping."""

from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr, spearmanr

from aether.core.configuration import DiscoveryConfig
from aether.core.types import (
    DependencyEdge,
    SignalDataset,
    SignalProfile,
    SystemGraph,
)
from aether.discovery.entity_resolution import resolve_entities


def _quantile_mutual_info(x: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    """Miller-Madow bias-corrected quantile-binned mutual information in nats."""
    if len(x) < 20 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    qx = np.quantile(x, np.linspace(0.0, 1.0, n_bins + 1))
    qy = np.quantile(y, np.linspace(0.0, 1.0, n_bins + 1))
    qx[0] -= 1e-9
    qx[-1] += 1e-9
    qy[0] -= 1e-9
    qy[-1] += 1e-9
    bx = np.clip(np.digitize(x, qx[1:-1]), 0, n_bins - 1)
    by = np.clip(np.digitize(y, qy[1:-1]), 0, n_bins - 1)

    joint = np.zeros((n_bins, n_bins), dtype=float)
    np.add.at(joint, (bx, by), 1.0)
    n = float(len(x))
    pxy = joint / n
    px = np.sum(pxy, axis=1, keepdims=True)
    py = np.sum(pxy, axis=0, keepdims=True)

    mask = pxy > 0
    mi = float(np.sum(pxy[mask] * np.log(pxy[mask] / (px * py)[mask])))
    k_xy = int(np.sum(joint > 0))
    k_x = int(np.sum(px > 0))
    k_y = int(np.sum(py > 0))
    bias = max(0.0, (k_xy - k_x - k_y + 1) / (2.0 * n))
    return max(0.0, mi - bias)


def _max_lagged_correlation(x: np.ndarray, y: np.ndarray, max_lag: int) -> tuple[int, float]:
    """Return (best_lag, max_abs_corr) where positive lag means x leads y."""
    x_std = (x - np.mean(x)) / (np.std(x) + 1e-12)
    y_std = (y - np.mean(y)) / (np.std(y) + 1e-12)
    best_lag = 0
    best_corr = float(np.mean(x_std * y_std))
    for lag in range(1, max_lag + 1):
        if len(x_std) <= lag + 5:
            continue
        c_fwd = float(np.mean(x_std[:-lag] * y_std[lag:]))
        if abs(c_fwd) > abs(best_corr):
            best_corr = c_fwd
            best_lag = lag
    return best_lag, float(np.clip(best_corr, -1.0, 1.0))


def build_dependency_graph(
    dataset: SignalDataset,
    profiles: list[SignalProfile],
    config: DiscoveryConfig | None = None,
    seed: int = 42,
) -> SystemGraph:
    """Compute pairwise linear, rank, lagged, and information-theoretic dependencies."""
    del seed
    cfg = config or DiscoveryConfig()
    cols = dataset.signal_columns
    df = dataset.dataframe[cols]
    values = {c: df[c].to_numpy(dtype=float) for c in cols}

    edges: list[DependencyEdge] = []
    for i, src in enumerate(cols):
        x = values[src]
        if np.std(x) < 1e-12:
            continue
        for j, tgt in enumerate(cols):
            if i == j:
                continue
            y = values[tgt]
            if np.std(y) < 1e-12:
                continue

            pr, _ = pearsonr(x, y)
            sr, _ = spearmanr(x, y)
            mi = _quantile_mutual_info(x, y)
            best_lag, max_xc = _max_lagged_correlation(x, y, cfg.max_lag_search)

            strength = float(
                np.clip(
                    0.45 * abs(max_xc) + 0.30 * abs(float(sr)) + 0.25 * min(1.0, mi / 0.8),
                    0.0,
                    1.0,
                )
            )
            if (
                abs(max_xc) >= cfg.min_correlation_threshold
                or abs(float(pr)) >= cfg.min_correlation_threshold
                or mi >= cfg.min_mutual_info_threshold
            ):
                edges.append(
                    DependencyEdge(
                        source=src,
                        target=tgt,
                        pearson=round(float(pr), 4),
                        spearman=round(float(sr), 4),
                        mutual_info=round(mi, 4),
                        best_lag=best_lag,
                        max_cross_corr=round(max_xc, 4),
                        strength=round(strength, 4),
                    )
                )

    edges.sort(key=lambda e: e.strength, reverse=True)
    entities = resolve_entities(
        variables=cols,
        edges=edges,
        profiles=profiles,
        distance_threshold=cfg.entity_distance_threshold,
    )
    return SystemGraph(variables=cols, entities=entities, edges=edges)
