"""Out-of-time model selection comparing accuracy, calibration, and complexity."""

from __future__ import annotations

import numpy as np
import pandas as pd

from aether.core.configuration import WorldModelConfig
from aether.core.exceptions import InsufficientDataError
from aether.core.types import (
    SignalDataset,
    WorldModelCandidateMetrics,
    WorldModelSummary,
)
from aether.world_model.base import BaseWorldModel
from aether.world_model.bayesian_models import BayesianStateSpaceModel
from aether.world_model.state_space import (
    LinearVARXModel,
    NonlinearNARXModel,
    PersistenceBaselineModel,
)


def _evaluate_candidate(
    model: BaseWorldModel,
    val_df: pd.DataFrame,
    columns: list[str],
    lag_order: int,
) -> WorldModelCandidateMetrics:
    pred = model.predict_sequence(val_df)
    y_true = val_df[columns].to_numpy(dtype=float)[lag_order:]
    scale = model.scale_

    err_norm = (y_true - pred.mean) / scale
    rmse = float(np.sqrt(np.mean(err_norm ** 2)))
    mae = float(np.mean(np.abs(err_norm)))

    # Mean R^2 across channels on held-out validation slice
    r2_list = []
    for j in range(y_true.shape[1]):
        yt = y_true[:, j]
        yp = pred.mean[:, j]
        denom = float(np.sum((yt - np.mean(yt)) ** 2))
        if denom > 1e-12:
            r2_list.append(1.0 - float(np.sum((yt - yp) ** 2)) / denom)
        else:
            r2_list.append(0.0)
    r2 = float(np.mean(r2_list))

    # Normalized Gaussian Negative Log-Likelihood
    sd_norm = np.maximum(pred.std_total / scale, 1e-4)
    nll = float(0.5 * np.mean(np.log(2.0 * np.pi * sd_norm ** 2) + (err_norm / sd_norm) ** 2))

    # 90% prediction interval empirical coverage (z = 1.64485)
    z90 = 1.6448536
    lower = pred.mean - z90 * pred.std_total
    upper = pred.mean + z90 * pred.std_total
    coverage_90 = float(np.mean((y_true >= lower) & (y_true <= upper)))

    # BIC using normalized Gaussian log-likelihood
    n_obs = y_true.shape[0] * y_true.shape[1]
    k_params = model.n_parameters
    bic = float(2.0 * n_obs * nll + k_params * np.log(max(n_obs, 2)))

    epistemic_share = float(
        np.mean(pred.std_epistemic / np.maximum(pred.std_total, 1e-9))
    )

    # Composite loss on held-out validation split (lower is better):
    # balances out-of-sample accuracy, log predictive density, calibration, and logarithmic complexity
    calib_penalty = abs(coverage_90 - 0.90) * 1.2
    parsimony_penalty = 0.003 * float(np.log1p(k_params))
    composite = float(rmse + 0.25 * max(nll, -3.0) + calib_penalty + parsimony_penalty)

    return WorldModelCandidateMetrics(
        model_name=model.name,
        rmse=round(rmse, 5),
        mae=round(mae, 5),
        r2=round(r2, 5),
        nll=round(nll, 5),
        bic=round(bic, 2),
        coverage_90=round(coverage_90, 4),
        epistemic_share=round(epistemic_share, 4),
        composite_score=round(composite, 5),
    )


def select_world_model(
    dataset: SignalDataset,
    config: WorldModelConfig | None = None,
    seed: int = 42,
    fit_end_idx: int | None = None,
) -> tuple[BaseWorldModel, WorldModelSummary, dict[str, BaseWorldModel]]:
    """Train competing candidate world models and select the winner on held-out validation."""
    cfg = config or WorldModelConfig()
    df = dataset.dataframe
    cols = dataset.signal_columns
    n = len(df)
    ref_end = fit_end_idx if fit_end_idx is not None else int(n * (cfg.train_fraction + cfg.val_fraction))
    ref_end = min(max(ref_end, 40), n)

    train_end = max(int(ref_end * (cfg.train_fraction / (cfg.train_fraction + cfg.val_fraction))), cfg.lag_order + 20)
    if ref_end - train_end <= cfg.lag_order + 8:
        train_end = max(cfg.lag_order + 20, ref_end - cfg.lag_order - 10)
    if train_end <= cfg.lag_order + 10 or ref_end - train_end <= cfg.lag_order + 4:
        raise InsufficientDataError("Insufficient samples for chronological train/val split.")

    train_df = df.iloc[:train_end].reset_index(drop=True)
    # Include lag_order overlap so validation predicts starting cleanly at train_end
    val_df = df.iloc[train_end - cfg.lag_order : ref_end].reset_index(drop=True)

    candidates: list[BaseWorldModel] = [
        PersistenceBaselineModel(lag_order=cfg.lag_order, seed=seed),
        LinearVARXModel(lag_order=cfg.lag_order, ridge_alpha=cfg.ridge_alpha, seed=seed),
        BayesianStateSpaceModel(lag_order=cfg.lag_order, seed=seed),
        NonlinearNARXModel(lag_order=cfg.lag_order, ridge_alpha=max(cfg.ridge_alpha * 10.0, 8.0), seed=seed),
    ]

    metrics_list: list[WorldModelCandidateMetrics] = []
    fitted_map: dict[str, BaseWorldModel] = {}

    for model in candidates:
        model.fit(train_df, cols)
        m = _evaluate_candidate(model, val_df, cols, cfg.lag_order)
        metrics_list.append(m)
        fitted_map[model.name] = model

    # Select best dynamical model; PersistenceBaseline wins only if no fitted dynamical model improves on it
    dynamical_indices = [
        idx for idx, m in enumerate(metrics_list) if m.model_name != "PersistenceBaseline"
    ]
    if dynamical_indices:
        best_dyn_idx = min(dynamical_indices, key=lambda idx: metrics_list[idx].composite_score)
        base_idx = next(
            (idx for idx, m in enumerate(metrics_list) if m.model_name == "PersistenceBaseline"),
            best_dyn_idx,
        )
        best_idx = (
            best_dyn_idx
            if metrics_list[best_dyn_idx].rmse <= metrics_list[base_idx].rmse
            else base_idx
        )
    else:
        best_idx = int(np.argmin([m.composite_score for m in metrics_list]))
    winner_name = metrics_list[best_idx].model_name
    metrics_list[best_idx].is_selected = True
    metrics_list[best_idx].selection_notes = (
        f"Selected for lowest composite score ({metrics_list[best_idx].composite_score:.4f}) "
        f"with held-out RMSE={metrics_list[best_idx].rmse:.4f}, R2={metrics_list[best_idx].r2:.4f}, "
        f"90% coverage={metrics_list[best_idx].coverage_90:.1%}."
    )

    winner = fitted_map[winner_name]

    # Compute residual std on validation set and preview multi-step rollout from ref_end
    val_pred = winner.predict_sequence(val_df)
    val_true = val_df[cols].to_numpy(dtype=float)[cfg.lag_order :]
    val_res = val_true - val_pred.mean
    res_std_by_var = {
        c: round(float(np.std(val_res[:, i])), 5) for i, c in enumerate(cols)
    }

    seed_win = df.iloc[max(0, ref_end - cfg.lag_order) : ref_end]
    f_mean, f_low, f_high = winner.rollout(
        seed_window=seed_win,
        horizon=cfg.forecast_horizon,
        n_mc=min(cfg.monte_carlo_samples, 80),
    )

    summary = WorldModelSummary(
        selected_model_name=winner_name,
        target_variables=cols,
        exogenous_variables=list(dataset.control_variables),
        lag_order=cfg.lag_order,
        candidates=metrics_list,
        residual_std_by_var=res_std_by_var,
        forecast_horizon=cfg.forecast_horizon,
        forecast_preview={c: [round(float(v), 4) for v in f_mean[:, i]] for i, c in enumerate(cols)},
        forecast_lower_90={c: [round(float(v), 4) for v in f_low[:, i]] for i, c in enumerate(cols)},
        forecast_upper_90={c: [round(float(v), 4) for v in f_high[:, i]] for i, c in enumerate(cols)},
    )
    return winner, summary, fitted_map
