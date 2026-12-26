"""Shared lag-feature construction and BaseWorldModel contract."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import pandas as pd


def build_lag_matrix(
    data: np.ndarray,
    col_names: list[str],
    lag_order: int,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build supervised lag design matrix X[t] -> Y[t] for t >= lag_order.

    Returns (X, Y, feature_names) where X contains lags 1..lag_order for all columns.
    """
    n, d = data.shape
    if n <= lag_order:
        raise ValueError(f"Need > lag_order ({lag_order}) samples; got {n}.")
    rows_x: list[np.ndarray] = []
    feature_names: list[str] = []
    for lag in range(1, lag_order + 1):
        rows_x.append(data[lag_order - lag : n - lag, :])
        for col in col_names:
            feature_names.append(f"{col}__lag{lag}")
    X = np.hstack(rows_x)
    Y = data[lag_order:, :]
    return X, Y, feature_names


@dataclass
class PredictionOutput:
    """Predictions and uncertainty estimates in native signal units."""

    mean: np.ndarray  # shape (T, d)
    std_total: np.ndarray  # shape (T, d)
    std_epistemic: np.ndarray  # shape (T, d)
    std_aleatoric: np.ndarray  # shape (T, d)


class BaseWorldModel(ABC):
    """Abstract dynamical world model operating on multivariate time series."""

    name: str = "base"

    def __init__(self, lag_order: int = 3, seed: int = 42) -> None:
        self.lag_order = lag_order
        self.seed = seed
        self.columns: list[str] = []
        self.col_to_idx: dict[str, int] = {}
        self.mean_: np.ndarray = np.array([])
        self.scale_: np.ndarray = np.array([])
        self.is_fitted: bool = False

    def _fit_scaler(self, df: pd.DataFrame, columns: list[str]) -> np.ndarray:
        self.columns = list(columns)
        self.col_to_idx = {c: i for i, c in enumerate(self.columns)}
        raw = df[self.columns].to_numpy(dtype=float)
        self.mean_ = np.mean(raw, axis=0)
        self.scale_ = np.where(np.std(raw, axis=0) > 1e-9, np.std(raw, axis=0), 1.0)
        return (raw - self.mean_) / self.scale_

    def _transform(self, df: pd.DataFrame) -> np.ndarray:
        raw = df[self.columns].to_numpy(dtype=float)
        return (raw - self.mean_) / self.scale_

    def _inverse_transform(self, arr_norm: np.ndarray) -> np.ndarray:
        return arr_norm * self.scale_ + self.mean_

    @abstractmethod
    def fit(self, train_df: pd.DataFrame, columns: list[str]) -> "BaseWorldModel":
        ...

    @abstractmethod
    def predict_sequence(self, df: pd.DataFrame) -> PredictionOutput:
        """Predict 1-step-ahead for indices [lag_order .. len(df)-1]."""
        ...

    def rollout(
        self,
        seed_window: pd.DataFrame,
        horizon: int,
        interventions: dict[str, np.ndarray] | None = None,
        n_mc: int = 100,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Multi-step stochastic rollout returning (mean, lower_90, upper_90) shape (horizon, d)."""
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before rollout.")
        rng = np.random.default_rng(self.seed)
        hist_norm = self._transform(seed_window.tail(self.lag_order))
        d = len(self.columns)
        trajectories = np.zeros((n_mc, horizon, d), dtype=float)

        for m in range(n_mc):
            buf = hist_norm.copy()
            for h in range(horizon):
                step_df = pd.DataFrame(
                    self._inverse_transform(buf[-self.lag_order :]),
                    columns=self.columns,
                )
                # Append dummy target row to invoke predict_sequence on last lag window
                dummy = pd.concat([step_df, step_df.iloc[[-1]]], ignore_index=True)
                pred = self.predict_sequence(dummy)
                mu_next = pred.mean[0]
                sd_next = pred.std_total[0]
                sample_native = mu_next + rng.normal(0.0, sd_next)
                if interventions:
                    for var, delta_arr in interventions.items():
                        if var in self.col_to_idx and h < len(delta_arr):
                            sample_native[self.col_to_idx[var]] += float(delta_arr[h])
                trajectories[m, h, :] = sample_native
                next_norm = (sample_native - self.mean_) / self.scale_
                buf = np.vstack([buf, next_norm])

        mean = np.mean(trajectories, axis=0)
        low90 = np.percentile(trajectories, 5.0, axis=0)
        high90 = np.percentile(trajectories, 95.0, axis=0)
        return mean, low90, high90

    @property
    def n_parameters(self) -> int:
        return len(self.columns) * self.lag_order * len(self.columns)
