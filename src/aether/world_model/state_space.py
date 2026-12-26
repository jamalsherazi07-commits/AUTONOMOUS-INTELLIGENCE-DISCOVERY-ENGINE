"""State-space, baseline persistence, and nonlinear NARX world models (pure NumPy/SciPy)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from aether.world_model.base import BaseWorldModel, PredictionOutput, build_lag_matrix


def _fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
    """Closed-form Ridge regression with unpenalized intercept via centered solve."""
    x_mean = np.mean(X, axis=0)
    y_mean = float(np.mean(y))
    Xc = X - x_mean
    yc = y - y_mean
    p = Xc.shape[1]
    gram = Xc.T @ Xc + alpha * np.eye(p)
    coef = np.linalg.solve(gram, Xc.T @ yc)
    intercept = y_mean - float(x_mean @ coef)
    return coef, intercept


class PersistenceBaselineModel(BaseWorldModel):
    """Naive baseline y_t = y_{t-1} used as the null benchmark for verification."""

    name = "PersistenceBaseline"

    def __init__(self, lag_order: int = 3, seed: int = 42) -> None:
        super().__init__(lag_order=lag_order, seed=seed)
        self.residual_std_: np.ndarray = np.array([])

    def fit(self, train_df: pd.DataFrame, columns: list[str]) -> "PersistenceBaselineModel":
        norm = self._fit_scaler(train_df, columns)
        diffs = norm[self.lag_order :] - norm[self.lag_order - 1 : -1]
        self.residual_std_ = np.maximum(np.std(diffs, axis=0), 1e-4) * self.scale_
        self.is_fitted = True
        return self

    def predict_sequence(self, df: pd.DataFrame) -> PredictionOutput:
        raw = df[self.columns].to_numpy(dtype=float)
        preds = raw[self.lag_order - 1 : -1]
        t_len = len(preds)
        std_a = np.tile(self.residual_std_, (t_len, 1))
        std_e = np.zeros_like(std_a)
        return PredictionOutput(
            mean=preds,
            std_total=std_a,
            std_epistemic=std_e,
            std_aleatoric=std_a,
        )

    @property
    def n_parameters(self) -> int:
        return len(self.columns)


class LinearVARXModel(BaseWorldModel):
    """Ridge-regularized multivariate vector autoregressive exogenous state-space model."""

    name = "LinearVARX"

    def __init__(self, lag_order: int = 3, ridge_alpha: float = 1.0, seed: int = 42) -> None:
        super().__init__(lag_order=lag_order, seed=seed)
        self.ridge_alpha = ridge_alpha
        self.weights_: list[tuple[np.ndarray, float]] = []
        self.residual_std_: np.ndarray = np.array([])
        self.feature_names_: list[str] = []

    def fit(self, train_df: pd.DataFrame, columns: list[str]) -> "LinearVARXModel":
        norm = self._fit_scaler(train_df, columns)
        X, Y, fnames = build_lag_matrix(norm, self.columns, self.lag_order)
        self.feature_names_ = fnames
        self.weights_ = []
        res_stds = []
        for j in range(Y.shape[1]):
            coef, intercept = _fit_ridge(X, Y[:, j], self.ridge_alpha)
            res = Y[:, j] - (X @ coef + intercept)
            res_stds.append(max(float(np.std(res)), 1e-4))
            self.weights_.append((coef, intercept))
        self.residual_std_ = np.array(res_stds) * self.scale_
        self.is_fitted = True
        return self

    def predict_sequence(self, df: pd.DataFrame) -> PredictionOutput:
        norm = self._transform(df)
        X, _, _ = build_lag_matrix(norm, self.columns, self.lag_order)
        preds_norm = np.column_stack([X @ coef + b for coef, b in self.weights_])
        preds = self._inverse_transform(preds_norm)
        t_len = len(preds)
        std_a = np.tile(self.residual_std_, (t_len, 1))
        std_e = np.zeros_like(std_a)
        return PredictionOutput(
            mean=preds,
            std_total=std_a,
            std_epistemic=std_e,
            std_aleatoric=std_a,
        )


class NonlinearNARXModel(BaseWorldModel):
    """Regularized bilinear + quadratic NARX model capturing nonlinear thermal/flow products."""

    name = "NonlinearNARX"

    def __init__(self, lag_order: int = 3, ridge_alpha: float = 5.0, seed: int = 42) -> None:
        super().__init__(lag_order=lag_order, seed=seed)
        self.ridge_alpha = ridge_alpha
        self.weights_: list[tuple[np.ndarray, float]] = []
        self.residual_std_: np.ndarray = np.array([])
        self._n_features: int = 0

    def _augment_features(self, X_lag: np.ndarray, d: int) -> np.ndarray:
        """Add lag-1 quadratic and pairwise cross-product terms on most recent state."""
        lag1 = X_lag[:, :d]
        quad = lag1 ** 2
        interactions = []
        for i in range(d):
            for j in range(i + 1, d):
                interactions.append((lag1[:, i] * lag1[:, j])[:, None])
        blocks = [X_lag, quad]
        if interactions:
            blocks.append(np.hstack(interactions))
        return np.hstack(blocks)

    def fit(self, train_df: pd.DataFrame, columns: list[str]) -> "NonlinearNARXModel":
        norm = self._fit_scaler(train_df, columns)
        X_lag, Y, _ = build_lag_matrix(norm, self.columns, self.lag_order)
        X_aug = self._augment_features(X_lag, len(self.columns))
        self._n_features = X_aug.shape[1]
        self.weights_ = []
        res_stds = []
        for j in range(Y.shape[1]):
            coef, intercept = _fit_ridge(X_aug, Y[:, j], self.ridge_alpha)
            res = Y[:, j] - (X_aug @ coef + intercept)
            res_stds.append(max(float(np.std(res)), 1e-4))
            self.weights_.append((coef, intercept))
        self.residual_std_ = np.array(res_stds) * self.scale_
        self.is_fitted = True
        return self

    def predict_sequence(self, df: pd.DataFrame) -> PredictionOutput:
        norm = self._transform(df)
        X_lag, _, _ = build_lag_matrix(norm, self.columns, self.lag_order)
        X_aug = self._augment_features(X_lag, len(self.columns))
        preds_norm = np.column_stack([X_aug @ coef + b for coef, b in self.weights_])
        preds = self._inverse_transform(preds_norm)
        t_len = len(preds)
        std_a = np.tile(self.residual_std_, (t_len, 1))
        std_e = np.zeros_like(std_a)
        return PredictionOutput(
            mean=preds,
            std_total=std_a,
            std_epistemic=std_e,
            std_aleatoric=std_a,
        )

    @property
    def n_parameters(self) -> int:
        return len(self.columns) * self._n_features
