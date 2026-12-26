"""Bayesian state-space world model with closed-form Empirical Bayes posterior & uncertainty."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from aether.world_model.base import BaseWorldModel, PredictionOutput, build_lag_matrix


@dataclass
class _ChannelPosterior:
    coef: np.ndarray
    intercept: float
    sigma: np.ndarray
    alpha_noise_prec: float
    lambda_weight_prec: float
    x_mean: np.ndarray


def _fit_bayesian_ridge(
    X: np.ndarray,
    y: np.ndarray,
    n_iter: int = 50,
    tol: float = 1e-4,
) -> _ChannelPosterior:
    """Empirical Bayes (MacKay evidence maximization) linear-Gaussian regression."""
    n, p = X.shape
    x_mean = np.mean(X, axis=0)
    y_mean = float(np.mean(y))
    Xc = X - x_mean
    yc = y - y_mean

    y_var = max(float(np.var(yc)), 1e-6)
    alpha = 1.0 / y_var
    lam = 1.0

    xtx = Xc.T @ Xc
    xty = Xc.T @ yc
    eigvals = np.maximum(np.linalg.eigvalsh(xtx), 0.0)

    coef = np.zeros(p, dtype=float)
    sigma = np.eye(p, dtype=float)

    for _ in range(n_iter):
        lam_old, alpha_old = lam, alpha
        prec = lam * np.eye(p) + alpha * xtx
        try:
            sigma = np.linalg.inv(prec)
        except np.linalg.LinAlgError:
            sigma = np.linalg.pinv(prec)
        sigma = 0.5 * (sigma + sigma.T)
        coef = alpha * (sigma @ xty)

        gamma = float(np.sum((alpha * eigvals) / np.maximum(alpha * eigvals + lam, 1e-12)))
        coef_sq = max(float(np.sum(coef ** 2)), 1e-12)
        lam = max(gamma / coef_sq, 1e-6)

        err = yc - Xc @ coef
        rss = max(float(np.sum(err ** 2)), 1e-12)
        alpha = max(max(n - gamma, 1.0) / rss, 1e-6)

        if abs(lam - lam_old) < tol and abs(alpha - alpha_old) < tol:
            break

    prec_final = lam * np.eye(p) + alpha * xtx
    try:
        sigma = np.linalg.inv(prec_final)
    except np.linalg.LinAlgError:
        sigma = np.linalg.pinv(prec_final)
    sigma = 0.5 * (sigma + sigma.T)
    coef = alpha * (sigma @ xty)
    return _ChannelPosterior(
        coef=coef,
        intercept=y_mean,
        sigma=sigma,
        alpha_noise_prec=alpha,
        lambda_weight_prec=lam,
        x_mean=x_mean,
    )


class BayesianStateSpaceModel(BaseWorldModel):
    """Per-channel Bayesian linear state-space model with exact parameter covariance.

    Computes both aleatoric noise std (sigma_j) and epistemic parameter uncertainty
    (phi(x)^T Sigma_j phi(x)), enabling exact D-optimal Expected Information Gain.
    """

    name = "BayesianStateSpace"

    def __init__(self, lag_order: int = 3, seed: int = 42) -> None:
        super().__init__(lag_order=lag_order, seed=seed)
        self.posteriors_: list[_ChannelPosterior] = []
        self.aleatoric_std_norm_: np.ndarray = np.array([])
        self.feature_names_: list[str] = []

    def fit(self, train_df: pd.DataFrame, columns: list[str]) -> "BayesianStateSpaceModel":
        norm = self._fit_scaler(train_df, columns)
        X, Y, fnames = build_lag_matrix(norm, self.columns, self.lag_order)
        self.feature_names_ = fnames
        self.posteriors_ = []
        aleatoric = []
        for j in range(Y.shape[1]):
            post = _fit_bayesian_ridge(X, Y[:, j])
            noise_var = 1.0 / max(post.alpha_noise_prec, 1e-8)
            aleatoric.append(np.sqrt(noise_var))
            self.posteriors_.append(post)
        self.aleatoric_std_norm_ = np.array(aleatoric)
        self.is_fitted = True
        return self

    def predict_sequence(self, df: pd.DataFrame) -> PredictionOutput:
        norm = self._transform(df)
        X, _, _ = build_lag_matrix(norm, self.columns, self.lag_order)
        n_rows = X.shape[0]
        d = len(self.columns)

        mean_norm = np.zeros((n_rows, d), dtype=float)
        std_total_norm = np.zeros((n_rows, d), dtype=float)
        std_epistemic_norm = np.zeros((n_rows, d), dtype=float)
        std_aleatoric_norm = np.zeros((n_rows, d), dtype=float)

        for j, post in enumerate(self.posteriors_):
            Xc = X - post.x_mean
            mu = Xc @ post.coef + post.intercept
            var_epi = np.maximum(np.einsum("ij,jk,ik->i", Xc, post.sigma, Xc), 0.0)
            sd_ale = float(self.aleatoric_std_norm_[j])
            var_tot = sd_ale ** 2 + var_epi
            mean_norm[:, j] = mu
            std_total_norm[:, j] = np.maximum(np.sqrt(var_tot), 1e-4)
            std_epistemic_norm[:, j] = np.sqrt(var_epi)
            std_aleatoric_norm[:, j] = sd_ale

        return PredictionOutput(
            mean=self._inverse_transform(mean_norm),
            std_total=std_total_norm * self.scale_,
            std_epistemic=std_epistemic_norm * self.scale_,
            std_aleatoric=std_aleatoric_norm * self.scale_,
        )

    def channel_posterior(
        self, target_var: str
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Return (posterior_mean_weights, posterior_cov_sigma, noise_variance) in standardized units."""
        idx = self.col_to_idx[target_var]
        post = self.posteriors_[idx]
        noise_var = 1.0 / max(post.alpha_noise_prec, 1e-8)
        return post.coef.copy(), post.sigma.copy(), float(noise_var)

    def build_design_rows(self, df: pd.DataFrame) -> np.ndarray:
        """Transform a DataFrame slice into standardized lag design rows."""
        norm = self._transform(df)
        X, _, _ = build_lag_matrix(norm, self.columns, self.lag_order)
        return X

    @property
    def n_parameters(self) -> int:
        if not self.posteriors_:
            return super().n_parameters
        return sum(len(p.coef) + 1 for p in self.posteriors_)
