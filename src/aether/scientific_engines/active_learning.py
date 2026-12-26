"""Engine 06a — Active Learning & Exact Bayesian Expected Information Gain (EIG)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from aether.core.configuration import SafetyBoundaryConfig
from aether.core.types import (
    ExperimentAction,
    ExperimentMode,
    Hypothesis,
    SignalDataset,
    SignalProfile,
    VariableRole,
)
from aether.world_model.base import BaseWorldModel, build_lag_matrix
from aether.world_model.bayesian_models import BayesianStateSpaceModel


def compute_eig_score(
    posterior_cov: np.ndarray,
    noise_var: float,
    design_rows: np.ndarray,
) -> tuple[float, float, float]:
    """Compute exact Gaussian D-optimal Expected Information Gain:

        EIG(a) = 0.5 * ln det(I + sigma^-2 * X_a * Sigma_Theta * X_a^T)
               = H(Theta | D) - E[H(Theta | D, y_a)]

    Returns (eig_nats, entropy_before_proxy, expected_entropy_after_proxy).
    """
    if design_rows.size == 0:
        return 0.0, 0.0, 0.0
    sigma2 = max(float(noise_var), 1e-8)
    # Information update matrix in parameter space (p x p): I + Sigma * (X^T X / sigma^2)
    gram = (design_rows.T @ design_rows) / sigma2
    p = posterior_cov.shape[0]
    mat = np.eye(p) + posterior_cov @ gram
    sign, logdet = np.linalg.slogdet(mat)
    eig = 0.5 * float(logdet) if sign > 0 else 0.0
    eig = max(0.0, eig)

    # Differential entropy proxy of Sigma (up to constant 0.5*p*ln(2*pi*e))
    _, logdet_prior = np.linalg.slogdet(posterior_cov + 1e-9 * np.eye(p))
    h_before = 0.5 * float(logdet_prior)
    h_after = h_before - eig
    return eig, h_before, h_after


def _estimate_posterior_cov(
    world_model: BaseWorldModel,
    df: pd.DataFrame,
    target_var: str,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Obtain (Sigma_Theta, noise_var, X_full) from Bayesian world model or Ridge Fisher approx."""
    if isinstance(world_model, BayesianStateSpaceModel):
        _, cov, noise_var = world_model.channel_posterior(target_var)
        X_full = world_model.build_design_rows(df)
        return cov, noise_var, X_full

    norm = world_model._transform(df)
    X_full, Y_full, _ = build_lag_matrix(norm, world_model.columns, world_model.lag_order)
    j = world_model.col_to_idx[target_var]
    p = X_full.shape[1]
    reg_mat = X_full.T @ X_full + 1.0 * np.eye(p)
    noise_var = max(float(np.var(Y_full[:, j]) * 0.15), 1e-3)
    cov = noise_var * np.linalg.pinv(reg_mat)
    return cov, noise_var, X_full


def rank_experiments(
    dataset: SignalDataset,
    world_model: BaseWorldModel,
    hypotheses: list[Hypothesis],
    profiles: list[SignalProfile],
    safety: SafetyBoundaryConfig | None = None,
) -> list[ExperimentAction]:
    """Generate and rank read-only diagnostic observations and sandboxed perturbations by EIG."""
    safety_cfg = safety or SafetyBoundaryConfig()
    df = dataset.dataframe
    cols = world_model.columns
    lag = world_model.lag_order
    n = len(df)
    role_map = {p.name: p.inferred_role for p in profiles}

    top_vars = hypotheses[0].target_variables if hypotheses else cols[:2]
    primary_target = top_vars[0] if top_vars and top_vars[0] in cols else cols[0]
    cov, noise_var, X_all = _estimate_posterior_cov(world_model, df, primary_target)

    top_h_ids = [h.hypothesis_id for h in hypotheses[:2]]
    actions: list[ExperimentAction] = []

    # 1. Read-Only Candidate Observation Windows (sliding informative regimes)
    win_size = min(40, max(12, len(X_all) // 6))
    candidate_slices = [
        ("recent_tail", max(0, len(X_all) - win_size), len(X_all), "Inspect high-resolution recent telemetry window"),
        ("mid_transition", len(X_all) // 2, min(len(X_all), len(X_all) // 2 + win_size), "Inspect mid-run transient operating window"),
        ("early_baseline", 0, min(len(X_all), win_size), "Re-audit early steady baseline window"),
    ]
    for idx, (tag, s, e, desc) in enumerate(candidate_slices, start=1):
        X_win = X_all[s:e]
        eig, h_b, h_a = compute_eig_score(cov, noise_var, X_win)
        actions.append(
            ExperimentAction(
                action_id=f"obs_{tag}_{idx:02d}",
                name=f"Read-Only Window Audit ({tag.replace('_', ' ').title()})",
                mode=ExperimentMode.READ_ONLY_OBSERVATION,
                target_variables=[primary_target] + [v for v in top_vars[1:2]],
                description=f"{desc} to refine posterior over {primary_target} and test {', '.join(top_h_ids) or 'active hypotheses'}.",
                expected_information_gain=round(eig, 4),
                uncertainty_before=round(h_b, 4),
                expected_uncertainty_after=round(h_a, 4),
                cost=0.5,
                distinguishes_hypotheses=top_h_ids,
                safety_approved=True,
            )
        )

    # 2. Read-Only Targeted Sensor / Calibration Cross-Check
    # Quantifies EIG of probing orthogonal/unobserved feature subset variance
    for idx, var in enumerate(cols[:4], start=1):
        if var == primary_target:
            continue
        v_cov, v_noise, X_v = _estimate_posterior_cov(world_model, df, var)
        # Select highest-leverage design rows (top leverage score h_ii)
        diag_lev = np.einsum("ij,jk,ik->i", X_v, v_cov, X_v)
        top_k = np.argsort(diag_lev)[-win_size:]
        eig, h_b, h_a = compute_eig_score(v_cov, v_noise, X_v[top_k])
        actions.append(
            ExperimentAction(
                action_id=f"obs_diag_{var}",
                name=f"Diagnostic Cross-Check on {var}",
                mode=ExperimentMode.READ_ONLY_OBSERVATION,
                target_variables=[var, primary_target],
                description=(
                    f"Sample high-leverage operating states of '{var}' (safe read-only) "
                    f"to reduce parameter uncertainty and cross-validate '{primary_target}'."
                ),
                expected_information_gain=round(eig, 4),
                uncertainty_before=round(h_b, 4),
                expected_uncertainty_after=round(h_a, 4),
                cost=0.8,
                distinguishes_hypotheses=top_h_ids,
                safety_approved=True,
            )
        )

    # 3. Sandboxed Active Perturbations (ONLY marked approved if sandbox mode is enabled!)
    actuators = [
        c for c in cols
        if role_map.get(c) in (VariableRole.CONTROL_ACTUATOR, VariableRole.SETPOINT)
    ] or cols[:2]
    for act in actuators[:3]:
        act_std = float(np.std(df[act].to_numpy(dtype=float)))
        delta_val = round(1.5 * max(act_std, 0.5), 3)
        # Construct hypothetical perturbed design matrix rows by shifting actuator columns by +1.5 std
        X_pert = X_all[-win_size:].copy()
        a_col = world_model.col_to_idx[act]
        d = len(cols)
        for l in range(lag):
            X_pert[:, l * d + a_col] += 1.5
        eig, h_b, h_a = compute_eig_score(cov, noise_var, X_pert)
        actions.append(
            ExperimentAction(
                action_id=f"sim_step_{act}",
                name=f"Sandbox Step Perturbation on {act} (+{delta_val})",
                mode=ExperimentMode.SANDBOX_PERTURBATION,
                target_variables=[act, primary_target],
                description=(
                    f"Apply isolated simulator excitation (+{delta_val} on '{act}') to break "
                    "closed-loop collinearity and test mechanistic response."
                ),
                expected_information_gain=round(eig, 4),
                uncertainty_before=round(h_b, 4),
                expected_uncertainty_after=round(h_a, 4),
                cost=2.0,
                distinguishes_hypotheses=top_h_ids,
                safety_approved=bool(safety_cfg.allow_sandbox_perturbations),
                perturbation_delta={act: delta_val},
            )
        )

    actions.sort(key=lambda a: a.expected_information_gain, reverse=True)
    return actions
