"""Engine 07 — Simulation, do(X) Counterfactual Inference & Sensitivity Analysis."""

from __future__ import annotations

import numpy as np

from aether.core.types import (
    CounterfactualQuery,
    CounterfactualResult,
    SignalDataset,
)
from aether.world_model.base import BaseWorldModel


def run_counterfactual_analysis(
    dataset: SignalDataset,
    world_model: BaseWorldModel,
    query: CounterfactualQuery,
) -> CounterfactualResult:
    """Abduction-Action-Prediction counterfactual inference using the learned world model.

    Abduction: extract factual history & noise envelope from the seed window.
    Action: apply do(intervention_var += intervention_delta) across the horizon.
    Prediction: compare Monte Carlo intervened trajectories against factual rollout,
    and compute first-order variable sensitivities on target_var.
    """
    df = dataset.dataframe
    lag = world_model.lag_order
    cols = world_model.columns
    if query.intervention_var not in cols or query.target_var not in cols:
        raise ValueError("Both intervention_var and target_var must belong to world_model.columns.")

    start = query.start_step if query.start_step >= lag else max(lag, len(df) - query.horizon - 1)
    start = min(start, max(lag, len(df) - 1))
    seed_win = df.iloc[start - lag : start]

    # Factual trajectory (baseline without intervention)
    fact_mean, _, _ = world_model.rollout(
        seed_window=seed_win,
        horizon=query.horizon,
        interventions=None,
        n_mc=query.monte_carlo_runs,
    )

    # Counterfactual trajectory with sustained intervention
    delta_arr = np.full(query.horizon, query.intervention_delta, dtype=float)
    cf_mean, cf_low, cf_high = world_model.rollout(
        seed_window=seed_win,
        horizon=query.horizon,
        interventions={query.intervention_var: delta_arr},
        n_mc=query.monte_carlo_runs,
    )

    t_idx = world_model.col_to_idx[query.target_var]
    factual_traj = fact_mean[:, t_idx]
    cf_traj = cf_mean[:, t_idx]
    effect = cf_traj - factual_traj

    # Sensitivity analysis: perturb each variable by +1.0 std and measure target response
    sensitivities: dict[str, float] = {}
    for var in cols:
        if var == query.target_var:
            continue
        v_std = float(world_model.scale_[world_model.col_to_idx[var]])
        pert = np.full(min(10, query.horizon), v_std, dtype=float)
        p_mean, _, _ = world_model.rollout(
            seed_window=seed_win,
            horizon=min(10, query.horizon),
            interventions={var: pert},
            n_mc=30,
        )
        t_std = float(world_model.scale_[t_idx])
        resp = float(np.mean(np.abs(p_mean[:, t_idx] - factual_traj[: len(p_mean)]))) / max(t_std, 1e-6)
        sensitivities[var] = round(resp, 4)

    sorted_sens = dict(
        sorted(sensitivities.items(), key=lambda kv: kv[1], reverse=True)
    )

    return CounterfactualResult(
        intervention_var=query.intervention_var,
        intervention_delta=query.intervention_delta,
        target_var=query.target_var,
        horizon=query.horizon,
        factual_trajectory=[round(float(v), 4) for v in factual_traj],
        counterfactual_mean=[round(float(v), 4) for v in cf_traj],
        counterfactual_lower_90=[round(float(v), 4) for v in cf_low[:, t_idx]],
        counterfactual_upper_90=[round(float(v), 4) for v in cf_high[:, t_idx]],
        mean_causal_effect=round(float(np.mean(effect)), 4),
        peak_causal_effect=round(float(effect[int(np.argmax(np.abs(effect)))]), 4),
        sensitivity_ranking=sorted_sens,
    )
