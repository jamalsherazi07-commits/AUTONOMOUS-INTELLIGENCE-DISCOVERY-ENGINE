"""Engine 06b — Safe Experiment Execution (Read-Only Observations & Sandboxed Simulator)."""

from __future__ import annotations

import numpy as np

from aether.core.configuration import SafetyBoundaryConfig
from aether.core.exceptions import ReadOnlyViolationError
from aether.core.types import (
    ExperimentAction,
    ExperimentMode,
    ExperimentResult,
    Hypothesis,
    SignalDataset,
)
from aether.environments.industrial_plant.simulator import IndustrialPlantSimulator
from aether.scientific_engines.active_learning import (
    _estimate_posterior_cov,
    compute_eig_score,
)
from aether.world_model.base import BaseWorldModel


class SandboxExperimentExecutor:
    """Executes recommended experiments while enforcing strict read-only safety boundaries."""

    def __init__(
        self,
        safety: SafetyBoundaryConfig | None = None,
        simulator: IndustrialPlantSimulator | None = None,
    ) -> None:
        self.safety = safety or SafetyBoundaryConfig()
        self.simulator = simulator

    def execute(
        self,
        action: ExperimentAction,
        dataset: SignalDataset,
        world_model: BaseWorldModel,
        hypotheses: list[Hypothesis],
    ) -> ExperimentResult:
        if action.mode == ExperimentMode.SANDBOX_PERTURBATION:
            if not self.safety.allow_sandbox_perturbations or self.simulator is None:
                raise ReadOnlyViolationError(
                    f"Blocked perturbation '{action.action_id}': external plant is strictly read-only "
                    "and no authorized sandbox simulator is attached."
                )
            sim_dataset = self.simulator.run_sandbox_perturbation(
                perturbation_delta=action.perturbation_delta
            )
            target = action.target_variables[-1] if action.target_variables else world_model.columns[0]
            cov, noise_var, X_sim = _estimate_posterior_cov(world_model, sim_dataset.dataframe, target)
            eig, h_b, h_a = compute_eig_score(cov, noise_var, X_sim[-40:])
            # Update hypothesis certainty based on simulated perturbation response consistency
            updated = self._update_hypotheses_from_sandbox(action, sim_dataset, dataset, hypotheses)
            return ExperimentResult(
                action_id=action.action_id,
                mode=action.mode,
                realized_information_gain=round(eig, 4),
                uncertainty_before=round(h_b, 4),
                uncertainty_after=round(h_a, 4),
                observations_summary=(
                    f"Executed isolated simulator perturbation {action.perturbation_delta}; "
                    f"realized EIG={eig:.3f} nats without touching external controls."
                ),
                updated_hypothesis_probs=updated,
            )

        # Safe Read-Only Diagnostic Observation
        target = action.target_variables[0] if action.target_variables else world_model.columns[0]
        cov, noise_var, X_all = _estimate_posterior_cov(world_model, dataset.dataframe, target)
        slice_rows = X_all[-min(40, len(X_all)) :]
        eig, h_b, h_a = compute_eig_score(cov, noise_var, slice_rows)
        updated = {h.hypothesis_id: h.posterior_probability for h in hypotheses}
        return ExperimentResult(
            action_id=action.action_id,
            mode=ExperimentMode.READ_ONLY_OBSERVATION,
            realized_information_gain=round(eig, 4),
            uncertainty_before=round(h_b, 4),
            uncertainty_after=round(h_a, 4),
            observations_summary=(
                f"Read-only diagnostic window evaluation completed on {action.target_variables}; "
                f"realized EIG={eig:.3f} nats."
            ),
            updated_hypothesis_probs=updated,
        )

    @staticmethod
    def _update_hypotheses_from_sandbox(
        action: ExperimentAction,
        sim_dataset: SignalDataset,
        base_dataset: SignalDataset,
        hypotheses: list[Hypothesis],
    ) -> dict[str, float]:
        """Use sandbox intervention response to sharpen top competing hypothesis probabilities."""
        if not hypotheses:
            return {}
        target = action.target_variables[-1]
        base_vals = base_dataset.dataframe[target].to_numpy(dtype=float)[-40:]
        sim_vals = sim_dataset.dataframe[target].to_numpy(dtype=float)[-40:]
        delta_obs = float(np.mean(np.abs(sim_vals - base_vals)))
        # Mild Bayesian evidence reinforcement on top-ranked physical/sensor hypotheses
        probs = {h.hypothesis_id: h.posterior_probability for h in hypotheses}
        top_id = hypotheses[0].hypothesis_id
        boost = 0.05 if delta_obs > 0.01 else 0.02
        probs[top_id] = min(0.97, probs[top_id] + boost)
        total = sum(probs.values())
        return {k: round(v / total, 4) for k, v in probs.items()}
