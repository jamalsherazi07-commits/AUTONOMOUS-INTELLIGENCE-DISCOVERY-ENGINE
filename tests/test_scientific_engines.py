"""Unit tests for Engines 03–07 (Causal, Anomaly, Hypotheses, EIG, Counterfactuals)."""

from __future__ import annotations

import pytest

from aether.core.configuration import SafetyBoundaryConfig
from aether.core.exceptions import ReadOnlyViolationError
from aether.core.types import (
    CounterfactualQuery,
    ExperimentAction,
    ExperimentMode,
    HypothesisCategory,
)
from aether.discovery.ingestion import validate_and_align
from aether.environments.industrial_plant.simulator import (
    FaultScenario,
    IndustrialPlantSimulator,
    PlantSimulationConfig,
)
from aether.scientific_engines.active_learning import rank_experiments
from aether.scientific_engines.anomaly_detection import detect_anomalies
from aether.scientific_engines.causal_discovery import discover_causal_graph
from aether.scientific_engines.counterfactuals import run_counterfactual_analysis
from aether.scientific_engines.experimentation import SandboxExperimentExecutor
from aether.scientific_engines.hypothesis_generation import generate_competing_hypotheses
from aether.world_model.model_selection import select_world_model


def test_causal_discovery_recovers_physical_links_and_feedback_cycle() -> None:
    sim = IndustrialPlantSimulator(
        PlantSimulationConfig(n_steps=700, seed=42, scenario=FaultScenario.HEALTHY_BASELINE)
    )
    ds, _ = sim.simulate()
    cleaned, quality = validate_and_align(ds)
    cg = discover_causal_graph(cleaned, quality.variable_profiles, end_idx=600)

    edge_pairs = {(e.source, e.target) for e in cg.edges}
    # Core true physical links must be identified despite feedback
    assert ("pump_speed", "feed_flow") in edge_pairs
    assert ("coolant_valve_cmd", "coolant_flow") in edge_pairs
    assert ("reactor_temp", "coolant_valve_cmd") in edge_pairs
    assert len(cg.feedback_cycles) >= 1


@pytest.mark.parametrize(
    ("scenario", "expected_category"),
    [
        (FaultScenario.SENSOR_DRIFT, HypothesisCategory.SENSOR_DRIFT),
        (FaultScenario.EQUIPMENT_DEGRADATION, HypothesisCategory.EQUIPMENT_DEGRADATION),
        (FaultScenario.OPERATING_REGIME_SHIFT, HypothesisCategory.OPERATING_REGIME_SHIFT),
        (FaultScenario.STRUCTURAL_COUPLING_CHANGE, HypothesisCategory.STRUCTURAL_COUPLING_CHANGE),
    ],
)
def test_anomaly_and_competing_hypothesis_discrimination(
    scenario: FaultScenario,
    expected_category: HypothesisCategory,
) -> None:
    sim = IndustrialPlantSimulator(
        PlantSimulationConfig(
            n_steps=820,
            seed=42,
            scenario=scenario,
            fault_start_step=560,
        )
    )
    ds, _ = sim.simulate()
    cleaned, quality = validate_and_align(ds)
    winner, _, _ = select_world_model(cleaned, fit_end_idx=520)
    cg = discover_causal_graph(cleaned, quality.variable_profiles, end_idx=520)
    episodes, diag = detect_anomalies(cleaned, winner, reference_end_idx=520)

    assert len(episodes) >= 1
    assert any(ep.end_idx >= 560 for ep in episodes)

    hyps = generate_competing_hypotheses(
        episode=episodes[-1],
        dataset=cleaned,
        causal_graph=cg,
        profiles=quality.variable_profiles,
        diagnostics=diag,
        reference_end_idx=520,
    )
    assert len(hyps) == 4
    assert abs(sum(h.posterior_probability for h in hyps) - 1.0) < 1e-2
    assert hyps[0].category == expected_category


def test_eig_and_safety_boundary_on_perturbations() -> None:
    sim = IndustrialPlantSimulator(
        PlantSimulationConfig(n_steps=700, seed=5, scenario=FaultScenario.SENSOR_DRIFT, fault_start_step=500)
    )
    ds, _ = sim.simulate()
    cleaned, quality = validate_and_align(ds)
    winner, _, _ = select_world_model(cleaned, fit_end_idx=460)
    cg = discover_causal_graph(cleaned, quality.variable_profiles, end_idx=460)
    eps, diag = detect_anomalies(cleaned, winner, reference_end_idx=460)
    hyps = generate_competing_hypotheses(eps[-1], cleaned, cg, quality.variable_profiles, diag, 460)

    actions = rank_experiments(
        cleaned,
        winner,
        hyps,
        quality.variable_profiles,
        safety=SafetyBoundaryConfig(allow_sandbox_perturbations=False),
    )
    assert len(actions) >= 4
    assert all(a.expected_information_gain >= 0.0 for a in actions)

    pert_action = next(a for a in actions if a.mode == ExperimentMode.SANDBOX_PERTURBATION)
    assert not pert_action.safety_approved

    strict_executor = SandboxExperimentExecutor(
        safety=SafetyBoundaryConfig(allow_sandbox_perturbations=False),
        simulator=None,
    )
    with pytest.raises(ReadOnlyViolationError):
        strict_executor.execute(pert_action, cleaned, winner, hyps)

    obs_action = next(a for a in actions if a.mode == ExperimentMode.READ_ONLY_OBSERVATION)
    obs_res = strict_executor.execute(obs_action, cleaned, winner, hyps)
    assert obs_res.realized_information_gain >= 0.0


def test_counterfactual_do_intervention_produces_physical_effect() -> None:
    sim = IndustrialPlantSimulator(
        PlantSimulationConfig(n_steps=600, seed=9, scenario=FaultScenario.HEALTHY_BASELINE)
    )
    ds, _ = sim.simulate()
    cleaned, _ = validate_and_align(ds)
    winner, _, _ = select_world_model(cleaned, fit_end_idx=500)

    res = run_counterfactual_analysis(
        cleaned,
        winner,
        CounterfactualQuery(
            intervention_var="pump_speed",
            intervention_delta=150.0,
            start_step=470,
            horizon=15,
            target_var="feed_flow",
            monte_carlo_runs=50,
        ),
    )
    assert len(res.factual_trajectory) == 15
    assert len(res.counterfactual_mean) == 15
    assert res.mean_causal_effect > 0.5
    assert all(lo <= hi for lo, hi in zip(res.counterfactual_lower_90, res.counterfactual_upper_90))
