"""Unit tests for Engine 01 (Discovery) and Engine 02 (World Model & Selection)."""

from __future__ import annotations

import pytest

from aether.core.configuration import WorldModelConfig
from aether.core.exceptions import InsufficientDataError
from aether.core.types import SignalDataset
from aether.discovery.ingestion import validate_and_align
from aether.discovery.relationship_mapping import build_dependency_graph
from aether.environments.industrial_plant.simulator import (
    FaultScenario,
    IndustrialPlantSimulator,
    PlantSimulationConfig,
)
from aether.world_model.bayesian_models import BayesianStateSpaceModel
from aether.world_model.model_selection import select_world_model


def test_discovery_profiles_and_entities_on_blinded_plant() -> None:
    sim = IndustrialPlantSimulator(
        PlantSimulationConfig(n_steps=400, seed=7, scenario=FaultScenario.HEALTHY_BASELINE)
    )
    dataset, gt = sim.simulate()
    cleaned, quality = validate_and_align(dataset)

    assert quality.n_samples == 400
    assert quality.n_variables == 11
    assert quality.overall_quality_score > 0.85
    assert len(quality.dataset_sha256) == 64

    sys_graph = build_dependency_graph(cleaned, quality.variable_profiles)
    assert len(sys_graph.edges) >= 12
    assert len(sys_graph.entities) >= 2
    discovered_vars = {v for ent in sys_graph.entities for v in ent.variables}
    assert discovered_vars == set(dataset.signal_columns)


def test_discovery_rejects_short_dataset() -> None:
    sim = IndustrialPlantSimulator(PlantSimulationConfig(n_steps=100))
    ds, _ = sim.simulate()
    short = ds.copy_with_df(ds.dataframe.iloc[:15].reset_index(drop=True))
    with pytest.raises(InsufficientDataError):
        validate_and_align(short)


def test_world_model_selection_beats_baseline_and_decomposes_uncertainty() -> None:
    sim = IndustrialPlantSimulator(
        PlantSimulationConfig(n_steps=600, seed=12, scenario=FaultScenario.HEALTHY_BASELINE)
    )
    dataset, _ = sim.simulate()
    cleaned, _ = validate_and_align(dataset)
    winner, summary, fitted = select_world_model(
        cleaned, config=WorldModelConfig(lag_order=2), fit_end_idx=480
    )

    assert summary.selected_model_name in {
        "LinearVARX",
        "BayesianStateSpace",
        "NonlinearNARX",
    }
    sel_metrics = next(c for c in summary.candidates if c.is_selected)
    base_metrics = next(
        c for c in summary.candidates if c.model_name == "PersistenceBaseline"
    )
    assert sel_metrics.rmse < base_metrics.rmse
    assert sel_metrics.r2 > 0.80
    assert 0.65 <= sel_metrics.coverage_90 <= 0.99

    bayes = fitted["BayesianStateSpace"]
    assert isinstance(bayes, BayesianStateSpaceModel)
    pred = bayes.predict_sequence(cleaned.dataframe.iloc[400:460].reset_index(drop=True))
    assert (pred.std_epistemic >= 0).all()
    assert (pred.std_aleatoric > 0).all()
