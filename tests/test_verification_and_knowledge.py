"""Unit tests for Verification Gate, Knowledge Evolution, Drift, Rollback & Safety Connectors."""

from __future__ import annotations

from pathlib import Path

import pytest

from aether.core.configuration import AetherConfig
from aether.core.exceptions import ReadOnlyViolationError, VerificationError
from aether.core.orchestration import AetherInvestigationEngine, LongGraphOrchestratorAdapter
from aether.core.types import VerificationStatus
from aether.environments.industrial_plant.simulator import (
    FaultScenario,
    IndustrialPlantSimulator,
    PlantSimulationConfig,
)
from aether.integrations.industrial_readonly import (
    ReadOnlyOpcUaAdapter,
    ReadOnlyThingsBoardAdapter,
)
from aether.knowledge.versioning import KnowledgeStore


def test_read_only_connectors_block_writes() -> None:
    with pytest.raises(ReadOnlyViolationError):
        ReadOnlyOpcUaAdapter("opc.tcp://localhost:4840").write_tag("ns=2;s=Valve", 50.0)
    with pytest.raises(ReadOnlyViolationError):
        ReadOnlyThingsBoardAdapter("https://tb.local", "dev-1").set_setpoint("reactor_sp", 90.0)


def test_knowledge_promotion_blocks_rejected_audit_and_supports_rollback(tmp_path: Path) -> None:
    store = KnowledgeStore(tmp_path)
    cfg = AetherConfig(random_seed=42)
    cfg.knowledge.store_dir = tmp_path
    engine = AetherInvestigationEngine(config=cfg, knowledge_store=store)

    sim1 = IndustrialPlantSimulator(PlantSimulationConfig(n_steps=700, seed=1, scenario=FaultScenario.HEALTHY_BASELINE))
    ds1, _ = sim1.simulate()
    r1 = engine.run_investigation(ds1, reference_end_idx=500, promote_knowledge=True)
    assert r1.audit_report.status == VerificationStatus.VALIDATED
    assert r1.knowledge_version is not None
    v1_id = r1.knowledge_version.version_id

    sim2 = IndustrialPlantSimulator(PlantSimulationConfig(n_steps=700, seed=2, scenario=FaultScenario.OPERATING_REGIME_SHIFT, fault_start_step=520))
    ds2, _ = sim2.simulate()
    r2 = engine.run_investigation(ds2, reference_end_idx=480, promote_knowledge=True)
    assert r2.drift_report is not None
    assert r2.drift_report.drift_detected
    assert r2.knowledge_version is not None
    v2_id = r2.knowledge_version.version_id
    assert v1_id != v2_id

    # Verify rollback restores v1 lineage cleanly
    rolled = store.rollback(v1_id, reason="Revert post-shift update")
    assert rolled.parent_version_id == v1_id
    assert rolled.rolled_back_from == v2_id
    assert rolled.status == VerificationStatus.VALIDATED

    # Verify rejected audits are blocked from promotion
    rejected_audit = r1.audit_report.model_copy(update={"status": VerificationStatus.REJECTED})
    with pytest.raises(VerificationError):
        store.promote(r1.system_graph, r1.causal_graph, r1.world_model, rejected_audit, "Should fail")


def test_longgraph_adapter_exposes_checkpointable_nodes(tmp_path: Path) -> None:
    cfg = AetherConfig()
    cfg.knowledge.store_dir = tmp_path
    adapter = LongGraphOrchestratorAdapter(AetherInvestigationEngine(config=cfg))
    registry = adapter.build_node_registry()
    assert set(registry.keys()) == {
        "discovery",
        "world_model",
        "causal_discovery",
        "anomaly_and_hypotheses",
        "experiments_and_counterfactuals",
        "verify_and_evolve",
    }
    sim = IndustrialPlantSimulator(PlantSimulationConfig(n_steps=450, seed=3))
    ds, _ = sim.simulate()
    report = adapter.run_investigation(ds, reference_end_idx=360)
    assert report.audit_report.status == VerificationStatus.VALIDATED
