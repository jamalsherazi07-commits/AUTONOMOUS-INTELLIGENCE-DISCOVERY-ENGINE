"""Integration tests for FastAPI endpoints and full industrial benchmark."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from aether.api.app import create_app
from aether.benchmark.evaluator import run_industrial_benchmark
from aether.environments.industrial_plant.simulator import (
    IndustrialPlantSimulator,
    PlantSimulationConfig,
)


def test_api_end_to_end_flow(tmp_path: Path) -> None:
    app = create_app(store_dir=tmp_path)
    client = TestClient(app)

    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["read_only_external"] is True

    scens = client.get("/api/scenarios")
    assert scens.status_code == 200
    assert len(scens.json()) == 5

    resp = client.post(
        "/api/investigate/simulate",
        json={
            "scenario": "sensor_drift",
            "n_steps": 680,
            "fault_start_step": 460,
            "reference_end_idx": 420,
            "seed": 42,
        },
    )
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["report"]["audit_report"]["status"] == "validated"
    assert len(payload["telemetry"]["timestamps"]) == 680
    assert len(payload["report"]["hypotheses"]) == 4

    cf = client.post(
        "/api/counterfactual",
        json={
            "intervention_var": "pump_speed",
            "intervention_delta": 120.0,
            "target_var": "feed_flow",
            "horizon": 12,
            "monte_carlo_runs": 30,
        },
    )
    assert cf.status_code == 200
    assert cf.json()["mean_causal_effect"] > 0.2

    vers = client.get("/api/knowledge/versions")
    assert vers.status_code == 200
    versions = vers.json()
    assert len(versions) >= 1

    # Execute a recommended read-only experiment action via API
    actions = payload["report"]["recommended_experiments"]
    ro_action = next(a for a in actions if a["mode"] == "read_only_observation")
    exp_resp = client.post(f"/api/experiment/execute/{ro_action['action_id']}")
    assert exp_resp.status_code == 200
    assert exp_resp.json()["realized_information_gain"] >= 0.0

    # Underpowered short CSV capture (240 rows -> 156 ref rows, ratio 3.55 < 5.0) must be REJECTED by VerificationGate
    short_sim = IndustrialPlantSimulator(PlantSimulationConfig(n_steps=240, seed=11))
    short_ds, _ = short_sim.simulate()
    short_resp = client.post(
        "/api/investigate/csv",
        files={"file": ("short_capture.csv", short_ds.dataframe.to_csv(index=False).encode("utf-8"), "text/csv")},
    )
    assert short_resp.status_code == 200
    assert short_resp.json()["audit_report"]["status"] == "rejected"

    # Sufficiently powered CSV capture (420 rows -> 273 ref rows) passes VerificationGate
    sim = IndustrialPlantSimulator(PlantSimulationConfig(n_steps=420, seed=11))
    ds, _ = sim.simulate()
    csv_bytes = ds.dataframe.to_csv(index=False).encode("utf-8")
    csv_resp = client.post(
        "/api/investigate/csv",
        files={"file": ("plant_capture.csv", csv_bytes, "text/csv")},
    )
    assert csv_resp.status_code == 200
    assert csv_resp.json()["audit_report"]["status"] == "validated"

    # Test knowledge rollback endpoint
    target_vid = versions[0]["version_id"]
    rb_resp = client.post(
        f"/api/knowledge/rollback/{target_vid}",
        json={"reason": "API integration rollback check"},
    )
    assert rb_resp.status_code == 200
    assert rb_resp.json()["parent_version_id"] == target_vid


def test_full_ground_truth_benchmark_passes() -> None:
    report = run_industrial_benchmark(seed=42)
    assert report.overall_passed is True
    assert report.hypothesis_accuracy >= 0.75
    assert report.mean_world_model_r2 >= 0.80
    assert report.rollback_verified is True
