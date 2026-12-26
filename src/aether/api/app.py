"""FastAPI server exposing JK AETHER discovery, reasoning, verification, and knowledge APIs."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from aether import __version__
from aether.benchmark.evaluator import FullBenchmarkReport, run_industrial_benchmark
from aether.core.configuration import AetherConfig
from aether.core.exceptions import ReadOnlyViolationError, RollbackError
from aether.core.orchestration import AetherInvestigationEngine, InvestigationContext
from aether.core.types import (
    CounterfactualQuery,
    CounterfactualResult,
    ExperimentAction,
    ExperimentResult,
    InvestigationReport,
    KnowledgeVersion,
    SignalDataset,
)
from aether.environments.industrial_plant.simulator import (
    FaultScenario,
    IndustrialPlantGroundTruth,
    IndustrialPlantSimulator,
    PlantSimulationConfig,
)
from aether.knowledge.versioning import KnowledgeStore
from aether.scientific_engines.counterfactuals import run_counterfactual_analysis
from aether.scientific_engines.experimentation import SandboxExperimentExecutor


class SimulateInvestigationRequest(BaseModel):
    scenario: FaultScenario = FaultScenario.SENSOR_DRIFT
    n_steps: int = Field(default=820, ge=150, le=3000)
    fault_start_step: int = Field(default=560, ge=100, le=2800)
    fault_magnitude: float = Field(default=1.0, ge=0.2, le=3.0)
    seed: int = 42
    reference_end_idx: int = Field(default=520, ge=80, le=2600)
    execute_top_experiment: bool = True
    reveal_ground_truth: bool = True


class TelemetrySeriesBundle(BaseModel):
    timestamps: list[str]
    series: dict[str, list[float]]
    anomaly_score: list[float]
    lag_offset: int
    reference_end_idx: int


class SimulationInvestigationResponse(BaseModel):
    report: InvestigationReport
    telemetry: TelemetrySeriesBundle
    ground_truth: IndustrialPlantGroundTruth | None = None


class CounterfactualApiRequest(BaseModel):
    intervention_var: str
    intervention_delta: float
    target_var: str
    horizon: int = Field(default=16, ge=4, le=60)
    monte_carlo_runs: int = Field(default=80, ge=20, le=300)


class RollbackRequest(BaseModel):
    reason: str = "Manual operator rollback via AETHER Console"


class _SessionCache:
    """Holds the most recent active investigation state for interactive counterfactuals/experiments."""

    def __init__(self) -> None:
        self.last_ctx: InvestigationContext | None = None
        self.last_report: InvestigationReport | None = None
        self.last_sim: IndustrialPlantSimulator | None = None


def create_app(store_dir: str | Path = ".aether_store") -> FastAPI:
    app = FastAPI(
        title="JK AETHER — Autonomous Intelligence & Discovery Engine",
        version=__version__,
        description="Closed-loop scientific discovery, world modeling, causal inference, and verified knowledge evolution.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    cfg = AetherConfig()
    cfg.knowledge.store_dir = Path(store_dir)
    store = KnowledgeStore(store_dir)
    engine = AetherInvestigationEngine(config=cfg, knowledge_store=store)
    cache = _SessionCache()

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "read_only_external": cfg.safety.read_only_external,
            "sandbox_perturbations_allowed": cfg.safety.allow_sandbox_perturbations,
        }

    @app.get("/api/scenarios")
    def list_scenarios() -> list[dict[str, str]]:
        descriptions = {
            FaultScenario.HEALTHY_BASELINE: "Normal multi-regime operation with active closed-loop PI cooling.",
            FaultScenario.SENSOR_DRIFT: "Measurement-only calibration drift on preheater_outlet_temp.",
            FaultScenario.EQUIPMENT_DEGRADATION: "Cooling jacket fouling + compressor bearing wear.",
            FaultScenario.OPERATING_REGIME_SHIFT: "Exogenous throughput and feed temperature regime transition.",
            FaultScenario.STRUCTURAL_COUPLING_CHANGE: "Emerging bypass coupling between feed_flow, pressure, and vibration.",
        }
        return [{"id": s.value, "description": descriptions[s]} for s in FaultScenario]

    @app.post("/api/investigate/simulate", response_model=SimulationInvestigationResponse)
    def investigate_simulated_plant(req: SimulateInvestigationRequest) -> SimulationInvestigationResponse:
        sim = IndustrialPlantSimulator(
            PlantSimulationConfig(
                n_steps=req.n_steps,
                seed=req.seed,
                scenario=req.scenario,
                fault_start_step=min(req.fault_start_step, req.n_steps - 30),
                fault_magnitude=req.fault_magnitude,
                include_metadata_hints=False,
            )
        )
        dataset, gt = sim.simulate()
        ref_end = min(req.reference_end_idx, req.n_steps - 60)
        report, ctx = engine.run_investigation_with_context(
            dataset=dataset,
            reference_end_idx=ref_end,
            sandbox_simulator=sim,
            execute_top_experiment=req.execute_top_experiment,
            promote_knowledge=True,
        )
        cache.last_ctx = ctx
        cache.last_report = report
        cache.last_sim = sim

        # Build compact telemetry series for dashboard charts
        assert ctx.cleaned_dataset is not None
        df = ctx.cleaned_dataset.dataframe
        lag = int(ctx.diagnostics["lag_offset"][0])
        unified = ctx.diagnostics["unified_score"].tolist()
        padded_score = [0.0] * lag + [round(float(v), 4) for v in unified]
        telemetry = TelemetrySeriesBundle(
            timestamps=df[dataset.timestamp_col].astype(str).tolist(),
            series={c: [round(float(x), 4) for x in df[c].tolist()] for c in dataset.signal_columns},
            anomaly_score=padded_score,
            lag_offset=lag,
            reference_end_idx=ref_end,
        )
        return SimulationInvestigationResponse(
            report=report,
            telemetry=telemetry,
            ground_truth=gt if req.reveal_ground_truth else None,
        )

    @app.post("/api/investigate/csv", response_model=InvestigationReport)
    async def investigate_csv(
        file: UploadFile = File(...),
        timestamp_col: str = "timestamp",
    ) -> InvestigationReport:
        content = await file.read()
        try:
            df = pd.read_csv(io.BytesIO(content))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid CSV file: {exc}") from exc

        dataset = SignalDataset(
            dataset_id=Path(file.filename or "uploaded_csv").stem,
            dataframe=df,
            timestamp_col=timestamp_col,
            metadata={"source": "csv_upload", "read_only": True},
        )
        report = engine.run_investigation(dataset, promote_knowledge=True)
        cache.last_report = report
        cache.last_sim = None
        return report

    @app.post("/api/counterfactual", response_model=CounterfactualResult)
    def run_counterfactual(req: CounterfactualApiRequest) -> CounterfactualResult:
        if cache.last_ctx is None or cache.last_ctx.world_model is None:
            raise HTTPException(
                status_code=400,
                detail="Run an investigation first so a fitted world model is active.",
            )
        ctx = cache.last_ctx
        assert ctx.cleaned_dataset is not None and ctx.world_model is not None
        query = CounterfactualQuery(
            intervention_var=req.intervention_var,
            intervention_delta=req.intervention_delta,
            start_step=max(ctx.world_model.lag_order + 5, ctx.reference_end_idx - 25),
            horizon=req.horizon,
            target_var=req.target_var,
            monte_carlo_runs=req.monte_carlo_runs,
        )
        try:
            return run_counterfactual_analysis(ctx.cleaned_dataset, ctx.world_model, query)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/experiment/execute/{action_id}", response_model=ExperimentResult)
    def execute_experiment(action_id: str) -> ExperimentResult:
        if cache.last_ctx is None or cache.last_ctx.world_model is None:
            raise HTTPException(status_code=400, detail="No active investigation found.")
        ctx = cache.last_ctx
        action: ExperimentAction | None = next(
            (a for a in ctx.recommended_experiments if a.action_id == action_id), None
        )
        if action is None:
            raise HTTPException(status_code=404, detail=f"Experiment '{action_id}' not found.")
        executor = SandboxExperimentExecutor(safety=cfg.safety, simulator=cache.last_sim)
        try:
            assert ctx.cleaned_dataset is not None and ctx.world_model is not None
            return executor.execute(action, ctx.cleaned_dataset, ctx.world_model, ctx.hypotheses)
        except ReadOnlyViolationError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @app.get("/api/benchmark", response_model=FullBenchmarkReport)
    def benchmark(seed: int = 42) -> FullBenchmarkReport:
        return run_industrial_benchmark(seed=seed)

    @app.get("/api/knowledge/versions", response_model=list[KnowledgeVersion])
    def knowledge_versions() -> list[KnowledgeVersion]:
        return store.list_versions()

    @app.post("/api/knowledge/rollback/{version_id}", response_model=KnowledgeVersion)
    def rollback_version(version_id: str, req: RollbackRequest) -> KnowledgeVersion:
        try:
            return store.rollback(version_id, reason=req.reason)
        except RollbackError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/events")
    def list_events() -> list[dict[str, Any]]:
        return [e.model_dump() for e in engine.event_bus.history]

    return app


app = create_app()
