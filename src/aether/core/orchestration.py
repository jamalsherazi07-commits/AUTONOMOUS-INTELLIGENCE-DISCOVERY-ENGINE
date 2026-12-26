"""Closed-loop scientific investigation orchestrator & LongGraph adapter."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from aether.core.configuration import AetherConfig
from aether.core.event_bus import EventBus
from aether.core.exceptions import VerificationError
from aether.core.types import (
    CounterfactualQuery,
    CounterfactualResult,
    ExperimentMode,
    ExperimentResult,
    Hypothesis,
    InvestigationReport,
    KnowledgeVersion,
    SignalDataset,
)
from aether.discovery.ingestion import validate_and_align
from aether.discovery.relationship_mapping import build_dependency_graph
from aether.environments.industrial_plant.simulator import IndustrialPlantSimulator
from aether.knowledge.drift import detect_distribution_and_model_drift
from aether.knowledge.versioning import KnowledgeStore
from aether.scientific_engines.active_learning import rank_experiments
from aether.scientific_engines.anomaly_detection import detect_anomalies
from aether.scientific_engines.causal_discovery import discover_causal_graph
from aether.scientific_engines.counterfactuals import run_counterfactual_analysis
from aether.scientific_engines.experimentation import SandboxExperimentExecutor
from aether.scientific_engines.hypothesis_generation import generate_competing_hypotheses
from aether.verification.validation import VerificationGate
from aether.world_model.base import BaseWorldModel
from aether.world_model.model_selection import select_world_model


@dataclass
class InvestigationContext:
    """Checkpointable state object designed for standalone execution or LongGraph orchestration."""

    investigation_id: str
    dataset: SignalDataset
    reference_end_idx: int
    cleaned_dataset: SignalDataset | None = None
    quality_report: Any = None
    system_graph: Any = None
    world_model: BaseWorldModel | None = None
    world_model_summary: Any = None
    causal_graph: Any = None
    anomalies: list[Any] = field(default_factory=list)
    diagnostics: dict[str, np.ndarray] = field(default_factory=dict)
    hypotheses: list[Hypothesis] = field(default_factory=list)
    recommended_experiments: list[Any] = field(default_factory=list)
    experiment_results: list[ExperimentResult] = field(default_factory=list)
    counterfactuals: list[CounterfactualResult] = field(default_factory=list)
    audit_report: Any = None
    drift_report: Any = None
    knowledge_version: KnowledgeVersion | None = None


class AetherInvestigationEngine:
    """Coordinates the full Discover -> Model -> Hypothesize -> Experiment -> Verify -> Evolve loop."""

    def __init__(
        self,
        config: AetherConfig | None = None,
        event_bus: EventBus | None = None,
        knowledge_store: KnowledgeStore | None = None,
    ) -> None:
        self.config = config or AetherConfig()
        self.event_bus = event_bus or EventBus()
        self.knowledge_store = knowledge_store or KnowledgeStore(self.config.knowledge.store_dir)
        self.verifier = VerificationGate(self.config)

    def run_investigation_with_context(
        self,
        dataset: SignalDataset,
        reference_end_idx: int | None = None,
        sandbox_simulator: IndustrialPlantSimulator | None = None,
        execute_top_experiment: bool = False,
        counterfactual_query: CounterfactualQuery | None = None,
        promote_knowledge: bool = True,
    ) -> tuple[InvestigationReport, InvestigationContext]:
        inv_id = f"inv_{uuid.uuid4().hex[:10]}"
        ref_end = reference_end_idx if reference_end_idx is not None else int(dataset.n_samples * 0.65)
        ctx = InvestigationContext(
            investigation_id=inv_id,
            dataset=dataset,
            reference_end_idx=ref_end,
        )

        self.stage_discovery(ctx)
        self.stage_world_model(ctx)
        self.stage_causal_discovery(ctx)
        self.stage_anomaly_and_hypotheses(ctx)
        self.stage_experiments_and_counterfactuals(
            ctx,
            sandbox_simulator=sandbox_simulator,
            execute_top_experiment=execute_top_experiment,
            counterfactual_query=counterfactual_query,
        )
        self.stage_verify_and_evolve(ctx, promote_knowledge=promote_knowledge)

        summary = self._compose_executive_summary(ctx)
        report = InvestigationReport(
            investigation_id=ctx.investigation_id,
            dataset_id=dataset.dataset_id,
            quality_report=ctx.quality_report,
            system_graph=ctx.system_graph,
            world_model=ctx.world_model_summary,
            causal_graph=ctx.causal_graph,
            anomalies=ctx.anomalies,
            hypotheses=ctx.hypotheses,
            recommended_experiments=ctx.recommended_experiments,
            experiment_results=ctx.experiment_results,
            counterfactuals=ctx.counterfactuals,
            audit_report=ctx.audit_report,
            drift_report=ctx.drift_report,
            knowledge_version=ctx.knowledge_version,
            executive_summary=summary,
        )
        return report, ctx

    def run_investigation(
        self,
        dataset: SignalDataset,
        reference_end_idx: int | None = None,
        sandbox_simulator: IndustrialPlantSimulator | None = None,
        execute_top_experiment: bool = False,
        counterfactual_query: CounterfactualQuery | None = None,
        promote_knowledge: bool = True,
    ) -> InvestigationReport:
        report, _ = self.run_investigation_with_context(
            dataset=dataset,
            reference_end_idx=reference_end_idx,
            sandbox_simulator=sandbox_simulator,
            execute_top_experiment=execute_top_experiment,
            counterfactual_query=counterfactual_query,
            promote_knowledge=promote_knowledge,
        )
        return report

    def stage_discovery(self, ctx: InvestigationContext) -> None:
        cleaned, quality = validate_and_align(ctx.dataset)
        # Discover structural dependency graph on clean reference baseline window
        ref_slice = cleaned.copy_with_df(cleaned.dataframe.iloc[: ctx.reference_end_idx].reset_index(drop=True))
        sys_graph = build_dependency_graph(
            ref_slice,
            quality.variable_profiles,
            config=self.config.discovery,
            seed=self.config.random_seed,
        )
        ctx.cleaned_dataset = cleaned
        ctx.quality_report = quality
        ctx.system_graph = sys_graph
        self.event_bus.publish(
            "discovery",
            "environment_discovery",
            {
                "n_variables": quality.n_variables,
                "n_entities": len(sys_graph.entities),
                "n_dependency_edges": len(sys_graph.edges),
            },
        )

    def stage_world_model(self, ctx: InvestigationContext) -> None:
        assert ctx.cleaned_dataset is not None
        winner, summary, _ = select_world_model(
            ctx.cleaned_dataset,
            config=self.config.world_model,
            seed=self.config.random_seed,
            fit_end_idx=ctx.reference_end_idx,
        )
        ctx.world_model = winner
        ctx.world_model_summary = summary
        self.event_bus.publish(
            "world_model",
            "model_selection",
            {"selected": summary.selected_model_name},
        )

    def stage_causal_discovery(self, ctx: InvestigationContext) -> None:
        assert ctx.cleaned_dataset is not None
        causal_graph = discover_causal_graph(
            ctx.cleaned_dataset,
            profiles=ctx.quality_report.variable_profiles,
            config=self.config.causal,
            end_idx=ctx.reference_end_idx,
        )
        ctx.causal_graph = causal_graph
        self.event_bus.publish(
            "causal",
            "causal_discovery",
            {
                "n_edges": len(causal_graph.edges),
                "feedback_cycles": len(causal_graph.feedback_cycles),
            },
        )

    def stage_anomaly_and_hypotheses(self, ctx: InvestigationContext) -> None:
        assert ctx.cleaned_dataset is not None and ctx.world_model is not None
        episodes, diagnostics = detect_anomalies(
            ctx.cleaned_dataset,
            ctx.world_model,
            config=self.config.anomaly,
            reference_end_idx=ctx.reference_end_idx,
            seed=self.config.random_seed,
        )
        ctx.anomalies = episodes
        ctx.diagnostics = diagnostics

        all_hypotheses: list[Hypothesis] = []
        for ep in episodes:
            hyps = generate_competing_hypotheses(
                episode=ep,
                dataset=ctx.cleaned_dataset,
                causal_graph=ctx.causal_graph,
                profiles=ctx.quality_report.variable_profiles,
                diagnostics=diagnostics,
                reference_end_idx=ctx.reference_end_idx,
            )
            all_hypotheses.extend(hyps)
        all_hypotheses.sort(key=lambda h: h.posterior_probability, reverse=True)
        ctx.hypotheses = all_hypotheses
        self.event_bus.publish(
            "reasoning",
            "anomaly_and_hypotheses",
            {"n_episodes": len(episodes), "n_hypotheses": len(all_hypotheses)},
        )

    def stage_experiments_and_counterfactuals(
        self,
        ctx: InvestigationContext,
        sandbox_simulator: IndustrialPlantSimulator | None = None,
        execute_top_experiment: bool = False,
        counterfactual_query: CounterfactualQuery | None = None,
    ) -> None:
        assert ctx.cleaned_dataset is not None and ctx.world_model is not None
        actions = rank_experiments(
            dataset=ctx.cleaned_dataset,
            world_model=ctx.world_model,
            hypotheses=ctx.hypotheses,
            profiles=ctx.quality_report.variable_profiles,
            safety=self.config.safety,
        )
        ctx.recommended_experiments = actions

        if execute_top_experiment and actions:
            executor = SandboxExperimentExecutor(
                safety=self.config.safety,
                simulator=sandbox_simulator,
            )
            # Pick top safety-approved action (only sandbox if simulator supplied; otherwise read-only)
            chosen = next(
                (
                    a
                    for a in actions
                    if (
                        a.mode == ExperimentMode.READ_ONLY_OBSERVATION
                        or (sandbox_simulator is not None and a.safety_approved)
                    )
                ),
                None,
            )
            if chosen is not None:
                res = executor.execute(chosen, ctx.cleaned_dataset, ctx.world_model, ctx.hypotheses)
                ctx.experiment_results.append(res)

        # Default counterfactual query on strongest causal link if none provided
        if counterfactual_query is None:
            cols = ctx.world_model.columns
            iv = cols[0]
            tv = cols[-1]
            if ctx.causal_graph.edges:
                top_edge = ctx.causal_graph.edges[0]
                iv, tv = top_edge.source, top_edge.target
            iv_std = float(np.std(ctx.cleaned_dataset.dataframe[iv].to_numpy(dtype=float)))
            counterfactual_query = CounterfactualQuery(
                intervention_var=iv,
                intervention_delta=round(1.5 * max(iv_std, 0.25), 3),
                start_step=max(ctx.world_model.lag_order + 5, ctx.reference_end_idx - 30),
                horizon=self.config.world_model.forecast_horizon,
                target_var=tv,
                monte_carlo_runs=60,
            )

        cf = run_counterfactual_analysis(
            ctx.cleaned_dataset,
            ctx.world_model,
            counterfactual_query,
        )
        ctx.counterfactuals.append(cf)
        self.event_bus.publish(
            "experimentation",
            "active_learning_and_counterfactuals",
            {"n_actions": len(actions), "cf_mean_effect": cf.mean_causal_effect},
        )

    def stage_verify_and_evolve(
        self,
        ctx: InvestigationContext,
        promote_knowledge: bool = True,
    ) -> None:
        assert ctx.cleaned_dataset is not None
        audit = self.verifier.verify_investigation(
            dataset=ctx.cleaned_dataset,
            quality_report=ctx.quality_report,
            world_model=ctx.world_model_summary,
            causal_graph=ctx.causal_graph,
            hypotheses=ctx.hypotheses,
            diagnostics=ctx.diagnostics,
            reference_end_idx=ctx.reference_end_idx,
        )
        drift = detect_distribution_and_model_drift(
            dataset=ctx.cleaned_dataset,
            diagnostics=ctx.diagnostics,
            reference_end_idx=ctx.reference_end_idx,
            config=self.config.knowledge,
        )
        ctx.audit_report = audit
        ctx.drift_report = drift

        if promote_knowledge:
            try:
                kv = self.knowledge_store.promote(
                    system_graph=ctx.system_graph,
                    causal_graph=ctx.causal_graph,
                    world_model=ctx.world_model_summary,
                    audit=audit,
                    summary=f"Investigation {ctx.investigation_id} on {ctx.dataset.dataset_id}",
                )
                ctx.knowledge_version = kv
            except VerificationError:
                self.knowledge_store.save_audit(audit)
        else:
            self.knowledge_store.save_audit(audit)

        self.event_bus.publish(
            "verification",
            "verify_and_evolve",
            {
                "audit_status": audit.status.value,
                "drift_detected": drift.drift_detected,
                "version_id": ctx.knowledge_version.version_id if ctx.knowledge_version else None,
            },
        )

    @staticmethod
    def _compose_executive_summary(ctx: InvestigationContext) -> str:
        wm = ctx.world_model_summary.selected_model_name
        n_edges = len(ctx.causal_graph.edges)
        n_anom = len(ctx.anomalies)
        if ctx.hypotheses:
            top_h = ctx.hypotheses[0]
            diag = (
                f"Detected {n_anom} anomalous episode(s); leading hypothesis is "
                f"'{top_h.title}' ({top_h.category.value}, P={top_h.posterior_probability:.1%})."
            )
        else:
            diag = "No anomalous episodes exceeded calibrated thresholds; plant operating within nominal envelope."
        return (
            f"Discovered {len(ctx.system_graph.entities)} subsystem entities and {n_edges} FDR-verified causal links "
            f"(feedback cycles={len(ctx.causal_graph.feedback_cycles)}). Selected '{wm}' world model. "
            f"{diag} Verification status: {ctx.audit_report.status.value.upper()}."
        )


class LongGraphOrchestratorAdapter:
    """Thin checkpointable graph-node adapter allowing external LongGraph workflows to drive AETHER."""

    def __init__(self, engine: AetherInvestigationEngine | None = None) -> None:
        self.engine = engine or AetherInvestigationEngine()

    def build_node_registry(self) -> dict[str, Any]:
        """Return pure step-callable node bindings compatible with state-graph runners."""
        return {
            "discovery": self.engine.stage_discovery,
            "world_model": self.engine.stage_world_model,
            "causal_discovery": self.engine.stage_causal_discovery,
            "anomaly_and_hypotheses": self.engine.stage_anomaly_and_hypotheses,
            "experiments_and_counterfactuals": self.engine.stage_experiments_and_counterfactuals,
            "verify_and_evolve": self.engine.stage_verify_and_evolve,
        }

    def run_investigation(self, dataset: SignalDataset, **kwargs: Any) -> InvestigationReport:
        return self.engine.run_investigation(dataset, **kwargs)
