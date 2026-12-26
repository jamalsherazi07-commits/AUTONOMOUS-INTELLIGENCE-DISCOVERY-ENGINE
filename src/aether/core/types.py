"""Domain-agnostic data models and contracts for JK AETHER."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field


class VariableType(str, Enum):
    CONTINUOUS = "continuous"
    DISCRETE = "discrete"
    BINARY = "binary"
    COUNTER = "counter"


class VariableRole(str, Enum):
    OBSERVED_STATE = "observed_state"
    CONTROL_ACTUATOR = "control_actuator"
    SETPOINT = "setpoint"
    DISTURBANCE_PROXY = "disturbance_proxy"
    DERIVED_KPI = "derived_kpi"
    UNKNOWN = "unknown"


class VerificationStatus(str, Enum):
    PROPOSED = "proposed"
    VALIDATED = "validated"
    REJECTED = "rejected"
    ROLLED_BACK = "rolled_back"


class HypothesisCategory(str, Enum):
    SENSOR_DRIFT = "sensor_drift"
    EQUIPMENT_DEGRADATION = "equipment_degradation"
    OPERATING_REGIME_SHIFT = "operating_regime_shift"
    STRUCTURAL_COUPLING_CHANGE = "structural_coupling_change"
    UNKNOWN_NOVELTY = "unknown_novelty"


class ExperimentMode(str, Enum):
    READ_ONLY_OBSERVATION = "read_only_observation"
    SANDBOX_PERTURBATION = "sandbox_perturbation"


@dataclass
class SignalDataset:
    """Canonical domain-agnostic multivariate time-series container."""

    dataset_id: str
    dataframe: pd.DataFrame
    timestamp_col: str = "timestamp"
    control_variables: list[str] = field(default_factory=list)
    setpoint_variables: list[str] = field(default_factory=list)
    units: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def signal_columns(self) -> list[str]:
        return [c for c in self.dataframe.columns if c != self.timestamp_col]

    @property
    def n_samples(self) -> int:
        return int(len(self.dataframe))

    def sha256(self) -> str:
        """Deterministic cryptographic hash of dataset contents for audit reproducibility."""
        payload = self.dataframe.to_csv(index=False).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def copy_with_df(self, df: pd.DataFrame, suffix: str = "") -> "SignalDataset":
        return SignalDataset(
            dataset_id=f"{self.dataset_id}{suffix}",
            dataframe=df.copy(),
            timestamp_col=self.timestamp_col,
            control_variables=list(self.control_variables),
            setpoint_variables=list(self.setpoint_variables),
            units=dict(self.units),
            metadata=dict(self.metadata),
        )


class SignalProfile(BaseModel):
    name: str
    variable_type: VariableType
    inferred_role: VariableRole
    unit: str = ""
    n_samples: int
    missing_fraction: float
    flatline_fraction: float
    outlier_count: int
    mean: float
    std: float
    min_val: float
    max_val: float
    median: float
    iqr: float
    is_stationary: bool
    adf_pvalue: float
    quality_score: float = Field(ge=0.0, le=1.0)
    warnings: list[str] = Field(default_factory=list)


class DataQualityReport(BaseModel):
    dataset_id: str
    dataset_sha256: str
    n_samples: int
    n_variables: int
    cadence_seconds: float
    timestamp_regularity: float = Field(ge=0.0, le=1.0)
    total_missing_fraction: float
    overall_quality_score: float = Field(ge=0.0, le=1.0)
    warnings: list[str] = Field(default_factory=list)
    variable_profiles: list[SignalProfile]


class EntityCluster(BaseModel):
    entity_id: str
    name: str
    variables: list[str]
    cohesion_score: float = Field(ge=0.0, le=1.0)
    inferred_subsystem_type: str = "subsystem"


class DependencyEdge(BaseModel):
    source: str
    target: str
    pearson: float
    spearman: float
    mutual_info: float
    best_lag: int
    max_cross_corr: float
    strength: float = Field(ge=0.0, le=1.0)


class SystemGraph(BaseModel):
    variables: list[str]
    entities: list[EntityCluster]
    edges: list[DependencyEdge]


class WorldModelCandidateMetrics(BaseModel):
    model_name: str
    rmse: float
    mae: float
    r2: float
    nll: float
    bic: float
    coverage_90: float
    epistemic_share: float
    composite_score: float
    is_selected: bool = False
    selection_notes: str = ""


class WorldModelSummary(BaseModel):
    selected_model_name: str
    target_variables: list[str]
    exogenous_variables: list[str]
    lag_order: int
    candidates: list[WorldModelCandidateMetrics]
    residual_std_by_var: dict[str, float]
    forecast_horizon: int
    forecast_preview: dict[str, list[float]] = Field(default_factory=dict)
    forecast_lower_90: dict[str, list[float]] = Field(default_factory=dict)
    forecast_upper_90: dict[str, list[float]] = Field(default_factory=dict)


class CausalEdge(BaseModel):
    source: str
    target: str
    lag: int
    partial_corr: float
    p_value: float
    q_value: float
    confidence: float = Field(ge=0.0, le=1.0)
    mechanism_type: str = "lagged_causal"
    is_feedback_cycle: bool = False
    is_control_mediated: bool = False
    notes: str = ""


class CausalGraph(BaseModel):
    nodes: list[str]
    edges: list[CausalEdge]
    feedback_cycles: list[list[str]] = Field(default_factory=list)
    control_loops_detected: list[str] = Field(default_factory=list)
    algorithm_used: str = "PCMCI-Lagged-CI + Contemporaneous-PC + Standardized-NOTEARS"
    assumptions: list[str] = Field(default_factory=list)
    notears_top_edges: list[dict[str, Any]] = Field(default_factory=list)


class AnomalyEpisode(BaseModel):
    episode_id: str
    start_idx: int
    end_idx: int
    start_time: str
    end_time: str
    peak_score: float
    mean_score: float
    severity: str
    affected_variables: list[str]
    residual_contributions: dict[str, float]
    detectors_triggered: list[str]
    summary: str


class EvidenceItem(BaseModel):
    evidence_id: str
    description: str
    metric_name: str
    metric_value: float
    threshold: float
    direction: str  # "SUPPORTS" | "CONTRADICTS" | "NEUTRAL"
    source_reference: str


class Hypothesis(BaseModel):
    hypothesis_id: str
    episode_id: str
    category: HypothesisCategory
    title: str
    mechanism_summary: str
    target_variables: list[str]
    prior_probability: float
    posterior_probability: float
    likelihood_score: float
    supporting_evidence: list[EvidenceItem]
    contradicting_evidence: list[EvidenceItem]
    falsification_test: str
    recommended_verification: str


class ExperimentAction(BaseModel):
    action_id: str
    name: str
    mode: ExperimentMode
    target_variables: list[str]
    description: str
    expected_information_gain: float
    uncertainty_before: float
    expected_uncertainty_after: float
    cost: float = 1.0
    distinguishes_hypotheses: list[str] = Field(default_factory=list)
    safety_approved: bool = True
    perturbation_delta: dict[str, float] = Field(default_factory=dict)


class ExperimentResult(BaseModel):
    action_id: str
    mode: ExperimentMode
    realized_information_gain: float
    uncertainty_before: float
    uncertainty_after: float
    observations_summary: str
    updated_hypothesis_probs: dict[str, float] = Field(default_factory=dict)


class CounterfactualQuery(BaseModel):
    intervention_var: str
    intervention_delta: float
    start_step: int = 0
    horizon: int = 24
    target_var: str
    monte_carlo_runs: int = 100


class CounterfactualResult(BaseModel):
    intervention_var: str
    intervention_delta: float
    target_var: str
    horizon: int
    factual_trajectory: list[float]
    counterfactual_mean: list[float]
    counterfactual_lower_90: list[float]
    counterfactual_upper_90: list[float]
    mean_causal_effect: float
    peak_causal_effect: float
    sensitivity_ranking: dict[str, float]


class VerificationCheck(BaseModel):
    check_name: str
    passed: bool
    score: float
    threshold: str
    details: str


class AuditReport(BaseModel):
    audit_id: str
    status: VerificationStatus
    claim_type: str
    dataset_sha256: str
    model_version: str
    random_seed: int
    checks: list[VerificationCheck]
    assumptions: list[str]
    limitations: list[str]
    timestamp_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class DriftReport(BaseModel):
    drift_detected: bool
    psi_max: float
    psi_by_variable: dict[str, float]
    rmse_ratio: float
    affected_variables: list[str]
    recommendation: str


class KnowledgeVersion(BaseModel):
    version_id: str
    parent_version_id: str | None = None
    created_at_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    status: VerificationStatus
    world_model_name: str
    causal_edge_count: int
    entity_count: int
    validation_score: float
    dataset_sha256: str
    summary: str
    rolled_back_from: str | None = None


class InvestigationReport(BaseModel):
    investigation_id: str
    dataset_id: str
    created_at_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    quality_report: DataQualityReport
    system_graph: SystemGraph
    world_model: WorldModelSummary
    causal_graph: CausalGraph
    anomalies: list[AnomalyEpisode]
    hypotheses: list[Hypothesis]
    recommended_experiments: list[ExperimentAction]
    experiment_results: list[ExperimentResult] = Field(default_factory=list)
    counterfactuals: list[CounterfactualResult] = Field(default_factory=list)
    audit_report: AuditReport
    drift_report: DriftReport | None = None
    knowledge_version: KnowledgeVersion | None = None
    executive_summary: str = ""
