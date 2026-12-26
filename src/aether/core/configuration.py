"""Configuration models and safety boundary definitions for JK AETHER."""

from __future__ import annotations

from pathlib import Path
from pydantic import BaseModel, Field


class SafetyBoundaryConfig(BaseModel):
    """Enforces read-only operational boundaries on external systems."""

    read_only_external: bool = Field(
        default=True,
        description="Must remain True for industrial read-only deployments; forbids PLC/SCADA writes.",
    )
    allow_sandbox_perturbations: bool = Field(
        default=True,
        description="Allows active perturbations ONLY when connected to an isolated simulator.",
    )
    require_human_approval_for_major_update: bool = Field(
        default=False,
        description="When True, knowledge promotions flag pending human review.",
    )


class DiscoveryConfig(BaseModel):
    min_correlation_threshold: float = 0.20
    min_mutual_info_threshold: float = 0.08
    max_lag_search: int = 6
    entity_distance_threshold: float = 0.65


class WorldModelConfig(BaseModel):
    lag_order: int = 3
    train_fraction: float = 0.60
    val_fraction: float = 0.25
    ridge_alpha: float = 1.0
    forecast_horizon: int = 12
    monte_carlo_samples: int = 200


class CausalDiscoveryConfig(BaseModel):
    max_lag: int = 4
    significance_alpha: float = 0.05
    fdr_correction: bool = True
    min_partial_corr: float = 0.12
    max_conditioning_set: int = 3
    include_contemporaneous_pc: bool = True


class AnomalyConfig(BaseModel):
    residual_z_threshold: float = 3.2
    cusum_k: float = 0.75
    cusum_h: float = 9.0
    isolation_contamination: float = 0.04
    min_episode_length: int = 4
    merge_gap_steps: int = 3


class VerificationConfig(BaseModel):
    min_r2_over_persistence: float = 0.0
    min_coverage_90: float = 0.72
    max_coverage_90: float = 0.995
    max_residual_autocorr: float = 0.55
    min_causal_sample_ratio: float = 5.0


class KnowledgeConfig(BaseModel):
    store_dir: Path = Path(".aether_store")
    psi_drift_threshold: float = 0.25
    rmse_degradation_ratio: float = 1.35


class AetherConfig(BaseModel):
    """Master configuration for a JK AETHER investigation."""

    random_seed: int = 42
    safety: SafetyBoundaryConfig = Field(default_factory=SafetyBoundaryConfig)
    discovery: DiscoveryConfig = Field(default_factory=DiscoveryConfig)
    world_model: WorldModelConfig = Field(default_factory=WorldModelConfig)
    causal: CausalDiscoveryConfig = Field(default_factory=CausalDiscoveryConfig)
    anomaly: AnomalyConfig = Field(default_factory=AnomalyConfig)
    verification: VerificationConfig = Field(default_factory=VerificationConfig)
    knowledge: KnowledgeConfig = Field(default_factory=KnowledgeConfig)
