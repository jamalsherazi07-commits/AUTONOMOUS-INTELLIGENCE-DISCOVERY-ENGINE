"""Engines 03–07: Causal Discovery, Anomaly Detection, Hypotheses, Experiments, Counterfactuals."""

from aether.scientific_engines.active_learning import compute_eig_score, rank_experiments
from aether.scientific_engines.anomaly_detection import detect_anomalies
from aether.scientific_engines.causal_discovery import discover_causal_graph
from aether.scientific_engines.counterfactuals import run_counterfactual_analysis
from aether.scientific_engines.experimentation import SandboxExperimentExecutor
from aether.scientific_engines.hypothesis_generation import generate_competing_hypotheses

__all__ = [
    "SandboxExperimentExecutor",
    "compute_eig_score",
    "detect_anomalies",
    "discover_causal_graph",
    "generate_competing_hypotheses",
    "rank_experiments",
    "run_counterfactual_analysis",
]
