"""Engine 02 — World Model Engine & Adaptive Model Selection."""

from aether.world_model.base import BaseWorldModel, PredictionOutput, build_lag_matrix
from aether.world_model.bayesian_models import BayesianStateSpaceModel
from aether.world_model.graph_engine import DynamicGraphEngine
from aether.world_model.model_selection import select_world_model
from aether.world_model.state_space import (
    LinearVARXModel,
    NonlinearNARXModel,
    PersistenceBaselineModel,
)

__all__ = [
    "BaseWorldModel",
    "BayesianStateSpaceModel",
    "DynamicGraphEngine",
    "LinearVARXModel",
    "NonlinearNARXModel",
    "PersistenceBaselineModel",
    "PredictionOutput",
    "build_lag_matrix",
    "select_world_model",
]
