"""Clean port protocols decoupling AETHER scientific core from infrastructure and domains."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from aether.core.types import (
    AuditReport,
    CausalGraph,
    ExperimentAction,
    ExperimentResult,
    InvestigationReport,
    KnowledgeVersion,
    SignalDataset,
    SystemGraph,
)


@runtime_checkable
class TimeSeriesStore(Protocol):
    def save_dataset(self, dataset: SignalDataset) -> str: ...
    def load_dataset(self, dataset_id: str) -> SignalDataset: ...


@runtime_checkable
class GraphStore(Protocol):
    def save_graphs(
        self,
        version_id: str,
        system_graph: SystemGraph,
        causal_graph: CausalGraph,
    ) -> None: ...
    def load_graphs(self, version_id: str) -> tuple[SystemGraph, CausalGraph]: ...


@runtime_checkable
class EvidenceStore(Protocol):
    def save_audit(self, audit: AuditReport) -> None: ...
    def list_audits(self) -> list[AuditReport]: ...


@runtime_checkable
class ModelRegistry(Protocol):
    def register_version(self, version: KnowledgeVersion, artifact: dict[str, Any]) -> None: ...
    def get_latest_validated(self) -> KnowledgeVersion | None: ...
    def list_versions(self) -> list[KnowledgeVersion]: ...
    def rollback(self, target_version_id: str, reason: str) -> KnowledgeVersion: ...


@runtime_checkable
class EnvironmentAdapter(Protocol):
    """Read-only or sandboxed data source connector."""

    @property
    def is_read_only(self) -> bool: ...
    def fetch_observations(self, window_steps: int | None = None) -> SignalDataset: ...


@runtime_checkable
class ExperimentExecutor(Protocol):
    def execute(self, action: ExperimentAction) -> ExperimentResult: ...


@runtime_checkable
class Orchestrator(Protocol):
    """Execution coordinator (standalone runner or external LongGraph adapter)."""

    def run_investigation(self, dataset: SignalDataset, **kwargs: Any) -> InvestigationReport: ...
