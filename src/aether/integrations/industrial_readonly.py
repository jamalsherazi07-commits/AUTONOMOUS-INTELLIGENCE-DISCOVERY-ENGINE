"""Strictly read-only industrial protocol adapters (OPC-UA & ThingsBoard).

Enforces the JK AETHER Industrial Safety Boundary: v1 connectors are strictly
read-only and raise ReadOnlyViolationError on any actuation/write attempt.
"""

from __future__ import annotations

from typing import Any

from aether.core.exceptions import ReadOnlyViolationError
from aether.core.types import SignalDataset


class _BaseReadOnlyConnector:
    """Enforces read-only guardrails across industrial connectors."""

    def __init__(self, endpoint: str, read_only: bool = True) -> None:
        if not read_only:
            raise ReadOnlyViolationError(
                "Industrial connectors cannot be initialized with write privileges in JK AETHER v1."
            )
        self.endpoint = endpoint
        self._read_only = True

    @property
    def is_read_only(self) -> bool:
        return self._read_only

    def write_tag(self, tag: str, value: Any) -> None:
        raise ReadOnlyViolationError(
            f"Blocked attempt to write tag '{tag}'={value!r} on read-only endpoint '{self.endpoint}'."
        )

    def set_setpoint(self, tag: str, value: float) -> None:
        raise ReadOnlyViolationError(
            f"Blocked PLC/SCADA setpoint modification on '{tag}'={value} (read-only boundary)."
        )


class ReadOnlyOpcUaAdapter(_BaseReadOnlyConnector):
    """Read-only OPC-UA subscription & historical read adapter."""

    def __init__(self, endpoint: str, node_ids: list[str] | None = None) -> None:
        super().__init__(endpoint=endpoint, read_only=True)
        self.node_ids = node_ids or []
        self._snapshot_dataset: SignalDataset | None = None

    def bind_snapshot(self, dataset: SignalDataset) -> None:
        """Bind an offline/replayed OPC-UA telemetry capture for deterministic analysis."""
        self._snapshot_dataset = dataset

    def fetch_observations(self, window_steps: int | None = None) -> SignalDataset:
        if self._snapshot_dataset is None:
            raise RuntimeError(
                f"ReadOnlyOpcUaAdapter({self.endpoint}) requires an active OPC-UA client or bound telemetry snapshot."
            )
        df = self._snapshot_dataset.dataframe
        if window_steps is not None:
            df = df.tail(window_steps).reset_index(drop=True)
        return self._snapshot_dataset.copy_with_df(df)


class ReadOnlyThingsBoardAdapter(_BaseReadOnlyConnector):
    """Read-only ThingsBoard REST telemetry reader."""

    def __init__(
        self,
        base_url: str,
        device_id: str,
        telemetry_keys: list[str] | None = None,
    ) -> None:
        super().__init__(endpoint=base_url, read_only=True)
        self.device_id = device_id
        self.telemetry_keys = telemetry_keys or []
        self._snapshot_dataset: SignalDataset | None = None

    def bind_snapshot(self, dataset: SignalDataset) -> None:
        self._snapshot_dataset = dataset

    def fetch_observations(self, window_steps: int | None = None) -> SignalDataset:
        if self._snapshot_dataset is None:
            raise RuntimeError(
                f"ReadOnlyThingsBoardAdapter({self.endpoint}, device={self.device_id}) has no bound capture."
            )
        df = self._snapshot_dataset.dataframe
        if window_steps is not None:
            df = df.tail(window_steps).reset_index(drop=True)
        return self._snapshot_dataset.copy_with_df(df)
