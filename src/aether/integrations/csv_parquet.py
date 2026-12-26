"""CSV and Parquet dataset adapters conforming to EnvironmentAdapter."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from aether.core.exceptions import ReadOnlyViolationError
from aether.core.types import SignalDataset


class CsvTimeSeriesAdapter:
    """Loads multivariate process telemetry from local CSV files in strict read-only mode."""

    def __init__(
        self,
        path: str | Path,
        timestamp_col: str = "timestamp",
        dataset_id: str | None = None,
        control_variables: list[str] | None = None,
        units: dict[str, str] | None = None,
    ) -> None:
        self.path = Path(path)
        self.timestamp_col = timestamp_col
        self.dataset_id = dataset_id or self.path.stem
        self.control_variables = control_variables or []
        self.units = units or {}

    @property
    def is_read_only(self) -> bool:
        return True

    def fetch_observations(self, window_steps: int | None = None) -> SignalDataset:
        df = pd.read_csv(self.path)
        if window_steps is not None and window_steps > 0:
            df = df.tail(window_steps).reset_index(drop=True)
        return SignalDataset(
            dataset_id=self.dataset_id,
            dataframe=df,
            timestamp_col=self.timestamp_col,
            control_variables=list(self.control_variables),
            units=dict(self.units),
            metadata={"source_path": str(self.path), "read_only": True},
        )

    def write_setpoint(self, *_args: object, **_kwargs: object) -> None:
        raise ReadOnlyViolationError(
            "CsvTimeSeriesAdapter is strictly read-only; external actuation is forbidden."
        )
