"""Read-only industrial data connectors and file ingestion adapters."""

from aether.integrations.csv_parquet import CsvTimeSeriesAdapter
from aether.integrations.industrial_readonly import (
    ReadOnlyOpcUaAdapter,
    ReadOnlyThingsBoardAdapter,
)

__all__ = [
    "CsvTimeSeriesAdapter",
    "ReadOnlyOpcUaAdapter",
    "ReadOnlyThingsBoardAdapter",
]
