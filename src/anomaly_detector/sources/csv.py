"""Fuente CSV."""

from __future__ import annotations
from pathlib import Path

import pandas as pd

from ..core.series import load_series_from_csv
from .base import DataSource


class CSVSource(DataSource):
    """Lee una serie temporal desde un fichero CSV.

    Args:
        path: ruta al CSV.
        timestamp_column: nombre de la columna con la fecha/hora.
        value_column: nombre de la columna con el valor numérico.
        date_format: formato de fecha explícito (opcional).
    """

    def __init__(
        self,
        path: str | Path,
        timestamp_column: str,
        value_column: str,
        date_format: str | None = None,
    ):
        self.path = Path(path)
        self.timestamp_column = timestamp_column
        self.value_column = value_column
        self.date_format = date_format

    def load(self) -> pd.Series:
        return load_series_from_csv(
            self.path,
            timestamp_column=self.timestamp_column,
            value_column=self.value_column,
            date_format=self.date_format,
        )
