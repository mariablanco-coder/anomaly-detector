"""Interfaz común para fuentes de datos.

Una `DataSource` devuelve una serie temporal en formato canónico
(ver core/series.py). Implementaciones: CSV, SQL, etc.
"""

from __future__ import annotations
from abc import ABC, abstractmethod

import pandas as pd


class DataSource(ABC):
    """Interfaz base para fuentes de datos."""

    @abstractmethod
    def load(self) -> pd.Series:
        """Devuelve una serie temporal normalizada."""
        ...
