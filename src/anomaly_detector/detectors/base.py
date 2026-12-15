"""Interfaz común para todos los detectores.

Un detector recibe una serie temporal (formato canónico, ver core/series.py)
y devuelve un `DetectionResult` con las anomalías encontradas.

Diseño: un único método `detect()` sin `fit`/`predict` separados.
    - Para MAD y STL son el mismo paso conceptual: aplicar el método.
    - Para Isolation Forest se puede separar internamente sin exponer la
      complejidad hacia fuera.
    - Si en v2 necesitamos modelos que se reentrenan sobre streaming,
      extendemos la interfaz. Mejor eso que sobrediseñar hoy.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any

import pandas as pd

from ..core.result import DetectionResult
from ..core.series import normalize_series


class Detector(ABC):
    """Interfaz base para todos los detectores."""

    #: Nombre corto usado en el registry y en el DetectionResult.
    name: str

    @abstractmethod
    def detect(self, series: pd.Series) -> DetectionResult:
        """Aplica el detector a la serie y devuelve las anomalías encontradas.

        Las implementaciones DEBEN llamar a `normalize_series(series)` como
        primer paso, o al helper `self._prepare(series)` que ya lo hace.
        """
        ...

    def _prepare(self, series: pd.Series) -> pd.Series:
        """Normaliza la serie antes de aplicar el método. Uso interno."""
        return normalize_series(series)

    def _parameters(self) -> dict[str, Any]:
        """Devuelve los hiperparámetros usados. Sobreescribir en subclases."""
        return {}
