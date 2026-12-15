"""Resultado normalizado de una detección de anomalías.

Cualquier detector — MAD, STL, Isolation Forest — devuelve el mismo tipo:
un `DetectionResult` con una lista de `Anomaly`, sus parámetros de ejecución
y helpers de serialización.

Diseño:
    - dataclasses en vez de Pydantic aquí, porque el resultado es puramente
      interno (no lo recibimos de fuera) y no necesitamos validación. Menos
      dependencias y menos overhead.
    - `score` normalizado a [0, 1] en TODOS los detectores. Cada método
      tiene su escala natural (z-score, decision_function, residuo/σ) —
      normalizamos por dentro para que el usuario pueda comparar métodos
      sin pensar en la escala.
    - `component` es opcional porque solo STL descompone la serie. Para MAD
      es siempre None. Ese es exactamente el punto: la forma del resultado
      cuenta ya la historia de qué información tienes por detector.
"""

from __future__ import annotations
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Literal

import pandas as pd


Component = Literal["trend", "seasonal", "residual"]


@dataclass(frozen=True, slots=True)
class Anomaly:
    """Una anomalía detectada.

    Attributes:
        timestamp: momento de la observación.
        value: valor observado.
        expected: valor que el modelo esperaba (None si el detector no lo estima).
        score: severidad normalizada a [0, 1]. 1 = extremadamente anómalo.
        component: qué parte de la serie es responsable (solo STL). None en el resto.
        explanation: texto legible en español para incluir en informes.
    """

    timestamp: pd.Timestamp
    value: float
    score: float
    expected: float | None = None
    component: Component | None = None
    explanation: str = ""

    def __post_init__(self) -> None:
        if not (0.0 <= self.score <= 1.0):
            raise ValueError(f"score debe estar en [0, 1], recibido {self.score}")


@dataclass
class DetectionResult:
    """Resultado completo de aplicar un detector a una serie.

    Attributes:
        detector_name: nombre del detector ("mad", "stl", ...).
        series_name: nombre de la serie (típicamente el nombre de la columna).
        anomalies: lista de anomalías detectadas, ordenadas por timestamp.
        total_points: número total de puntos evaluados (incluye no anómalos).
        parameters: hiperparámetros usados por el detector (para reproducibilidad).
        generated_at: cuándo se ejecutó la detección.
    """

    detector_name: str
    series_name: str
    anomalies: list[Anomaly]
    total_points: int
    parameters: dict[str, Any] = field(default_factory=dict)
    generated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def anomaly_rate(self) -> float:
        """Fracción de puntos marcados como anómalos, en [0, 1]."""
        if self.total_points == 0:
            return 0.0
        return len(self.anomalies) / self.total_points

    def to_dataframe(self) -> pd.DataFrame:
        """DataFrame con una fila por anomalía. Útil para vis / export."""
        if not self.anomalies:
            return pd.DataFrame(
                columns=["timestamp", "value", "expected", "score", "component", "explanation"]
            )
        return pd.DataFrame([asdict(a) for a in self.anomalies])

    def summary(self) -> str:
        """Resumen de una línea, legible en CLI."""
        return (
            f"{self.detector_name}: {len(self.anomalies)} anomalías "
            f"de {self.total_points} puntos "
            f"({self.anomaly_rate:.2%})"
        )
