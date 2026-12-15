"""Detector por Median Absolute Deviation (MAD).

MAD es una medida robusta de dispersión, resistente a outliers (a diferencia
de la desviación estándar, que se ve arrastrada por los propios outliers
que intenta detectar).

Fórmula:
    MAD = median(|x_i - median(x)|)

Score de anomalía (z-score robusto, equivalente Gaussiano):
    z_i = 0.6745 * |x_i - median(x)| / MAD

El factor 0.6745 hace que MAD sea comparable a la desviación estándar cuando
los datos son normales (aprox. sigma = MAD / 0.6745). Un umbral típico es
z > 3.5 (equivale a ~3.5 sigmas), Iglewicz & Hoaglin (1993).

Por qué MAD y no z-score clásico:
    Si tienes 5 outliers en 100 puntos, el z-score los "esconde" porque la
    media y la sd están contaminadas. MAD no sufre eso. Es la baseline honesta
    para detección de anomalías univariante.

Limitaciones:
    - Asume la serie estacionaria (sin tendencia ni estacionalidad). Si hay
      tendencia o patrón semanal claro, los picos legítimos salen como
      anomalías. Para esos casos: STL.
"""

from __future__ import annotations
from typing import Any

import numpy as np
import pandas as pd

from ..core.result import Anomaly, DetectionResult
from .base import Detector


# Factor de consistencia para distribución normal (0.6745 = Φ⁻¹(0.75))
_MAD_TO_SIGMA = 0.6745


class MADDetector(Detector):
    """Detector por Median Absolute Deviation.

    Args:
        threshold: umbral en unidades de "sigma robusto". Puntos con
            z-score robusto por encima de este valor se marcan como anomalías.
            3.5 es el default recomendado en la literatura (Iglewicz & Hoaglin).
        max_score_sigma: score se satura a 1.0 cuando el z-score supera este
            valor. Sirve para normalizar a [0, 1]. Default 10.0.
    """

    name = "mad"

    def __init__(self, threshold: float = 3.5, max_score_sigma: float = 10.0):
        if threshold <= 0:
            raise ValueError(f"threshold debe ser > 0, recibido {threshold}")
        if max_score_sigma <= threshold:
            raise ValueError(
                f"max_score_sigma ({max_score_sigma}) debe ser > threshold ({threshold})"
            )
        self.threshold = threshold
        self.max_score_sigma = max_score_sigma

    def _parameters(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold,
            "max_score_sigma": self.max_score_sigma,
        }

    def detect(self, series: pd.Series) -> DetectionResult:
        series = self._prepare(series)
        values = series.to_numpy()

        # Median y MAD sobre los valores no-NaN
        valid = ~np.isnan(values)
        if valid.sum() == 0:
            raise ValueError("La serie no contiene valores válidos.")

        median = float(np.median(values[valid]))
        mad = float(np.median(np.abs(values[valid] - median)))

        if mad == 0.0:
            # Serie constante o casi constante: no hay dispersión que medir.
            # Devolvemos resultado vacío en vez de errorear.
            return DetectionResult(
                detector_name=self.name,
                series_name=str(series.name or "value"),
                anomalies=[],
                total_points=len(series),
                parameters={**self._parameters(), "median": median, "mad": mad},
            )

        # Z-score robusto para cada punto
        z_scores = _MAD_TO_SIGMA * np.abs(values - median) / mad

        # Máscara de anomalías
        is_anomaly = z_scores > self.threshold

        # Score normalizado a [0, 1] con saturación en max_score_sigma
        # Interpolación lineal entre threshold y max_score_sigma
        normalized = np.clip(
            (z_scores - self.threshold) / (self.max_score_sigma - self.threshold),
            0.0,
            1.0,
        )

        anomalies: list[Anomaly] = []
        for ts, value, z, score, flag in zip(
            series.index, values, z_scores, normalized, is_anomaly, strict=True
        ):
            if not flag or np.isnan(value):
                continue
            anomalies.append(
                Anomaly(
                    timestamp=ts,
                    value=float(value),
                    expected=median,
                    score=float(score),
                    component=None,  # MAD no descompone la serie
                    explanation=(
                        f"Se aleja {z:.1f} sigmas robustos de la mediana "
                        f"({median:.2f}). Umbral: {self.threshold}."
                    ),
                )
            )

        return DetectionResult(
            detector_name=self.name,
            series_name=str(series.name or "value"),
            anomalies=anomalies,
            total_points=len(series),
            parameters={
                **self._parameters(),
                "median": median,
                "mad": mad,
            },
        )
