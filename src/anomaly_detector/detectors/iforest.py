"""Detector por Isolation Forest (Liu, Ting & Zhou, 2008).

Enfoque completamente distinto a MAD y STL — no es estadístico paramétrico.
Es un método de ML basado en árboles: construye N árboles aleatorios que
particionan el espacio, y mide cuántas particiones hacen falta para aislar
cada punto. Un punto anómalo se aísla con pocas particiones (queda en zonas
"vacías" del espacio); un punto normal necesita muchas.

El score por punto es la profundidad promedio de aislamiento en todos los
árboles. Se normaliza contra la profundidad teórica esperada para un
árbol binario aleatorio, dando un `anomaly_score ∈ [0, 1]` en la
formulación original.

Por qué está en este proyecto:
    Complementa a MAD y STL con un paradigma completamente distinto:
        - MAD: estadística robusta clásica (mediana, MAD, supuesto de
          simetría en distribución).
        - STL: descomposición estadística (tendencia + estacionalidad +
          residuo, MAD sobre residuo).
        - Isolation Forest: ML no paramétrico, sin supuestos de
          distribución, extensible naturalmente a datos multivariantes.

    Un método puede detectar lo que otros no ven, y la coincidencia
    entre métodos es señal fuerte de anomalía real. Esa es la lógica
    del comando `compare`.

Limitaciones:
    - No determinista por defecto (usa aleatoriedad). Pasamos random_state
      para reproducibilidad.
    - Requiere fijar la fracción esperada de outliers (contamination).
      No hay forma bayesiana de descubrirla — es un hiperparámetro real.
    - No aporta `expected` (el modelo no estima valor esperado), solo score.
    - No descompone la serie, así que `component` es siempre None.

Referencias:
    Liu, F. T., Ting, K. M., & Zhou, Z. H. (2008). "Isolation Forest".
    Eighth IEEE International Conference on Data Mining.
"""

from __future__ import annotations
from typing import Any

import numpy as np
import pandas as pd

from ..core.result import Anomaly, DetectionResult
from .base import Detector


class IForestDetector(Detector):
    """Detector por Isolation Forest sobre la serie univariante.

    Args:
        contamination: fracción esperada de anomalías en la serie. Es un
            hiperparámetro obligado por el método — sin él no hay umbral.
            0.05 (5%) es el default recomendado; súbelo si esperas más
            anomalías, bájalo si esperas menos.
        n_estimators: número de árboles en el bosque. Más árboles = score
            más estable pero más lento. 100 es el default estándar.
        random_state: semilla para reproducibilidad. None para no fijarla.
    """

    name = "iforest"

    def __init__(
        self,
        contamination: float = 0.05,
        n_estimators: int = 100,
        random_state: int | None = 42,
    ):
        if not (0.0 < contamination < 0.5):
            raise ValueError(
                f"contamination debe estar en (0, 0.5), recibido {contamination}"
            )
        if n_estimators < 10:
            raise ValueError(f"n_estimators debe ser >= 10, recibido {n_estimators}")
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.random_state = random_state

    def _parameters(self) -> dict[str, Any]:
        return {
            "contamination": self.contamination,
            "n_estimators": self.n_estimators,
            "random_state": self.random_state,
        }

    def detect(self, series: pd.Series) -> DetectionResult:
        # Import perezoso — sklearn es pesado, solo lo cargamos si se usa.
        try:
            from sklearn.ensemble import IsolationForest  # noqa: PLC0415
        except ImportError as e:
            raise ImportError(
                "El extra [iforest] no está instalado. "
                "Instala con: pip install 'anomaly-detector[iforest]'"
            ) from e

        series = self._prepare(series)
        values = series.to_numpy()

        # sklearn.IsolationForest espera shape (n_samples, n_features).
        # Univariante = una feature = reshape a (-1, 1).
        # Filtramos NaN antes de entrenar — IForest no los soporta.
        valid_mask = ~np.isnan(values)
        if valid_mask.sum() < 20:
            raise ValueError(
                f"Serie muy corta ({valid_mask.sum()} puntos válidos). "
                "Isolation Forest necesita al menos 20 puntos para dar "
                "resultados estables."
            )

        X = values[valid_mask].reshape(-1, 1)

        model = IsolationForest(
            contamination=self.contamination,
            n_estimators=self.n_estimators,
            random_state=self.random_state,
        )
        model.fit(X)

        # decision_function: mayor es más "normal", menor es más "anómalo".
        # Puede ser negativo. Los outliers detectados tienen valores más bajos.
        raw_scores = model.decision_function(X)
        # predict: -1 = anomalía, +1 = normal
        predictions = model.predict(X)

        # ── Normalización a [0, 1] ─────────────────────────────
        # Estrategia: el score se satura en el punto más anómalo (score = 1)
        # y vale 0 justo en el umbral que IForest usa internamente. Los
        # outliers detectados están todos por debajo de ese umbral en
        # decision_function.
        # sklearn expone el umbral como model.offset_ (para contamination
        # dado). Los outliers tienen decision_function - offset_ < 0.
        offset = float(model.offset_)
        min_score_raw = float(raw_scores.min())
        # Rango del outlier "más extremo" respecto al umbral
        range_out = max(offset - min_score_raw, 1e-9)

        # ── Reconstruir arrays con NaN en las posiciones no válidas ─
        # Para poder alinear con la serie original completa
        full_raw = np.full(len(series), np.nan)
        full_pred = np.zeros(len(series), dtype=int)
        full_raw[valid_mask] = raw_scores
        full_pred[valid_mask] = predictions

        anomalies: list[Anomaly] = []
        for ts, val, s, pred in zip(
            series.index, values, full_raw, full_pred, strict=True
        ):
            if pred != -1 or np.isnan(val) or np.isnan(s):
                continue

            # Normalización: qué tan lejos está del umbral, respecto al máximo
            distance_below_threshold = max(offset - s, 0.0)
            normalized = min(1.0, distance_below_threshold / range_out)

            anomalies.append(
                Anomaly(
                    timestamp=ts,
                    value=float(val),
                    expected=None,   # IForest no estima valor esperado
                    score=float(normalized),
                    component=None,  # IForest no descompone
                    explanation=(
                        f"Punto aislado por Isolation Forest: "
                        f"decision_function={s:+.3f} (umbral={offset:+.3f}). "
                        f"Contamination esperada {self.contamination:.0%}."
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
                "decision_threshold": offset,
                "min_decision_score": min_score_raw,
            },
        )
