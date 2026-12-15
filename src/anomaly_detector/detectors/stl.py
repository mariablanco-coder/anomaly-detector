"""Detector por STL (Seasonal-Trend decomposition using LOESS).

Descompone la serie en tres componentes aditivos:

    x_t = trend_t + seasonal_t + residual_t

y detecta anomalías puntuando el RESIDUO con MAD. Ésta es la diferencia
esencial con MADDetector:

    - MAD directo asume simetría — falla en series positivas asimétricas
      (ventas, conteos, concentraciones) donde el suelo natural (0) está
      más cerca de la mediana que cualquier umbral razonable en sigmas.
      Resultado: MAD directo es ciego a las caídas.
    - STL descompone primero. El residuo, tras haber sacado tendencia y
      estacionalidad, es aproximadamente simétrico alrededor de cero, así
      que MAD sobre residuo sí cumple sus supuestos. Detecta subidas Y
      bajadas anómalas.

Además, para cada anomalía, clasifica qué componente la explica mejor:

    - "trend"    → salto abrupto de tendencia (drift, cambio de nivel)
    - "seasonal" → ruptura estacional (el domingo se comportó como martes)
    - "residual" → outlier sin explicación estructural (el catch-all)

Prioridad: trend > seasonal > residual. La razón: "cambio de tendencia"
es más informativa para el analista que "punto raro". Solo caemos en
"residual" cuando no hay explicación estructural.

Referencias:
    - Cleveland et al. (1990), "STL: A Seasonal-Trend Decomposition Procedure
      Based on LOESS", Journal of Official Statistics.
    - statsmodels.tsa.seasonal.STL
"""

from __future__ import annotations
from typing import Any

import numpy as np
import pandas as pd

from ..core.result import Anomaly, DetectionResult
from ..core.series import infer_frequency
from .base import Detector


# Factor de consistencia con la distribución normal (Φ⁻¹(0.75)).
# Convierte MAD en algo comparable a la desviación estándar cuando los
# datos son normales: sigma_robusto ≈ MAD / 0.6745.
_MAD_TO_SIGMA = 0.6745


# Periodos por defecto por frecuencia (para el argumento `period` de STL).
# Ejemplo: en serie diaria, period=7 captura estacionalidad semanal.
_DEFAULT_PERIOD_BY_FREQ = {
    "D": 7,     # diario → semanal
    "H": 24,    # horario → diario
    "W": 52,    # semanal → anual
    "M": 12,    # mensual → anual
    "MS": 12,
    "Q": 4,     # trimestral → anual
    "QS": 4,
}


class STLDetector(Detector):
    """Detector por descomposición STL + score robusto sobre el residuo.

    Args:
        period: periodo de la estacionalidad (en número de observaciones).
            Si None, se intenta inferir de la frecuencia de la serie.
        threshold: umbral en sigmas robustos del residuo para marcar
            anomalía. Default 3.5 (Iglewicz & Hoaglin, 1993).
        robust: si True, usa el modo robust de STL (M-estimator de Huber
            durante el ajuste). Recomendado en presencia de outliers.
        max_score_sigma: valor de z-score robusto al que el score se
            satura a 1.0. Sirve para normalizar el score a [0, 1].
    """

    name = "stl"

    def __init__(
        self,
        period: int | None = None,
        threshold: float = 3.5,
        robust: bool = True,
        max_score_sigma: float = 10.0,
    ):
        if period is not None and period < 2:
            raise ValueError(f"period debe ser >= 2, recibido {period}")
        if threshold <= 0:
            raise ValueError(f"threshold debe ser > 0, recibido {threshold}")
        if max_score_sigma <= threshold:
            raise ValueError(
                f"max_score_sigma ({max_score_sigma}) debe ser > threshold ({threshold})"
            )
        self.period = period
        self.threshold = threshold
        self.robust = robust
        self.max_score_sigma = max_score_sigma

    def _parameters(self) -> dict[str, Any]:
        return {
            "period": self.period,
            "threshold": self.threshold,
            "robust": self.robust,
            "max_score_sigma": self.max_score_sigma,
        }

    def _resolve_period(self, series: pd.Series) -> int:
        """Devuelve el periodo a usar en STL, deducido o explícito."""
        if self.period is not None:
            return self.period
        freq = infer_frequency(series)
        if freq is None:
            raise ValueError(
                "No se pudo inferir la frecuencia de la serie. "
                "Especifica `period` explícitamente al crear el STLDetector."
            )
        base = "".join(c for c in freq if c.isalpha())
        if base not in _DEFAULT_PERIOD_BY_FREQ:
            raise ValueError(
                f"Frecuencia '{freq}' no tiene periodo estacional por defecto. "
                "Especifica `period` explícitamente."
            )
        return _DEFAULT_PERIOD_BY_FREQ[base]

    def detect(self, series: pd.Series) -> DetectionResult:
        # Import perezoso — statsmodels es pesado; solo lo cargamos si
        # realmente se usa STL. MAD-only no lo necesita.
        from statsmodels.tsa.seasonal import STL  # noqa: PLC0415

        series = self._prepare(series)
        period = self._resolve_period(series)

        # STL necesita al menos dos periodos completos para estimar
        # separadamente tendencia y estacionalidad. Bajo eso, statsmodels
        # da un error críptico — mejor lanzarlo nosotros con contexto.
        if len(series) < 2 * period:
            raise ValueError(
                f"La serie tiene {len(series)} puntos, insuficientes para STL "
                f"con period={period}. Se necesitan al menos {2 * period} "
                f"(dos ciclos estacionales completos)."
            )

        stl_fit = STL(series, period=period, robust=self.robust).fit()
        trend = stl_fit.trend
        seasonal = stl_fit.seasonal
        residual = stl_fit.resid

        # ── Score MAD sobre el residuo ──────────────────────────────
        # Aquí es donde vive el argumento del proyecto: MAD sobre residuo
        # simétrico funciona; MAD sobre serie asimétrica no.
        r_values = residual.values
        valid_r = r_values[~np.isnan(r_values)]
        if valid_r.size == 0:
            raise ValueError("Todos los residuos son NaN — STL no convergió.")

        median_r = float(np.median(valid_r))
        mad_r = float(np.median(np.abs(valid_r - median_r)))

        if mad_r == 0.0:
            # Residuo constante — la serie es perfectamente predecible por
            # trend + seasonal. Nada anómalo.
            return DetectionResult(
                detector_name=self.name,
                series_name=str(series.name or "value"),
                anomalies=[],
                total_points=len(series),
                parameters={
                    **self._parameters(),
                    "resolved_period": period,
                    "residual_median": median_r,
                    "residual_mad": 0.0,
                },
            )

        z_scores = _MAD_TO_SIGMA * np.abs(r_values - median_r) / mad_r
        is_anomaly = z_scores > self.threshold
        normalized = np.clip(
            (z_scores - self.threshold) / (self.max_score_sigma - self.threshold),
            0.0, 1.0,
        )

        # ── Estadísticas auxiliares para clasificar componente ──────
        # Distribución de saltos de tendencia — para decidir si un punto
        # anómalo corresponde a un cambio de nivel de la serie.
        trend_deltas = np.diff(trend.values)
        valid_td = trend_deltas[~np.isnan(trend_deltas)]
        if valid_td.size >= 5:
            median_td = float(np.median(valid_td))
            mad_td = float(np.median(np.abs(valid_td - median_td)))
        else:
            median_td, mad_td = 0.0, 0.0

        # ── Construcción de las anomalías ───────────────────────────
        anomalies: list[Anomaly] = []
        for i, (ts, val, z, score, flag) in enumerate(zip(
            series.index, series.values, z_scores, normalized, is_anomaly,
            strict=True,
        )):
            if not flag or np.isnan(val):
                continue

            expected_val = trend.iloc[i] + seasonal.iloc[i]
            expected = None if np.isnan(expected_val) else float(expected_val)

            component, explanation = self._classify_component(
                idx=i,
                trend=trend,
                seasonal=seasonal,
                residual=residual,
                period=period,
                z_residual=z,
                median_r=median_r,
                mad_r=mad_r,
                median_td=median_td,
                mad_td=mad_td,
            )

            anomalies.append(
                Anomaly(
                    timestamp=ts,
                    value=float(val),
                    expected=expected,
                    score=float(score),
                    component=component,
                    explanation=explanation,
                )
            )

        return DetectionResult(
            detector_name=self.name,
            series_name=str(series.name or "value"),
            anomalies=anomalies,
            total_points=len(series),
            parameters={
                **self._parameters(),
                "resolved_period": period,
                "residual_median": median_r,
                "residual_mad": mad_r,
            },
        )

    def _classify_component(
        self,
        idx: int,
        trend: pd.Series,
        seasonal: pd.Series,
        residual: pd.Series,
        period: int,
        z_residual: float,
        median_r: float,
        mad_r: float,
        median_td: float,
        mad_td: float,
    ) -> tuple[str, str]:
        """Decide qué componente explica mejor la anomalía y produce texto.

        Prioridad: trend > seasonal > residual. "trend" y "seasonal" son
        explicaciones más informativas que "residuo raro sin más".
        """
        # ── 1. ¿Salto de tendencia? ─────────────────────────────────
        # Comparamos el delta de tendencia en este punto con la
        # distribución de deltas típicos. Un delta anormalmente grande
        # indica cambio de nivel de la serie.
        if mad_td > 0.0 and idx >= 1:
            delta = trend.iloc[idx] - trend.iloc[idx - 1]
            if not np.isnan(delta):
                z_delta = _MAD_TO_SIGMA * abs(delta - median_td) / mad_td
                if z_delta > self.threshold:
                    direction = "sube" if delta > 0 else "baja"
                    return "trend", (
                        f"Salto de tendencia: la tendencia {direction} "
                        f"{abs(delta):.2f} respecto al punto anterior "
                        f"({z_delta:.1f} sigmas del cambio típico)."
                    )

        # ── 2. ¿Ruptura estacional? ─────────────────────────────────
        # Comparamos seasonal_t con la mediana histórica de seasonal
        # para esta misma posición del ciclo (mismo slot).
        slot = idx % period
        slot_values = seasonal.values[slot::period]
        valid_slot = slot_values[~np.isnan(slot_values)]
        if valid_slot.size >= 3:
            median_slot = float(np.median(valid_slot))
            mad_slot = float(np.median(np.abs(valid_slot - median_slot)))
            if mad_slot > 0.0:
                s_i = seasonal.iloc[idx]
                if not np.isnan(s_i):
                    z_slot = _MAD_TO_SIGMA * abs(s_i - median_slot) / mad_slot
                    if z_slot > self.threshold:
                        return "seasonal", (
                            f"Ruptura estacional: el componente estacional "
                            f"para esta posición del ciclo es {s_i:.2f}, "
                            f"típicamente {median_slot:.2f} "
                            f"({z_slot:.1f} sigmas)."
                        )

        # ── 3. Default: outlier de residuo puro ─────────────────────
        r_i = residual.iloc[idx]
        return "residual", (
            f"Residuo {r_i:+.2f} — se aleja {z_residual:.1f} sigmas robustos "
            f"del residuo típico (mediana {median_r:.2f}, MAD {mad_r:.2f})."
        )
