"""Comparativa cuantitativa entre detectores.

La idea es ejecutar varios detectores sobre la misma serie y responder tres
preguntas de nivel meta:

    1. ¿Qué puntos detecta cada método? (tabla wide)
    2. ¿En cuánto coinciden? (matriz de Jaccard)
    3. ¿Cuántas anomalías tienen "consenso" de varios métodos? (coverage)

El consenso es la señal más fuerte. Si tres métodos con paradigmas
distintos (MAD estadístico simétrico + STL estadístico con descomposición
+ Isolation Forest ML no paramétrico) coinciden en un punto, esa anomalía
es sólida — es raro que tres modelos con supuestos distintos se equivoquen
en lo mismo.

Diseño:
    - Función pura `compare_detectors(series, detectors)` — no CLI, no IO.
      Se puede usar desde la librería para pipelines propios.
    - `ComparisonResult` guarda los resultados individuales y expone las
      vistas cruzadas como métodos.
"""

from __future__ import annotations
from dataclasses import dataclass

import pandas as pd

from ..detectors.base import Detector
from .result import DetectionResult


@dataclass
class ComparisonResult:
    """Resultado de comparar varios detectores sobre la misma serie."""

    results: dict[str, DetectionResult]  # nombre_método -> DetectionResult

    @property
    def total_points(self) -> int:
        """Total de puntos evaluados (igual para todos los detectores)."""
        if not self.results:
            return 0
        return next(iter(self.results.values())).total_points

    def anomaly_sets(self) -> dict[str, set]:
        """Sets de timestamps detectados por cada método."""
        return {
            name: {a.timestamp for a in r.anomalies}
            for name, r in self.results.items()
        }

    def jaccard(self, method_a: str, method_b: str) -> float:
        """Coeficiente de Jaccard entre dos métodos.

        Formalmente: |A ∩ B| / |A ∪ B|.
            - 1.0 → detectaron exactamente los mismos puntos.
            - 0.0 → no coincidieron en ninguno.

        Interpretación práctica: mide el "acuerdo" bruto entre métodos.
        No dice nada sobre cuál tiene razón — solo cuánto se parecen.
        """
        sets = self.anomaly_sets()
        a, b = sets[method_a], sets[method_b]
        if not a and not b:
            return 1.0  # ambos vacíos = acuerdo total
        union = a | b
        if not union:
            return 1.0
        return len(a & b) / len(union)

    def jaccard_matrix(self) -> pd.DataFrame:
        """Matriz cuadrada de Jaccard entre todos los pares de métodos."""
        names = list(self.results.keys())
        data = [[self.jaccard(a, b) for b in names] for a in names]
        return pd.DataFrame(data, index=names, columns=names)

    def coverage_counts(self) -> pd.Series:
        """Distribución de "cuántos métodos detectan cada punto".

        Devuelve una serie: índice = número de métodos, valor = cuántas
        anomalías fueron detectadas por ese número de métodos.

        Ejemplo con MAD/STL/IForest:
            1    5     # 5 anomalías detectadas por 1 solo método
            2    8     # 8 detectadas por 2 métodos
            3    4     # 4 detectadas por los 3 (consenso total)
        """
        sets = self.anomaly_sets()
        all_ts: set = set()
        for s in sets.values():
            all_ts |= s

        counts: dict[int, int] = {}
        for ts in all_ts:
            n = sum(1 for s in sets.values() if ts in s)
            counts[n] = counts.get(n, 0) + 1

        return pd.Series(counts).sort_index()

    def wide_table(self) -> pd.DataFrame:
        """DataFrame con una fila por anomalía detectada por >=1 método.

        Columnas: timestamp, value, <método>_score (uno por método).
        El score es NaN si ese método no detectó ese punto.
        """
        sets = self.anomaly_sets()
        all_ts: set = set()
        for s in sets.values():
            all_ts |= s

        # Índice invertido: timestamp -> (method_name -> Anomaly)
        by_ts: dict = {}
        first_value: dict = {}
        for name, r in self.results.items():
            for a in r.anomalies:
                by_ts.setdefault(a.timestamp, {})[name] = a
                first_value.setdefault(a.timestamp, a.value)

        rows = []
        for ts in sorted(all_ts):
            row: dict = {"timestamp": ts, "value": first_value.get(ts)}
            for name in self.results:
                anom = by_ts.get(ts, {}).get(name)
                row[f"{name}_score"] = anom.score if anom else float("nan")
                row[f"{name}_detected"] = anom is not None
            rows.append(row)

        return pd.DataFrame(rows)

    def consensus_anomalies(self, min_methods: int | None = None) -> pd.DataFrame:
        """Anomalías detectadas por al menos `min_methods` métodos.

        Si min_methods es None, usa `n_methods` (consenso total).
        """
        n = len(self.results)
        threshold = min_methods if min_methods is not None else n

        wide = self.wide_table()
        detected_cols = [c for c in wide.columns if c.endswith("_detected")]
        wide["n_detected"] = wide[detected_cols].sum(axis=1)
        return wide[wide["n_detected"] >= threshold].drop(columns=detected_cols)


def compare_detectors(
    series: pd.Series,
    detectors: list[Detector],
) -> ComparisonResult:
    """Ejecuta varios detectores sobre la misma serie y devuelve la comparativa.

    Args:
        series: la serie a analizar (ver core/series.py).
        detectors: lista de instancias de Detector ya configuradas.

    Returns:
        ComparisonResult con acceso a las vistas cruzadas.
    """
    results = {det.name: det.detect(series) for det in detectors}
    return ComparisonResult(results=results)
