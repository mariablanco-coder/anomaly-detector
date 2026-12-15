"""Escritura de `DetectionResult` a CSV y Markdown."""

from __future__ import annotations
from pathlib import Path

from ..core.result import DetectionResult


def write_csv(result: DetectionResult, path: str | Path) -> None:
    """Escribe las anomalías a un CSV con una fila por anomalía.

    Columnas: timestamp, value, expected, score, component, explanation.
    """
    df = result.to_dataframe()
    df.to_csv(path, index=False)


def write_markdown(result: DetectionResult, path: str | Path) -> None:
    """Escribe un informe Markdown con resumen + tabla de anomalías.

    TODO — Fase 1 (después de STL):
        - Cabecera con detector, serie, fecha de ejecución, hiperparámetros.
        - Resumen: nº anomalías, tasa, top-5 por score.
        - Tabla completa con las anomalías.
        - Cuando STL esté implementado: sección "por componente" agrupando
          anomalías según sean de residuo / tendencia / estacionalidad.
    """
    raise NotImplementedError(
        "write_markdown pendiente — se implementa junto con STL el sábado."
    )
