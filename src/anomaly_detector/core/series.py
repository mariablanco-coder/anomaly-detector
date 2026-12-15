"""Normalización de series temporales al formato canónico.

Formato canónico interno:
    pandas.Series con índice DatetimeIndex, ordenado, sin duplicados,
    tipo numérico (float64).

Por qué pandas.Series y no un wrapper propio:
    Es lo que el ecosistema estadístico (statsmodels, sklearn, prophet)
    espera nativamente. Un wrapper propio metería fricción sin aportar.

Todo lo que entra a un Detector debe pasar por `normalize_series` primero.
Es una convención pero se respeta — el ABC del detector la valida.
"""

from __future__ import annotations
from pathlib import Path

import pandas as pd


class SeriesValidationError(ValueError):
    """La serie no cumple los invariantes que asumen los detectores."""


def normalize_series(
    series: pd.Series,
    freq: str | None = None,
    fill_method: str | None = None,
) -> pd.Series:
    """Devuelve la serie con los invariantes garantizados.

    Args:
        series: serie de entrada.
        freq: frecuencia esperada ("D", "H", "W", "M"). Si None, se infiere.
        fill_method: cómo rellenar huecos si al reindexar aparecen NaN.
            None = dejar los NaN. "ffill" = forward-fill. "interpolate" =
            interpolación lineal.

    Raises:
        SeriesValidationError: si la serie está vacía, no es numérica, o
            no tiene índice temporal.
    """
    if series.empty:
        raise SeriesValidationError("La serie está vacía.")

    if not pd.api.types.is_numeric_dtype(series):
        raise SeriesValidationError(
            f"La serie debe ser numérica; recibido dtype={series.dtype}."
        )

    if not isinstance(series.index, pd.DatetimeIndex):
        # Intento de conversión: a veces viene como columna string
        try:
            series = series.copy()
            series.index = pd.to_datetime(series.index)
        except (ValueError, TypeError) as e:
            raise SeriesValidationError(
                f"El índice no es temporal y no se puede convertir: {e}"
            ) from e

    # Ordenar por timestamp y quitar duplicados (nos quedamos con el último)
    series = series.sort_index()
    if series.index.has_duplicates:
        series = series[~series.index.duplicated(keep="last")]

    # Reindexar a frecuencia regular si se especifica
    if freq is not None:
        full_index = pd.date_range(series.index.min(), series.index.max(), freq=freq)
        series = series.reindex(full_index)
        if fill_method == "ffill":
            series = series.ffill()
        elif fill_method == "interpolate":
            series = series.interpolate(method="linear")
        elif fill_method is not None:
            raise ValueError(f"fill_method desconocido: {fill_method}")

    return series.astype("float64")


def infer_frequency(series: pd.Series) -> str | None:
    """Intenta inferir la frecuencia de la serie ("D", "H", "W", ...).

    Devuelve None si no se puede inferir (huecos, frecuencia irregular).
    Útil como default para detectores que necesitan un `period` estacional.
    """
    if not isinstance(series.index, pd.DatetimeIndex):
        return None
    return pd.infer_freq(series.index)


def load_series_from_csv(
    path: str | Path,
    timestamp_column: str,
    value_column: str,
    date_format: str | None = None,
) -> pd.Series:
    """Lee un CSV y devuelve una serie canónica.

    Args:
        path: ruta al CSV.
        timestamp_column: nombre de la columna con la fecha/hora.
        value_column: nombre de la columna con el valor numérico.
        date_format: formato explícito para el parseo (opcional; si None,
            pandas lo intenta inferir).

    Returns:
        pd.Series con nombre = value_column e índice DatetimeIndex.
    """
    df = pd.read_csv(path)

    if timestamp_column not in df.columns:
        raise SeriesValidationError(
            f"Columna '{timestamp_column}' no está en el CSV. "
            f"Columnas disponibles: {list(df.columns)}"
        )
    if value_column not in df.columns:
        raise SeriesValidationError(
            f"Columna '{value_column}' no está en el CSV. "
            f"Columnas disponibles: {list(df.columns)}"
        )

    timestamps = pd.to_datetime(df[timestamp_column], format=date_format)
    series = pd.Series(df[value_column].values, index=timestamps, name=value_column)
    return normalize_series(series)
