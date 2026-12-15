"""Fixtures compartidas — series sintéticas con anomalías inyectadas.

Estas fixtures se usan en todos los tests. La idea: series con anomalías
CONOCIDAS (índices concretos) para poder afirmar cosas como "el detector
debe encontrar la anomalía en el índice 42".
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def clean_daily_series() -> pd.Series:
    """Serie diaria de 180 días, sin anomalías, con tendencia y estacionalidad semanal.

    Sirve para verificar que un detector bien calibrado devuelve pocas o
    ninguna anomalía sobre una serie limpia.
    """
    rng = np.random.default_rng(42)
    n = 180
    dates = pd.date_range("2026-01-01", periods=n, freq="D")

    trend = np.linspace(100, 150, n)                        # sube de 100 a 150
    seasonal = 10 * np.sin(2 * np.pi * np.arange(n) / 7)    # ciclo semanal
    noise = rng.normal(0, 2, n)                             # ruido gaussiano suave

    values = trend + seasonal + noise
    return pd.Series(values, index=dates, name="ventas")


@pytest.fixture
def series_with_known_anomalies() -> tuple[pd.Series, list[int]]:
    """Serie diaria con tendencia + estacionalidad + 3 anomalías fuertes.

    Sirve para tests de STL — que sí debería detectar las 3.
    MAD también debería encontrar al menos las 2 más extremas.
    Devuelve (serie, [índices_anomalos]).
    """
    rng = np.random.default_rng(7)
    n = 200
    dates = pd.date_range("2026-01-01", periods=n, freq="D")

    trend = np.linspace(100, 130, n)
    seasonal = 8 * np.sin(2 * np.pi * np.arange(n) / 7)
    noise = rng.normal(0, 2, n)
    values = trend + seasonal + noise

    # Picos fuertes para que MAD también los pille con threshold default.
    anomaly_indices = [50, 120, 175]
    values[50] += 90    # pico enorme
    values[120] -= 80   # valle profundo
    values[175] += 70   # pico grande

    series = pd.Series(values, index=dates, name="ventas")
    return series, anomaly_indices


@pytest.fixture
def stationary_with_outliers() -> tuple[pd.Series, list[int]]:
    """Serie casi plana con outliers claros. Territorio MAD por antonomasia.

    Sirve para tests donde queremos afirmar comportamiento IDEAL de MAD.
    """
    rng = np.random.default_rng(3)
    n = 100
    dates = pd.date_range("2026-01-01", periods=n, freq="D")
    values = 50.0 + rng.normal(0, 1, n)  # muy plano, ruido pequeño

    anomaly_indices = [20, 55, 88]
    values[20] += 25   # outlier claro
    values[55] -= 30
    values[88] += 40

    series = pd.Series(values, index=dates, name="metric")
    return series, anomaly_indices


@pytest.fixture
def constant_series() -> pd.Series:
    """Serie constante — un detector no debe reventar sobre esto."""
    dates = pd.date_range("2026-01-01", periods=30, freq="D")
    return pd.Series([42.0] * 30, index=dates, name="const")


@pytest.fixture
def empty_series() -> pd.Series:
    """Serie vacía — debe lanzar excepción controlada."""
    return pd.Series(dtype=float, name="empty")
