"""Tests del STLDetector."""

from __future__ import annotations

import numpy as np
import pandas as pd

from anomaly_detector import MADDetector, STLDetector


class TestSTLAgainstMAD:
    """STL debe superar a MAD en series con estacionalidad clara."""

    def test_no_false_positives_on_clean_seasonal_series(self, clean_daily_series):
        """En serie limpia con estacionalidad semanal, STL no debe marcar picos legítimos."""
        result = STLDetector(period=7).detect(clean_daily_series)
        assert result.anomaly_rate < 0.05  # menos del 5% de puntos

    def test_finds_residual_anomalies(self, series_with_known_anomalies):
        series, expected_indices = series_with_known_anomalies
        result = STLDetector(period=7).detect(series)
        found = {a.timestamp for a in result.anomalies}
        for idx in expected_indices:
            assert series.index[idx] in found

    def test_stl_detects_drops_where_mad_is_blind(self):
        """Test del argumento central del proyecto:
        en series positivas asimétricas (ventas), MAD directo no ve las
        caídas porque el suelo natural (0) está más cerca de la mediana
        que el umbral en sigmas robustos. STL sobre residuo simétrico sí.
        """
        rng = np.random.default_rng(2026)
        n = 300
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        # Serie positiva con estacionalidad semanal y algo de tendencia
        trend = np.linspace(90_000, 110_000, n)
        seasonal = 30_000 * np.sin(2 * np.pi * np.arange(n) / 7)
        noise = rng.normal(0, 8_000, n)
        values = trend + seasonal + noise
        # Inyectamos DOS caídas fuertes: días con ventas casi cero
        drop_indices = [120, 220]
        for idx in drop_indices:
            values[idx] = 5_000  # simula "día caído por incidencia"
        series = pd.Series(np.abs(values), index=dates, name="ventas")

        mad_result = MADDetector(threshold=3.5).detect(series)
        stl_result = STLDetector(period=7, threshold=3.5).detect(series)

        mad_found = {a.timestamp for a in mad_result.anomalies}
        stl_found = {a.timestamp for a in stl_result.anomalies}

        for idx in drop_indices:
            ts = dates[idx]
            assert ts not in mad_found, (
                f"MAD detectó una caída en {ts} — no debería en serie asimétrica"
            )
            assert ts in stl_found, (
                f"STL debería detectar la caída inyectada en {ts}"
            )


class TestSTLComponents:
    """STL debe asignar componente responsable a cada anomalía."""

    def test_all_anomalies_have_component(self, series_with_known_anomalies):
        series, _ = series_with_known_anomalies
        result = STLDetector(period=7).detect(series)
        for anom in result.anomalies:
            assert anom.component in {"trend", "seasonal", "residual"}

    def test_all_anomalies_have_expected_value(self, series_with_known_anomalies):
        """Con STL sabemos qué valor esperar (trend + seasonal)."""
        series, _ = series_with_known_anomalies
        result = STLDetector(period=7).detect(series)
        for anom in result.anomalies:
            assert anom.expected is not None


class TestSTLPeriodInference:
    def test_period_inferred_for_daily_series(self, clean_daily_series):
        """Sin pasar period, debe inferir 7 desde freq='D'."""
        det = STLDetector()  # sin period
        result = det.detect(clean_daily_series)
        assert result.parameters["resolved_period"] == 7

    def test_period_required_for_ambiguous_series(self):
        """Serie sin frecuencia detectable debe pedir period explícito."""
        # TODO: crear serie con timestamps irregulares
        pass
