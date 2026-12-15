"""Tests unitarios del MADDetector."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from anomaly_detector import MADDetector
from anomaly_detector.core.result import Anomaly


class TestMADHappyPath:
    """Casos normales de uso: MAD sobre serie estacionaria con outliers."""

    def test_finds_all_outliers_on_stationary_series(self, stationary_with_outliers):
        series, expected_indices = stationary_with_outliers
        result = MADDetector(threshold=3.5).detect(series)

        found_timestamps = {a.timestamp for a in result.anomalies}
        for idx in expected_indices:
            assert series.index[idx] in found_timestamps, (
                f"No detectó la anomalía inyectada en índice {idx}"
            )

    def test_struggles_with_seasonal_series(self, series_with_known_anomalies):
        """Test pedagógico: MAD ignora estacionalidad y por eso deja pasar
        anomalías sutiles en series con patrón. Éste es el argumento para STL."""
        series, expected_indices = series_with_known_anomalies
        result = MADDetector(threshold=3.5).detect(series)

        found = {a.timestamp for a in result.anomalies}
        detected_count = sum(1 for idx in expected_indices if series.index[idx] in found)
        # MAD pilla al menos las 2 más extremas (idx 50, 120) — las de +/-90 y -80.
        # Deja algunas escapar / mete falsos positivos — por eso hace falta STL.
        assert detected_count >= 2

    def test_returns_correct_detector_name(self, series_with_known_anomalies):
        series, _ = series_with_known_anomalies
        result = MADDetector().detect(series)
        assert result.detector_name == "mad"

    def test_total_points_matches_series_length(self, series_with_known_anomalies):
        series, _ = series_with_known_anomalies
        result = MADDetector().detect(series)
        assert result.total_points == len(series)

    def test_parameters_include_hyperparameters_and_stats(self, series_with_known_anomalies):
        series, _ = series_with_known_anomalies
        result = MADDetector(threshold=4.0).detect(series)
        assert result.parameters["threshold"] == 4.0
        assert "median" in result.parameters
        assert "mad" in result.parameters


class TestMADScoreNormalization:
    """El score debe estar en [0, 1] SIEMPRE."""

    def test_scores_in_unit_interval(self, series_with_known_anomalies):
        series, _ = series_with_known_anomalies
        result = MADDetector().detect(series)
        for anom in result.anomalies:
            assert 0.0 <= anom.score <= 1.0

    def test_more_extreme_gets_higher_score(self):
        # Con algo de ruido para que MAD > 0. Si la serie fuera EXACTAMENTE
        # plana, MAD sería cero y el detector entraría en el early return
        # de "serie constante", devolviendo lista vacía — comportamiento
        # correcto pero incompatible con lo que este test quiere afirmar.
        rng = np.random.default_rng(0)
        dates = pd.date_range("2026-01-01", periods=50, freq="D")
        values = 100.0 + rng.normal(0, 1, 50)
        values[10] += 20   # anomalía moderada
        values[20] += 100  # anomalía enorme
        series = pd.Series(values, index=dates, name="v")

        result = MADDetector(threshold=3.5).detect(series)
        scores_by_ts = {a.timestamp: a.score for a in result.anomalies}
        assert dates[10] in scores_by_ts, "debería detectar la anomalía moderada"
        assert dates[20] in scores_by_ts, "debería detectar la anomalía enorme"
        assert scores_by_ts[dates[20]] >= scores_by_ts[dates[10]]


class TestMADEdgeCases:
    """Casos límite: no debe reventar."""

    def test_constant_series_returns_no_anomalies(self, constant_series):
        result = MADDetector().detect(constant_series)
        assert result.anomalies == []
        assert result.parameters["mad"] == 0.0

    def test_empty_series_raises(self, empty_series):
        with pytest.raises(Exception):
            MADDetector().detect(empty_series)

    def test_invalid_threshold_raises(self):
        with pytest.raises(ValueError):
            MADDetector(threshold=0)
        with pytest.raises(ValueError):
            MADDetector(threshold=-1)


class TestMADComponentIsNone:
    """MAD no descompone la serie: component debe ser None siempre."""

    def test_component_always_none(self, series_with_known_anomalies):
        series, _ = series_with_known_anomalies
        result = MADDetector().detect(series)
        for anom in result.anomalies:
            assert anom.component is None
