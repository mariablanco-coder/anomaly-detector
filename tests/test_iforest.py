"""Tests del IForestDetector."""

from __future__ import annotations

import pandas as pd
import pytest

sklearn = pytest.importorskip("sklearn")

from anomaly_detector import IForestDetector


class TestIForestHappyPath:
    def test_finds_injected_outliers_on_stationary_series(self, stationary_with_outliers):
        series, expected_indices = stationary_with_outliers
        result = IForestDetector(contamination=0.05, random_state=42).detect(series)
        found = {a.timestamp for a in result.anomalies}
        detected = sum(1 for idx in expected_indices if series.index[idx] in found)
        assert detected >= 2

    def test_returns_correct_detector_name(self, stationary_with_outliers):
        series, _ = stationary_with_outliers
        result = IForestDetector(random_state=42).detect(series)
        assert result.detector_name == "iforest"

    def test_parameters_include_contamination(self, stationary_with_outliers):
        series, _ = stationary_with_outliers
        result = IForestDetector(contamination=0.03, random_state=42).detect(series)
        assert result.parameters["contamination"] == 0.03

    def test_reproducible_with_random_state(self, stationary_with_outliers):
        series, _ = stationary_with_outliers
        r1 = IForestDetector(random_state=42).detect(series)
        r2 = IForestDetector(random_state=42).detect(series)
        assert len(r1.anomalies) == len(r2.anomalies)


class TestIForestScore:
    def test_scores_in_unit_interval(self, stationary_with_outliers):
        series, _ = stationary_with_outliers
        result = IForestDetector(random_state=42).detect(series)
        for a in result.anomalies:
            assert 0.0 <= a.score <= 1.0

    def test_component_and_expected_are_none(self, stationary_with_outliers):
        series, _ = stationary_with_outliers
        result = IForestDetector(random_state=42).detect(series)
        for a in result.anomalies:
            assert a.component is None
            assert a.expected is None


class TestIForestEdgeCases:
    def test_invalid_contamination_raises(self):
        with pytest.raises(ValueError):
            IForestDetector(contamination=0.0)
        with pytest.raises(ValueError):
            IForestDetector(contamination=0.6)

    def test_invalid_n_estimators_raises(self):
        with pytest.raises(ValueError):
            IForestDetector(n_estimators=5)

    def test_short_series_raises(self):
        dates = pd.date_range("2026-01-01", periods=10, freq="D")
        series = pd.Series(range(10), index=dates, name="v", dtype=float)
        with pytest.raises(ValueError):
            IForestDetector().detect(series)
