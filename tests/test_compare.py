"""Tests del módulo core/compare."""

from __future__ import annotations

import pandas as pd

from anomaly_detector import MADDetector, STLDetector
from anomaly_detector.core.compare import compare_detectors


class TestCompareBasics:
    def test_runs_multiple_detectors(self, series_with_known_anomalies):
        series, _ = series_with_known_anomalies
        comparison = compare_detectors(
            series,
            [MADDetector(threshold=3.5), STLDetector(period=7)],
        )
        assert set(comparison.results.keys()) == {"mad", "stl"}
        assert comparison.total_points == len(series)

    def test_jaccard_diagonal_is_one(self, series_with_known_anomalies):
        series, _ = series_with_known_anomalies
        comparison = compare_detectors(series, [MADDetector(), STLDetector(period=7)])
        assert comparison.jaccard("mad", "mad") == 1.0
        assert comparison.jaccard("stl", "stl") == 1.0

    def test_jaccard_symmetric(self, series_with_known_anomalies):
        series, _ = series_with_known_anomalies
        comparison = compare_detectors(series, [MADDetector(), STLDetector(period=7)])
        assert comparison.jaccard("mad", "stl") == comparison.jaccard("stl", "mad")

    def test_wide_table_has_expected_columns(self, series_with_known_anomalies):
        series, _ = series_with_known_anomalies
        comparison = compare_detectors(series, [MADDetector(), STLDetector(period=7)])
        wide = comparison.wide_table()
        for col in ["timestamp", "value", "mad_score", "stl_score", "mad_detected", "stl_detected"]:
            assert col in wide.columns


class TestConsensus:
    def test_consensus_returns_only_multi_detected(self, series_with_known_anomalies):
        series, _ = series_with_known_anomalies
        comparison = compare_detectors(series, [MADDetector(), STLDetector(period=7)])
        consensus = comparison.consensus_anomalies(min_methods=2)
        for _, row in consensus.iterrows():
            assert pd.notna(row["mad_score"])
            assert pd.notna(row["stl_score"])
