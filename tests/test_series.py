"""Tests de la capa de normalización de series y del CSVSource."""

from __future__ import annotations

import pandas as pd
import pytest

from anomaly_detector.core.series import (
    SeriesValidationError,
    normalize_series,
    infer_frequency,
    load_series_from_csv,
)
from anomaly_detector.sources.csv import CSVSource


class TestNormalizeSeries:
    def test_sorts_by_index(self):
        idx = pd.to_datetime(["2026-01-03", "2026-01-01", "2026-01-02"])
        s = pd.Series([3.0, 1.0, 2.0], index=idx)
        result = normalize_series(s)
        assert list(result.values) == [1.0, 2.0, 3.0]

    def test_removes_duplicates_keeping_last(self):
        idx = pd.to_datetime(["2026-01-01", "2026-01-01", "2026-01-02"])
        s = pd.Series([1.0, 99.0, 2.0], index=idx)
        result = normalize_series(s)
        assert len(result) == 2
        # El duplicado se resuelve quedándose con el último (99.0)
        assert result.loc["2026-01-01"] == 99.0

    def test_raises_on_empty(self):
        with pytest.raises(SeriesValidationError):
            normalize_series(pd.Series(dtype=float))

    def test_raises_on_non_numeric(self):
        idx = pd.to_datetime(["2026-01-01", "2026-01-02"])
        s = pd.Series(["a", "b"], index=idx)
        with pytest.raises(SeriesValidationError):
            normalize_series(s)

    def test_reindexes_to_frequency(self):
        # Serie con un hueco: 2026-01-01, 03 (falta el 02)
        idx = pd.to_datetime(["2026-01-01", "2026-01-03"])
        s = pd.Series([1.0, 3.0], index=idx)
        result = normalize_series(s, freq="D", fill_method="interpolate")
        assert len(result) == 3
        assert result.loc["2026-01-02"] == 2.0  # interpolado


class TestInferFrequency:
    def test_infers_daily(self):
        idx = pd.date_range("2026-01-01", periods=10, freq="D")
        s = pd.Series(range(10), index=idx)
        assert infer_frequency(s) == "D"

    def test_returns_none_for_irregular(self):
        idx = pd.to_datetime(["2026-01-01", "2026-01-03", "2026-01-10"])
        s = pd.Series([1.0, 2.0, 3.0], index=idx)
        assert infer_frequency(s) is None


class TestCSVSource:
    def test_loads_and_normalizes(self, tmp_path):
        csv_path = tmp_path / "test.csv"
        csv_path.write_text(
            "fecha,ventas\n"
            "2026-01-03,300\n"
            "2026-01-01,100\n"
            "2026-01-02,200\n"
        )
        source = CSVSource(
            path=csv_path,
            timestamp_column="fecha",
            value_column="ventas",
        )
        series = source.load()
        assert len(series) == 3
        # Debe estar ordenada
        assert list(series.values) == [100.0, 200.0, 300.0]

    def test_missing_column_raises(self, tmp_path):
        csv_path = tmp_path / "test.csv"
        csv_path.write_text("fecha,otra\n2026-01-01,100\n")
        source = CSVSource(
            path=csv_path,
            timestamp_column="fecha",
            value_column="ventas",  # no existe
        )
        with pytest.raises(SeriesValidationError):
            source.load()
