"""Tests for the shared utilities module."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantrisk.utils import (
    get_data_dir,
    normalize_portfolio_weights,
    normalize_regime_data,
    validate_date_window,
    validate_portfolio_weights,
)


class TestNormalizeRegimeData:
    def test_series_input_produces_dataframe(self) -> None:
        index = pd.date_range("2020-01-01", periods=5, freq="D")
        series = pd.Series([0, 1, 0, 1, 0], index=index, name="regime_id")
        result = normalize_regime_data(series)
        assert isinstance(result, pd.DataFrame)
        assert "regime_id" in result.columns
        assert pd.api.types.is_datetime64_any_dtype(result.index)

    def test_dataframe_passthrough(self) -> None:
        index = pd.date_range("2020-01-01", periods=3, freq="D")
        df = pd.DataFrame({"regime_id": [0, 1, 2], "regime_name": ["A", "B", "C"]}, index=index)
        result = normalize_regime_data(df)
        assert list(result.columns) == ["regime_id", "regime_name"]
        assert len(result) == 3

    def test_missing_regime_id_raises(self) -> None:
        index = pd.date_range("2020-01-01", periods=3, freq="D")
        df = pd.DataFrame({"regime_name": ["A", "B", "C"]}, index=index)
        with pytest.raises(KeyError, match="regime_id"):
            normalize_regime_data(df)

    def test_sorts_by_index(self) -> None:
        index = pd.to_datetime(["2020-01-03", "2020-01-01", "2020-01-02"])
        df = pd.DataFrame({"regime_id": [2, 0, 1]}, index=index)
        result = normalize_regime_data(df)
        assert list(result["regime_id"]) == [0, 1, 2]


class TestValidatePortfolioWeights:
    def test_missing_assets_raises(self) -> None:
        available = pd.Index(["sp500", "gold"])
        with pytest.raises(KeyError, match="missing_asset"):
            validate_portfolio_weights({"sp500": 0.5, "missing_asset": 0.5}, available)

    def test_non_finite_raises(self) -> None:
        available = pd.Index(["sp500", "gold"])
        with pytest.raises(ValueError, match="finite"):
            validate_portfolio_weights({"sp500": float("nan"), "gold": 0.5}, available)

    def test_returns_aligned_series(self) -> None:
        available = pd.Index(["sp500", "gold", "oil"])
        result = validate_portfolio_weights({"sp500": 0.6, "gold": 0.4}, available)
        assert isinstance(result, pd.Series)
        assert result["oil"] == 0.0
        assert result["sp500"] == 0.6


class TestNormalizePortfolioWeights:
    def test_sums_to_one(self) -> None:
        result = normalize_portfolio_weights({"a": 2.0, "b": 3.0})
        assert abs(sum(result.values()) - 1.0) < 1e-9

    def test_empty_raises(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            normalize_portfolio_weights({})

    def test_zero_sum_raises(self) -> None:
        with pytest.raises(ValueError, match="non-zero"):
            normalize_portfolio_weights({"a": 0.0, "b": 0.0})

    def test_nan_raises(self) -> None:
        with pytest.raises(ValueError, match="finite"):
            normalize_portfolio_weights({"a": float("nan")})

    def test_already_normalized(self) -> None:
        result = normalize_portfolio_weights({"a": 0.5, "b": 0.5})
        assert abs(result["a"] - 0.5) < 1e-9


class TestValidateDateWindow:
    def test_valid_pair(self) -> None:
        start, end = validate_date_window("2020-01-01", "2021-01-01")
        assert start < end
        assert isinstance(start, pd.Timestamp)

    def test_inverted_raises(self) -> None:
        with pytest.raises(ValueError, match="earlier"):
            validate_date_window("2021-01-01", "2020-01-01")

    def test_equal_dates_raises(self) -> None:
        with pytest.raises(ValueError, match="earlier"):
            validate_date_window("2020-01-01", "2020-01-01")


class TestGetDataDir:
    def test_returns_path_ending_in_data(self) -> None:
        result = get_data_dir()
        assert result.name == "data"
        assert result.exists()
