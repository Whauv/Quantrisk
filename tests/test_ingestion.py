"""Tests for the data ingestion module."""

from __future__ import annotations

import pandas as pd
import pytest

from quantrisk.ingestion import DataIngestion


class TestValidateDates:
    def test_valid_window(self) -> None:
        ingestion = DataIngestion(start_date="2020-01-01", end_date="2021-01-01", fred_api_key="test")
        ingestion.validate_dates()

    def test_inverted_raises(self) -> None:
        with pytest.raises(ValueError, match="earlier"):
            DataIngestion(start_date="2021-01-01", end_date="2020-01-01", fred_api_key="test")


class TestNormalizeYfinanceColumns:
    def test_flattens_multiindex(self) -> None:
        ingestion = DataIngestion(start_date="2020-01-01", end_date="2021-01-01", fred_api_key="test")
        columns = pd.MultiIndex.from_tuples([("Close", "^GSPC"), ("Volume", "^GSPC")])
        data = pd.DataFrame([[100.0, 1e6], [101.0, 1.1e6]], columns=columns)
        result = ingestion.normalize_yfinance_columns(data, "sp500")
        assert list(result.columns) == ["sp500_close", "sp500_volume"]

    def test_single_level(self) -> None:
        ingestion = DataIngestion(start_date="2020-01-01", end_date="2021-01-01", fred_api_key="test")
        data = pd.DataFrame({"Close": [100.0], "Volume": [1e6]})
        result = ingestion.normalize_yfinance_columns(data, "gold")
        assert list(result.columns) == ["gold_close", "gold_volume"]


class TestValidateDatasetColumns:
    def test_complete_passes(self, sample_main_data: pd.DataFrame) -> None:
        ingestion = DataIngestion(start_date="2020-01-01", end_date="2021-01-01", fred_api_key="test")
        ingestion.validate_dataset_columns(sample_main_data)

    def test_missing_market_raises(self) -> None:
        ingestion = DataIngestion(start_date="2020-01-01", end_date="2021-01-01", fred_api_key="test")
        incomplete = pd.DataFrame(
            {"us10y_yield": [1.0], "us2y_yield": [0.5], "hy_credit_spread": [4.0], "ig_credit_spread": [1.5]},
            index=pd.date_range("2020-01-01", periods=1),
        )
        with pytest.raises(ValueError, match="market assets"):
            ingestion.validate_dataset_columns(incomplete)

    def test_missing_macro_raises(self) -> None:
        ingestion = DataIngestion(start_date="2020-01-01", end_date="2021-01-01", fred_api_key="test")
        market_cols = {f"{asset}_close": [1.0] for asset in ingestion.market_symbols}
        incomplete = pd.DataFrame(market_cols, index=pd.date_range("2020-01-01", periods=1))
        with pytest.raises(ValueError, match="macro series"):
            ingestion.validate_dataset_columns(incomplete)


class TestFetchMarketData:
    def test_returns_dataframe_with_stub(self) -> None:
        ingestion = DataIngestion(start_date="2020-01-01", end_date="2021-01-01", fred_api_key="test")
        result = ingestion.fetch_market_data()
        assert isinstance(result, pd.DataFrame)


class TestFetchMacroData:
    def test_requires_api_key(self) -> None:
        ingestion = DataIngestion.__new__(DataIngestion)
        ingestion.fred_api_key = None
        ingestion.fred_series = {"us10y_yield": "DGS10"}
        with pytest.raises(ValueError, match="FRED API key"):
            ingestion.fetch_macro_data()
