"""Tests for the feature engineering module."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantrisk.features import FeatureEngineer


class TestFeatureEngineerInit:
    def test_empty_data_raises(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            FeatureEngineer(pd.DataFrame())


class TestGetPriceColumns:
    def test_prefers_adj_close(self) -> None:
        data = pd.DataFrame(
            {"sp500_adj close": [100.0], "sp500_close": [99.0]},
            index=pd.date_range("2020-01-01", periods=1),
        )
        engineer = FeatureEngineer(data)
        columns = engineer.get_price_columns()
        assert columns["sp500"] == "sp500_adj close"

    def test_falls_back_to_close(self) -> None:
        data = pd.DataFrame(
            {"sp500_close": [100.0]},
            index=pd.date_range("2020-01-01", periods=1),
        )
        engineer = FeatureEngineer(data)
        columns = engineer.get_price_columns()
        assert columns["sp500"] == "sp500_close"


class TestGetPriceFrame:
    def test_shape(self, sample_main_data: pd.DataFrame) -> None:
        engineer = FeatureEngineer(sample_main_data)
        prices = engineer.get_price_frame()
        assert prices.shape[1] == len(engineer.get_price_columns())
        assert not prices.empty


class TestComputeReturns:
    def test_no_nans_after_dropna(self, sample_main_data: pd.DataFrame) -> None:
        engineer = FeatureEngineer(sample_main_data)
        returns = engineer.compute_returns().dropna()
        assert not returns.isna().any().any()


class TestComputeRollingVolatility:
    def test_columns(self, sample_main_data: pd.DataFrame) -> None:
        engineer = FeatureEngineer(sample_main_data)
        returns = engineer.compute_returns().dropna()
        vol = engineer.compute_rolling_volatility(returns)
        for asset in returns.columns:
            for window in engineer.volatility_windows:
                assert f"{asset}_vol_{window}d" in vol.columns


class TestComputeMomentum:
    def test_columns(self, sample_main_data: pd.DataFrame) -> None:
        engineer = FeatureEngineer(sample_main_data)
        prices = engineer.get_price_frame()
        momentum = engineer.compute_momentum(prices)
        for asset in prices.columns:
            for label in engineer.momentum_windows:
                assert f"{asset}_mom_{label}" in momentum.columns


class TestComputeYieldCurveSlope:
    def test_arithmetic(self, sample_main_data: pd.DataFrame) -> None:
        engineer = FeatureEngineer(sample_main_data)
        slope = engineer.compute_yield_curve_slope()
        expected = sample_main_data["us10y_yield"] - sample_main_data["us2y_yield"]
        pd.testing.assert_series_equal(slope, expected.rename("yield_curve_slope"))


class TestComputeCrossAssetCorrelation:
    def test_requires_sp500(self) -> None:
        data = pd.DataFrame(
            {"gold_close": np.random.default_rng(0).random(100)},
            index=pd.date_range("2020-01-01", periods=100),
        )
        engineer = FeatureEngineer(data)
        returns = engineer.compute_returns().dropna()
        with pytest.raises(KeyError, match="S&P 500"):
            engineer.compute_cross_asset_correlation(returns)


class TestStandardizeFeatures:
    def test_removes_inf(self, sample_main_data: pd.DataFrame) -> None:
        engineer = FeatureEngineer(sample_main_data)
        returns = engineer.compute_returns().dropna()
        vol = engineer.compute_rolling_volatility(returns)
        standardized = engineer.standardize_features(vol)
        assert not np.isinf(standardized.to_numpy()).any()


class TestBuildFeatureMatrix:
    def test_no_nans(self, sample_main_data: pd.DataFrame) -> None:
        engineer = FeatureEngineer(sample_main_data)
        matrix = engineer.build_feature_matrix()
        assert not matrix.empty
        assert not matrix.isna().any().any()

    def test_single_asset_data(self) -> None:
        data = pd.DataFrame(
            {
                "sp500_close": np.linspace(100, 200, 500),
                "us10y_yield": np.linspace(2.0, 3.0, 500),
                "us2y_yield": np.linspace(1.0, 1.5, 500),
                "hy_credit_spread": np.full(500, 4.0),
                "ig_credit_spread": np.full(500, 1.5),
            },
            index=pd.date_range("2018-01-01", periods=500),
        )
        engineer = FeatureEngineer(data)
        matrix = engineer.build_feature_matrix()
        assert not matrix.empty

    def test_requires_yield_columns(self) -> None:
        data = pd.DataFrame(
            {"sp500_close": np.linspace(100, 200, 500)},
            index=pd.date_range("2018-01-01", periods=500),
        )
        engineer = FeatureEngineer(data)
        with pytest.raises(KeyError, match="Missing required columns"):
            engineer.build_feature_matrix()
