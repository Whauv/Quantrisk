"""Tests for the backtesting module."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from quantrisk.backtest import Backtester
from tests.helpers import build_sample_backtest_returns


@pytest.fixture()
def backtest_regime_data() -> pd.DataFrame:
    index = pd.date_range("2018-01-02", periods=500, freq="D")
    regime_ids = np.where(np.arange(500) % 100 < 50, 0, 1)
    return pd.DataFrame(
        {"regime_id": regime_ids, "regime_name": np.where(regime_ids == 0, "Bull", "Bear")},
        index=index,
    )


@pytest.fixture()
def backtest_returns(backtest_regime_data: pd.DataFrame) -> pd.DataFrame:
    return build_sample_backtest_returns(backtest_regime_data.index)


class TestBacktesterInit:
    def test_missing_regime_name_raises(self) -> None:
        regime = pd.DataFrame({"regime_id": [0]}, index=pd.date_range("2020-01-01", periods=1))
        with pytest.raises(KeyError, match="regime_name"):
            Backtester(regime_data=regime)

    def test_negative_transaction_cost_raises(self, backtest_regime_data: pd.DataFrame) -> None:
        with pytest.raises(ValueError, match="negative"):
            Backtester(regime_data=backtest_regime_data, transaction_cost_bps=-5.0)


class TestGetTargetWeights:
    def test_bull(self, backtest_regime_data: pd.DataFrame) -> None:
        bt = Backtester(regime_data=backtest_regime_data)
        weights = bt.get_target_weights("Bull")
        assert weights["equities"] == 0.8

    def test_bear(self, backtest_regime_data: pd.DataFrame) -> None:
        bt = Backtester(regime_data=backtest_regime_data)
        weights = bt.get_target_weights("Bear")
        assert weights["equities"] == 0.3

    def test_unknown_regime_defaults(self, backtest_regime_data: pd.DataFrame) -> None:
        bt = Backtester(regime_data=backtest_regime_data)
        weights = bt.get_target_weights("SomeUnknownRegime")
        assert weights == {"equities": 0.6, "bonds": 0.4, "gold": 0.0}


class TestGetPriceSeries:
    def test_multiindex(self, backtest_regime_data: pd.DataFrame) -> None:
        bt = Backtester(regime_data=backtest_regime_data)
        columns = pd.MultiIndex.from_tuples([("Adj Close", "SPY"), ("Volume", "SPY")])
        data = pd.DataFrame([[400.0, 1e6]], columns=columns)
        result = bt.get_price_series(data)
        assert float(result.iloc[0]) == 400.0

    def test_single_level(self, backtest_regime_data: pd.DataFrame) -> None:
        bt = Backtester(regime_data=backtest_regime_data)
        data = pd.DataFrame({"Close": [400.0], "Volume": [1e6]})
        result = bt.get_price_series(data)
        assert float(result.iloc[0]) == 400.0


class TestBuildMonthlyWeights:
    def test_benchmark_uses_static_weights(
        self, backtest_regime_data: pd.DataFrame, backtest_returns: pd.DataFrame
    ) -> None:
        bt = Backtester(regime_data=backtest_regime_data, asset_returns=backtest_returns)
        aligned = backtest_returns.join(backtest_regime_data[["regime_name"]], how="inner").dropna()
        weights = bt.build_monthly_weights(aligned, benchmark=True)
        assert (weights["equities"] == 0.6).all()
        assert (weights["bonds"] == 0.4).all()


class TestApplyTransactionCosts:
    def test_shape(self, backtest_regime_data: pd.DataFrame, backtest_returns: pd.DataFrame) -> None:
        bt = Backtester(regime_data=backtest_regime_data, asset_returns=backtest_returns)
        aligned = backtest_returns.join(backtest_regime_data[["regime_name"]], how="inner").dropna()
        weights = bt.build_monthly_weights(aligned, benchmark=True)
        costs, turnover = bt.apply_transaction_costs(weights)
        assert len(costs) == len(weights)
        assert isinstance(turnover, pd.Series)


class TestComputeMetrics:
    def test_keys(self, backtest_regime_data: pd.DataFrame, backtest_returns: pd.DataFrame) -> None:
        bt = Backtester(regime_data=backtest_regime_data, asset_returns=backtest_returns)
        path = bt.compute_portfolio_path(benchmark=True)
        metrics = bt.compute_metrics(path)
        expected_keys = {
            "annualized_return",
            "annualized_volatility",
            "sharpe_ratio",
            "sortino_ratio",
            "maximum_drawdown",
            "monthly_turnover",
        }
        assert set(metrics.keys()) == expected_keys


class TestComputePortfolioPath:
    def test_with_provided_returns(
        self, backtest_regime_data: pd.DataFrame, backtest_returns: pd.DataFrame
    ) -> None:
        bt = Backtester(regime_data=backtest_regime_data, asset_returns=backtest_returns)
        path = bt.compute_portfolio_path(benchmark=False)
        assert "cumulative_return" in path.columns
        assert "net_return" in path.columns
        assert not path.empty


class TestZeroTransactionCost:
    def test_no_cost_impact(self, backtest_regime_data: pd.DataFrame, backtest_returns: pd.DataFrame) -> None:
        bt = Backtester(regime_data=backtest_regime_data, asset_returns=backtest_returns, transaction_cost_bps=0.0)
        aligned = backtest_returns.join(backtest_regime_data[["regime_name"]], how="inner").dropna()
        weights = bt.build_monthly_weights(aligned, benchmark=True)
        costs, _ = bt.apply_transaction_costs(weights)
        assert (costs == 0.0).all()


class TestRunBacktest:
    def test_returns_comparison_and_figure(
        self, backtest_regime_data: pd.DataFrame, backtest_returns: pd.DataFrame
    ) -> None:
        bt = Backtester(regime_data=backtest_regime_data, asset_returns=backtest_returns)
        comparison, figure = bt.run_backtest()
        assert isinstance(comparison, pd.DataFrame)
        assert isinstance(figure, go.Figure)
        assert "Regime-Aware Strategy" in comparison.index
        assert "Static 60/40 Benchmark" in comparison.index
