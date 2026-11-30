"""Tests for the scenario analysis module."""

from __future__ import annotations

import pandas as pd
import pytest

from quantrisk.scenario import ScenarioEngine


class TestScenarioEngineInit:
    def test_empty_returns_raises(self) -> None:
        regime = pd.DataFrame({"regime_id": [0]}, index=pd.date_range("2020-01-01", periods=1))
        with pytest.raises(ValueError, match="empty"):
            ScenarioEngine(returns=pd.DataFrame(), regime_data=regime, portfolio_weights={"sp500": 1.0})

    def test_missing_assets_raises(self, sample_returns: pd.DataFrame, sample_regime_data: pd.DataFrame) -> None:
        with pytest.raises(KeyError, match="not_here"):
            ScenarioEngine(returns=sample_returns, regime_data=sample_regime_data, portfolio_weights={"not_here": 1.0})

    def test_non_finite_weights_raises(self, sample_returns: pd.DataFrame, sample_regime_data: pd.DataFrame) -> None:
        with pytest.raises(ValueError, match="finite"):
            ScenarioEngine(
                returns=sample_returns,
                regime_data=sample_regime_data,
                portfolio_weights={"sp500": float("inf")},
            )


class TestGetPortfolioReturns:
    def test_shape(
        self, sample_returns: pd.DataFrame, sample_regime_data: pd.DataFrame, sample_portfolio_weights: dict
    ) -> None:
        engine = ScenarioEngine(
            returns=sample_returns, regime_data=sample_regime_data, portfolio_weights=sample_portfolio_weights
        )
        pr = engine.get_portfolio_returns()
        assert len(pr) == len(sample_returns)


class TestApplyShocks:
    def test_zero_shock(
        self, sample_returns: pd.DataFrame, sample_regime_data: pd.DataFrame, sample_portfolio_weights: dict
    ) -> None:
        engine = ScenarioEngine(
            returns=sample_returns, regime_data=sample_regime_data, portfolio_weights=sample_portfolio_weights
        )
        result = engine.apply_shocks({k: 0.0 for k in sample_portfolio_weights})
        assert abs(result["shocked_portfolio_return"]) < 1e-12

    def test_nonzero(
        self, sample_returns: pd.DataFrame, sample_regime_data: pd.DataFrame, sample_portfolio_weights: dict
    ) -> None:
        engine = ScenarioEngine(
            returns=sample_returns, regime_data=sample_regime_data, portfolio_weights=sample_portfolio_weights
        )
        shocks = {k: -0.05 for k in sample_portfolio_weights}
        result = engine.apply_shocks(shocks)
        assert result["shocked_portfolio_return"] < 0


class TestRunMonteCarlo:
    def test_shape(
        self, sample_returns: pd.DataFrame, sample_regime_data: pd.DataFrame, sample_portfolio_weights: dict
    ) -> None:
        engine = ScenarioEngine(
            returns=sample_returns, regime_data=sample_regime_data, portfolio_weights=sample_portfolio_weights
        )
        pnl, metrics = engine.run_monte_carlo(n_simulations=100)
        assert len(pnl) == 100

    def test_deterministic(
        self, sample_returns: pd.DataFrame, sample_regime_data: pd.DataFrame, sample_portfolio_weights: dict
    ) -> None:
        engine = ScenarioEngine(
            returns=sample_returns, regime_data=sample_regime_data, portfolio_weights=sample_portfolio_weights
        )
        pnl_a, _ = engine.run_monte_carlo(n_simulations=50, random_state=99)
        pnl_b, _ = engine.run_monte_carlo(n_simulations=50, random_state=99)
        pd.testing.assert_frame_equal(pnl_a, pnl_b)

    def test_risk_metrics_columns(
        self, sample_returns: pd.DataFrame, sample_regime_data: pd.DataFrame, sample_portfolio_weights: dict
    ) -> None:
        engine = ScenarioEngine(
            returns=sample_returns, regime_data=sample_regime_data, portfolio_weights=sample_portfolio_weights
        )
        _, metrics = engine.run_monte_carlo(n_simulations=100)
        assert "confidence_level" in metrics.columns
        assert "var" in metrics.columns
        assert "cvar" in metrics.columns


class TestHistoricalReplay:
    def test_empty_window_raises(
        self, sample_returns: pd.DataFrame, sample_regime_data: pd.DataFrame, sample_portfolio_weights: dict
    ) -> None:
        engine = ScenarioEngine(
            returns=sample_returns, regime_data=sample_regime_data, portfolio_weights=sample_portfolio_weights
        )
        with pytest.raises(ValueError, match="No returns"):
            engine.historical_replay("2000-01-01", "2000-02-01")

    def test_cumulative_return_column(
        self, sample_returns: pd.DataFrame, sample_regime_data: pd.DataFrame, sample_portfolio_weights: dict
    ) -> None:
        engine = ScenarioEngine(
            returns=sample_returns, regime_data=sample_regime_data, portfolio_weights=sample_portfolio_weights
        )
        start = sample_returns.index[10].strftime("%Y-%m-%d")
        end = sample_returns.index[50].strftime("%Y-%m-%d")
        replay = engine.historical_replay(start, end)
        assert "cumulative_return" in replay.columns


class TestMonteCarloEdgeCases:
    def test_var_finite(
        self, sample_returns: pd.DataFrame, sample_regime_data: pd.DataFrame, sample_portfolio_weights: dict
    ) -> None:
        engine = ScenarioEngine(
            returns=sample_returns, regime_data=sample_regime_data, portfolio_weights=sample_portfolio_weights
        )
        _, metrics = engine.run_monte_carlo(n_simulations=200)
        assert metrics["var"].notna().all()
        assert (metrics["var"].abs() < 1).all()

    def test_cvar_exceeds_var(
        self, sample_returns: pd.DataFrame, sample_regime_data: pd.DataFrame, sample_portfolio_weights: dict
    ) -> None:
        engine = ScenarioEngine(
            returns=sample_returns, regime_data=sample_regime_data, portfolio_weights=sample_portfolio_weights
        )
        _, metrics = engine.run_monte_carlo(n_simulations=500)
        for _, row in metrics.iterrows():
            assert row["cvar"] >= row["var"]


class TestRun:
    def test_returns_regime_summary(
        self, sample_returns: pd.DataFrame, sample_regime_data: pd.DataFrame, sample_portfolio_weights: dict
    ) -> None:
        engine = ScenarioEngine(
            returns=sample_returns, regime_data=sample_regime_data, portfolio_weights=sample_portfolio_weights
        )
        result = engine.run()
        assert "regime_id" in result.columns
        assert "mean_return" in result.columns
        assert "volatility" in result.columns
        assert "cumulative_return" in result.columns
