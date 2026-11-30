"""Tests for the risk modeling module."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantrisk.risk import RiskModeler


class TestRiskModelerInit:
    def test_empty_returns_raises(self, sample_regime_data: pd.DataFrame) -> None:
        with pytest.raises(ValueError, match="empty"):
            RiskModeler(returns=pd.DataFrame(), regime_data=sample_regime_data, portfolio_weights={"sp500": 1.0})

    def test_missing_assets_raises(self, sample_returns: pd.DataFrame, sample_regime_data: pd.DataFrame) -> None:
        with pytest.raises(KeyError, match="not_an_asset"):
            RiskModeler(returns=sample_returns, regime_data=sample_regime_data, portfolio_weights={"not_an_asset": 1.0})

    def test_confidence_out_of_range_raises(
        self, sample_returns: pd.DataFrame, sample_regime_data: pd.DataFrame, sample_portfolio_weights: dict
    ) -> None:
        with pytest.raises(ValueError, match="between 0 and 1"):
            RiskModeler(
                returns=sample_returns,
                regime_data=sample_regime_data,
                portfolio_weights=sample_portfolio_weights,
                confidence_levels=(1.5,),
            )


class TestGetAlignedData:
    def test_no_overlap_raises(self) -> None:
        index_a = pd.date_range("2020-01-01", periods=5, freq="D")
        index_b = pd.date_range("2025-01-01", periods=5, freq="D")
        returns = pd.DataFrame({"sp500": np.random.default_rng(0).random(5)}, index=index_a)
        regime = pd.DataFrame({"regime_id": [0] * 5}, index=index_b)
        modeler = RiskModeler(returns=returns, regime_data=regime, portfolio_weights={"sp500": 1.0})
        with pytest.raises(ValueError, match="overlapping"):
            modeler.get_aligned_data()


class TestComputeRegimeCovariances:
    def test_returns_per_regime(
        self, sample_returns: pd.DataFrame, sample_regime_data: pd.DataFrame, sample_portfolio_weights: dict
    ) -> None:
        modeler = RiskModeler(
            returns=sample_returns, regime_data=sample_regime_data, portfolio_weights=sample_portfolio_weights
        )
        covs = modeler.compute_regime_covariances()
        assert len(covs) > 0
        for cov in covs.values():
            assert isinstance(cov, pd.DataFrame)

    def test_covariance_is_symmetric(
        self, sample_returns: pd.DataFrame, sample_regime_data: pd.DataFrame, sample_portfolio_weights: dict
    ) -> None:
        modeler = RiskModeler(
            returns=sample_returns, regime_data=sample_regime_data, portfolio_weights=sample_portfolio_weights
        )
        covs = modeler.compute_regime_covariances()
        for cov in covs.values():
            np.testing.assert_array_almost_equal(cov.to_numpy(), cov.to_numpy().T)


class TestVaRAndES:
    def test_historical_var_positive(self) -> None:
        returns = pd.Series(np.random.default_rng(42).normal(-0.001, 0.02, 500))
        modeler = RiskModeler.__new__(RiskModeler)
        var = modeler.compute_historical_var(returns, 0.95)
        assert var > 0

    def test_historical_var_empty_returns_nan(self) -> None:
        modeler = RiskModeler.__new__(RiskModeler)
        var = modeler.compute_historical_var(pd.Series(dtype=float), 0.95)
        assert np.isnan(var)

    def test_parametric_var_positive(self) -> None:
        returns = pd.Series(np.random.default_rng(42).normal(-0.001, 0.02, 500))
        cov = pd.DataFrame([[0.0004]], index=["a"], columns=["a"])
        weights = pd.Series([1.0], index=["a"])
        modeler = RiskModeler.__new__(RiskModeler)
        var = modeler.compute_parametric_var(returns, cov, weights, 0.95)
        assert var > 0

    def test_es_exceeds_var(self) -> None:
        returns = pd.Series(np.random.default_rng(42).normal(-0.001, 0.02, 500))
        modeler = RiskModeler.__new__(RiskModeler)
        var = modeler.compute_historical_var(returns, 0.95)
        es = modeler.compute_expected_shortfall(returns, 0.95)
        assert es >= var

    def test_es_exceeds_var_at_every_confidence(self) -> None:
        returns = pd.Series(np.random.default_rng(7).normal(-0.002, 0.03, 1000))
        modeler = RiskModeler.__new__(RiskModeler)
        for cl in (0.90, 0.95, 0.99):
            var = modeler.compute_historical_var(returns, cl)
            es = modeler.compute_expected_shortfall(returns, cl)
            assert es >= var, f"ES < VaR at confidence {cl}"


class TestCompareRegimes:
    def test_columns(
        self, sample_returns: pd.DataFrame, sample_regime_data: pd.DataFrame, sample_portfolio_weights: dict
    ) -> None:
        modeler = RiskModeler(
            returns=sample_returns, regime_data=sample_regime_data, portfolio_weights=sample_portfolio_weights
        )
        summary = modeler.compare_regimes()
        assert "historical_var_95" in summary.columns
        assert "parametric_var_99" in summary.columns
        assert "expected_shortfall_95" in summary.columns
        assert "average_correlation" in summary.columns

    def test_numerical_sanity(
        self, sample_returns: pd.DataFrame, sample_regime_data: pd.DataFrame, sample_portfolio_weights: dict
    ) -> None:
        modeler = RiskModeler(
            returns=sample_returns, regime_data=sample_regime_data, portfolio_weights=sample_portfolio_weights
        )
        summary = modeler.compare_regimes()
        for col in ("historical_var_95", "historical_var_99"):
            values = summary[col].dropna()
            assert (values.abs() < 1).all()
