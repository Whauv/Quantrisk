"""Shared test data builders for the Quantrisk test suite."""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_sample_main_data(periods: int = 700) -> pd.DataFrame:
    """Create a deterministic sample market and macro dataset for tests."""
    index = pd.date_range("2018-01-01", periods=periods, freq="D", name="date")
    base_trend = np.linspace(100.0, 180.0, periods)
    wave = np.sin(np.linspace(0.0, 14.0, periods))

    data = pd.DataFrame(
        {
            "sp500_close": base_trend + wave * 2.0,
            "msci_world_close": base_trend * 0.92 + wave * 1.5,
            "vix_close": 20.0 + np.cos(np.linspace(0.0, 20.0, periods)) * 2.5,
            "gold_close": 150.0 + np.sin(np.linspace(0.0, 10.0, periods)) * 3.0,
            "oil_close": 60.0 + np.cos(np.linspace(0.0, 18.0, periods)) * 4.0,
            "eurusd_close": 1.12 + np.sin(np.linspace(0.0, 9.0, periods)) * 0.03,
            "us10y_yield": 2.0 + np.sin(np.linspace(0.0, 6.0, periods)) * 0.25,
            "us2y_yield": 1.6 + np.cos(np.linspace(0.0, 7.0, periods)) * 0.18,
        },
        index=index,
    )
    data["hy_credit_spread"] = 4.0 + np.cos(np.linspace(0.0, 11.0, periods)) * 0.3
    data["ig_credit_spread"] = 1.5 + np.sin(np.linspace(0.0, 8.0, periods)) * 0.15
    return data


def build_sample_regime_data(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Create a deterministic alternating regime DataFrame for tests."""
    regime_ids = np.where(np.arange(len(index)) % 2 == 0, 0, 1)
    return pd.DataFrame(
        {
            "regime_id": regime_ids,
            "regime_name": np.where(regime_ids == 0, "Bull", "Bear"),
        },
        index=index,
    )


def build_sample_returns(main_data: pd.DataFrame) -> pd.DataFrame:
    """Build daily returns from sample main data via FeatureEngineer."""
    from quantrisk.features import FeatureEngineer

    engineer = FeatureEngineer(main_data)
    return engineer.compute_returns().dropna()


def build_sample_backtest_returns(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Create deterministic equities/bonds/gold proxy returns for backtester tests."""
    rng = np.random.default_rng(42)
    n = len(index)
    return pd.DataFrame(
        {
            "equities": rng.normal(0.0004, 0.012, n),
            "bonds": rng.normal(0.0001, 0.005, n),
            "gold": rng.normal(0.0002, 0.008, n),
        },
        index=index,
    )
