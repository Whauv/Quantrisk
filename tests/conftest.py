"""Pytest configuration and shared fixtures for the Quantrisk test suite."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

if "yfinance" not in sys.modules:
    yfinance_stub = types.ModuleType("yfinance")
    yfinance_stub.download = lambda *args, **kwargs: pd.DataFrame()
    yfinance_stub.set_tz_cache_location = lambda *args, **kwargs: None
    sys.modules["yfinance"] = yfinance_stub

if "fredapi" not in sys.modules:
    fredapi_stub = types.ModuleType("fredapi")

    class _Fred:
        def __init__(self, api_key: str | None = None) -> None:
            self.api_key = api_key

        def get_series(self, *args, **kwargs) -> pd.Series:
            return pd.Series(dtype=float)

    fredapi_stub.Fred = _Fred
    sys.modules["fredapi"] = fredapi_stub

from tests.helpers import (  # noqa: E402  (imported after the yfinance/fredapi stubs are installed above)
    build_sample_main_data,
    build_sample_regime_data,
    build_sample_returns,
)


@pytest.fixture(scope="session")
def sample_main_data() -> pd.DataFrame:
    return build_sample_main_data()


@pytest.fixture(scope="session")
def sample_feature_matrix(sample_main_data: pd.DataFrame) -> pd.DataFrame:
    from quantrisk.features import FeatureEngineer

    return FeatureEngineer(sample_main_data).build_feature_matrix()


@pytest.fixture(scope="session")
def sample_returns(sample_main_data: pd.DataFrame) -> pd.DataFrame:
    return build_sample_returns(sample_main_data)


@pytest.fixture(scope="session")
def sample_regime_data(sample_returns: pd.DataFrame) -> pd.DataFrame:
    return build_sample_regime_data(sample_returns.index)


@pytest.fixture(scope="session")
def sample_portfolio_weights() -> dict[str, float]:
    return {
        "sp500": 0.35,
        "msci_world": 0.20,
        "vix": 0.05,
        "gold": 0.15,
        "oil": 0.10,
        "eurusd": 0.15,
    }


@pytest.fixture()
def tmp_data_dir(tmp_path: Path) -> Path:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    return data_dir
