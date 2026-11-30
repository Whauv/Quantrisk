"""Shared utilities for input normalization and validation."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = [
    "get_data_dir",
    "normalize_portfolio_weights",
    "normalize_regime_data",
    "validate_date_window",
    "validate_portfolio_weights",
]

LOGGER = logging.getLogger(__name__)


def normalize_regime_data(regime_data: pd.DataFrame | pd.Series) -> pd.DataFrame:
    """Normalize regime data into a sorted DataFrame with a datetime index.

    Accepts a Series (treated as regime_id) or a DataFrame that must contain a
    ``regime_id`` column.  Returns a copy sorted by date.
    """
    if isinstance(regime_data, pd.Series):
        regime_frame = regime_data.to_frame(name="regime_id")
    else:
        regime_frame = regime_data.copy()

    if "regime_id" not in regime_frame.columns:
        raise KeyError("Regime data must contain a `regime_id` column.")

    regime_frame.index = pd.to_datetime(regime_frame.index)
    return regime_frame.sort_index()


def validate_portfolio_weights(
    portfolio_weights: dict[str, float],
    available_assets: pd.Index,
) -> pd.Series:
    """Validate weights against available assets and return an aligned Series."""
    missing_assets = sorted(set(portfolio_weights) - set(available_assets))
    if missing_assets:
        raise KeyError(f"Portfolio weights reference assets not present in returns: {missing_assets}")

    weights = pd.Series(portfolio_weights, dtype=float).reindex(available_assets, fill_value=0.0)
    if not weights.map(np.isfinite).all():
        raise ValueError("Portfolio weights must be finite numeric values.")
    return weights


def normalize_portfolio_weights(portfolio_weights: dict[str, float]) -> dict[str, float]:
    """Validate and normalize portfolio weights so they sum to one."""
    if not portfolio_weights:
        raise ValueError("`portfolio_weights` cannot be empty.")

    weights = pd.Series(portfolio_weights, dtype=float)
    if not weights.map(pd.notna).all():
        raise ValueError("Portfolio weights must be finite numeric values.")

    total = float(weights.sum())
    if total == 0.0:
        raise ValueError("Portfolio weights must sum to a non-zero value.")

    if abs(total - 1.0) > 1e-9:
        LOGGER.info("Normalizing portfolio weights because they do not sum to 1.0.")
        weights = weights / total

    return weights.to_dict()


def validate_date_window(start_date: str, end_date: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Validate and normalize a requested date window."""
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    if start >= end:
        raise ValueError("`start_date` must be earlier than `end_date`.")
    return start, end


def get_data_dir() -> Path:
    """Return the local data directory used for pipeline artifacts."""
    data_dir = Path(__file__).resolve().parents[2] / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir
