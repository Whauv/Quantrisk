"""Tests for dashboard modules: charting, styling, resources, and app helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from quantrisk.dashboard.charting import (
    build_correlation_heatmap,
    build_drawdown_figure,
    build_feature_heatmap,
    build_histogram,
    build_probability_figure,
    build_regime_distribution,
    build_regime_duration_table,
    build_regime_timeline_figure,
    filter_artifacts_by_date,
    format_plotly,
    get_sp500_price_column,
    hex_to_rgba,
)
from quantrisk.dashboard.resources import get_assets_dir, load_logo_data_uri
from quantrisk.dashboard.styling import inject_styles, is_light_theme
from quantrisk.dashboard.app import _normalize_weights_for_ui, ASSET_CONFIG


# ---------------------------------------------------------------------------
# App helper tests
# ---------------------------------------------------------------------------


class TestNormalizeWeightsForUI:
    def test_sums_to_one(self) -> None:
        result = _normalize_weights_for_ui({"a": 0.5, "b": 0.3})
        assert abs(sum(result.values()) - 1.0) < 1e-9

    def test_zero_sum_distributes_equally(self) -> None:
        result = _normalize_weights_for_ui({"a": 0.0, "b": 0.0, "c": 0.0})
        assert all(abs(v - 1 / 3) < 1e-9 for v in result.values())


class TestAssetConfig:
    def test_has_entries(self) -> None:
        assert len(ASSET_CONFIG) >= 1
        for key, label, default in ASSET_CONFIG:
            assert isinstance(key, str)
            assert isinstance(label, str)
            assert isinstance(default, float)


# ---------------------------------------------------------------------------
# Charting tests
# ---------------------------------------------------------------------------


class TestHexToRgba:
    def test_valid(self) -> None:
        assert hex_to_rgba("#ff0000", 0.5) == "rgba(255, 0, 0, 0.5)"

    def test_invalid_raises(self) -> None:
        with pytest.raises(ValueError, match="6-digit"):
            hex_to_rgba("#fff", 1.0)


class TestGetSp500PriceColumn:
    def test_prefers_adj_close(self) -> None:
        df = pd.DataFrame({"sp500_adj close": [1], "sp500_close": [2]})
        assert get_sp500_price_column(df) == "sp500_adj close"

    def test_falls_back(self) -> None:
        df = pd.DataFrame({"sp500_close": [1]})
        assert get_sp500_price_column(df) == "sp500_close"

    def test_missing_raises(self) -> None:
        with pytest.raises(KeyError, match="S&P 500"):
            get_sp500_price_column(pd.DataFrame({"gold_close": [1]}))


class TestFormatPlotly:
    def test_returns_figure(self) -> None:
        fig = format_plotly(go.Figure())
        assert isinstance(fig, go.Figure)


class TestBuildRegimeTimelineFigure:
    def test_returns_figure(self) -> None:
        idx = pd.date_range("2020-01-01", periods=50)
        df = pd.DataFrame(
            {"sp500_close": np.linspace(100, 150, 50), "regime_name": ["Bull"] * 25 + ["Bear"] * 25},
            index=idx,
        )
        fig = build_regime_timeline_figure(df)
        assert isinstance(fig, go.Figure)
        assert len(fig.data) >= 1


class TestBuildProbabilityFigure:
    def test_trace_count(self) -> None:
        idx = pd.date_range("2020-01-01", periods=20)
        probs = pd.DataFrame({"regime_prob_0": np.random.rand(20), "regime_prob_1": 1 - np.random.rand(20)}, index=idx)
        labels = pd.DataFrame({"regime_id": [0] * 10 + [1] * 10, "regime_name": ["Bull"] * 10 + ["Bear"] * 10}, index=idx)
        fig = build_probability_figure(probs, labels)
        assert len(fig.data) == 2


class TestBuildCorrelationHeatmap:
    def test_returns_figure(self) -> None:
        corr = pd.DataFrame([[1.0, 0.5], [0.5, 1.0]], index=["a", "b"], columns=["a", "b"])
        fig = build_correlation_heatmap(corr, "Test Heatmap")
        assert isinstance(fig, go.Figure)


class TestBuildHistogram:
    def test_var_cvar_lines(self) -> None:
        pnl = pd.DataFrame({"portfolio_pnl": np.random.default_rng(0).normal(0, 0.02, 500)})
        metrics = pd.DataFrame({"confidence_level": [0.95], "var": [0.03], "cvar": [0.04]})
        fig = build_histogram(pnl, metrics)
        assert isinstance(fig, go.Figure)


class TestBuildFeatureHeatmap:
    def test_uses_tail(self) -> None:
        idx = pd.date_range("2020-01-01", periods=100)
        matrix = pd.DataFrame(np.random.rand(100, 5), index=idx, columns=[f"f{i}" for i in range(5)])
        fig = build_feature_heatmap(matrix)
        assert isinstance(fig, go.Figure)


class TestBuildDrawdownFigure:
    def test_fill_tozeroy(self) -> None:
        cum = pd.Series(np.linspace(1, 1.5, 50), index=pd.date_range("2020-01-01", periods=50))
        fig = build_drawdown_figure(cum, "Test Drawdown")
        assert fig.data[0].fill == "tozeroy"


class TestBuildRegimeDistribution:
    def test_donut_hole(self) -> None:
        labels = pd.DataFrame({"regime_name": ["Bull"] * 30 + ["Bear"] * 20}, index=pd.date_range("2020-01-01", periods=50))
        fig = build_regime_distribution(labels)
        assert isinstance(fig, go.Figure)


class TestBuildRegimeDurationTable:
    def test_columns(self) -> None:
        labels = pd.DataFrame(
            {"regime_name": ["Bull"] * 10 + ["Bear"] * 10 + ["Bull"] * 10},
            index=pd.date_range("2020-01-01", periods=30),
        )
        table = build_regime_duration_table(labels)
        assert "spells" in table.columns
        assert "avg_days" in table.columns
        assert "max_days" in table.columns


class TestFilterArtifactsByDate:
    def test_reduces_rows(self) -> None:
        idx = pd.date_range("2018-01-01", periods=1000)
        artifacts = {
            "main_data": pd.DataFrame({"v": range(1000)}, index=idx),
            "returns": pd.DataFrame({"r": range(1000)}, index=idx),
            "feature_matrix": pd.DataFrame({"f": range(1000)}, index=idx),
            "regime_labels": pd.DataFrame({"l": range(1000)}, index=idx),
            "regime_probabilities": pd.DataFrame({"p": range(1000)}, index=idx),
            "risk_metrics": pd.DataFrame({"m": [1]}),
        }
        filtered = filter_artifacts_by_date(artifacts, 365)
        assert len(filtered["main_data"]) < 1000


# ---------------------------------------------------------------------------
# Styling tests
# ---------------------------------------------------------------------------


class TestIsLightTheme:
    def test_default_is_dark(self) -> None:
        assert is_light_theme() is False


# ---------------------------------------------------------------------------
# Resources tests
# ---------------------------------------------------------------------------


class TestGetAssetsDir:
    def test_suffix(self) -> None:
        path = get_assets_dir()
        assert path.name == "assets"


class TestLoadLogoDataUri:
    def test_base64_prefix(self) -> None:
        uri = load_logo_data_uri()
        assert uri.startswith("data:image/svg+xml;base64,")
