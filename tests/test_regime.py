"""Tests for the regime detection module."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantrisk.regime import RegimeDetector


class TestRegimeDetectorInit:
    def test_n_regimes_below_two_raises(self, sample_feature_matrix: pd.DataFrame) -> None:
        with pytest.raises(ValueError, match="at least 2"):
            RegimeDetector(features=sample_feature_matrix, n_regimes=1)

    def test_empty_features_raises(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            RegimeDetector(features=pd.DataFrame())

    def test_nan_features_raises(self, sample_feature_matrix: pd.DataFrame) -> None:
        dirty = sample_feature_matrix.copy()
        dirty.iloc[0, 0] = np.nan
        with pytest.raises(ValueError, match="NaN"):
            RegimeDetector(features=dirty)

    def test_too_few_observations_raises(self, sample_feature_matrix: pd.DataFrame) -> None:
        short = sample_feature_matrix.head(5)
        with pytest.raises(ValueError, match="too short"):
            RegimeDetector(features=short, n_regimes=4).fit()


class TestFit:
    def test_returns_expected_columns(self, sample_feature_matrix: pd.DataFrame) -> None:
        detector = RegimeDetector(features=sample_feature_matrix, n_regimes=2)
        result = detector.fit()
        assert "regime_id" in result.columns
        assert "regime_name" in result.columns
        assert any(c.startswith("regime_prob_") for c in result.columns)

    def test_regime_ids_in_range(self, sample_feature_matrix: pd.DataFrame) -> None:
        n = 3
        detector = RegimeDetector(features=sample_feature_matrix, n_regimes=n)
        result = detector.fit()
        assert set(result["regime_id"].unique()).issubset(set(range(n)))

    def test_probabilities_sum_to_one(self, sample_feature_matrix: pd.DataFrame) -> None:
        detector = RegimeDetector(features=sample_feature_matrix, n_regimes=2)
        result = detector.fit()
        prob_cols = [c for c in result.columns if c.startswith("regime_prob_")]
        row_sums = result[prob_cols].sum(axis=1)
        assert np.allclose(row_sums, 1.0, atol=1e-6)


class TestNameRegimes:
    def test_assigns_known_names(self, sample_feature_matrix: pd.DataFrame) -> None:
        detector = RegimeDetector(features=sample_feature_matrix, n_regimes=4)
        detector.fit()
        expected_names = {"Bull", "Bear", "High-Vol Crisis", "Low-Vol Grind"}
        actual_names = set(detector.regime_names_.values())
        assert actual_names == expected_names


class TestValidate:
    def test_without_fit_raises(self, sample_feature_matrix: pd.DataFrame) -> None:
        detector = RegimeDetector(features=sample_feature_matrix, n_regimes=2)
        with pytest.raises(ValueError, match="fit"):
            detector.validate()

    def test_returns_dataframe(self, sample_feature_matrix: pd.DataFrame) -> None:
        detector = RegimeDetector(features=sample_feature_matrix, n_regimes=2)
        detector.fit()
        result = detector.validate()
        assert isinstance(result, pd.DataFrame)


class TestSaveToMainDataframe:
    def test_joins_regime_columns(self, sample_main_data: pd.DataFrame, sample_feature_matrix: pd.DataFrame) -> None:
        detector = RegimeDetector(features=sample_feature_matrix, main_data=sample_main_data, n_regimes=2)
        detector.fit()
        combined = detector.save_to_main_dataframe()
        assert "regime_id" in combined.columns
        assert "regime_name" in combined.columns

    def test_without_fit_raises(self, sample_feature_matrix: pd.DataFrame) -> None:
        detector = RegimeDetector(features=sample_feature_matrix, n_regimes=2)
        with pytest.raises(ValueError, match="fit"):
            detector.save_to_main_dataframe()
