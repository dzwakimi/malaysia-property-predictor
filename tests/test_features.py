"""Tests for Module 2 — Feature Engineering"""
import pathlib
import numpy as np
import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"


@pytest.fixture(scope="module")
def train_xy():
    from src.features import build_features
    df = pd.read_csv(PROCESSED / "train.csv")
    return build_features(df, is_train=True)


@pytest.fixture(scope="module")
def val_xy():
    from src.features import build_features
    df = pd.read_csv(PROCESSED / "val.csv")
    return build_features(df, is_train=False)


def test_feature_count(train_xy):
    X, y = train_xy
    assert X.shape[1] == 8, f"Expected 8 features, got {X.shape[1]}"


def test_no_string_columns(train_xy):
    X, _ = train_xy
    assert all(X[c].dtype != object for c in X.columns)


def test_no_nan_in_features(train_xy):
    X, _ = train_xy
    assert not X.isnull().any().any()


def test_log_mrt_distance_correct(train_xy):
    X, _ = train_xy
    df = pd.read_csv(PROCESSED / "train.csv")
    expected = np.log1p(df["mrt_distance"].values)
    np.testing.assert_allclose(X["log_mrt_distance"].values, expected, rtol=1e-5)


def test_stores_per_distance_correct(train_xy):
    X, _ = train_xy
    df = pd.read_csv(PROCESSED / "train.csv")
    expected = df["convenience_stores"].values / (df["mrt_distance"].values + 1)
    np.testing.assert_allclose(X["stores_per_distance"].values, expected, rtol=1e-5)


def test_center_distance_non_negative(train_xy):
    X, _ = train_xy
    assert (X["center_distance"] >= 0).all()


def test_target_matches_length(train_xy):
    X, y = train_xy
    assert len(X) == len(y)


def test_center_fit_on_train_only(train_xy, val_xy):
    """Center coordinates must be derived from train, not val."""
    from src.features import get_center
    center_lat, center_lon = get_center()
    # Center should equal training median lat/lon
    df_train = pd.read_csv(PROCESSED / "train.csv")
    assert abs(center_lat - df_train["latitude"].median()) < 1e-8
    assert abs(center_lon - df_train["longitude"].median()) < 1e-8
