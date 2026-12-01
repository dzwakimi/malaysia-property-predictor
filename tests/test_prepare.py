"""Tests for Module 1 — Data Preparation"""
import pathlib
import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"


@pytest.fixture(scope="module")
def splits():
    train = pd.read_csv(PROCESSED / "train.csv")
    val = pd.read_csv(PROCESSED / "val.csv")
    holdout = pd.read_csv(PROCESSED / "holdout.csv")
    return train, val, holdout


def test_no_column_absent(splits):
    """'No' (row ID) must not appear in any split."""
    for df in splits:
        assert "No" not in df.columns


def test_expected_columns_present(splits):
    expected = {"house_age", "mrt_distance", "convenience_stores",
                "latitude", "longitude", "price"}
    for df in splits:
        assert expected <= set(df.columns)


def test_no_missing_values(splits):
    for df in splits:
        assert df.isnull().sum().sum() == 0, "Missing values found in split"


def test_split_sizes(splits):
    train, val, holdout = splits
    total = len(train) + len(val) + len(holdout)
    assert 0.65 <= len(train) / total <= 0.75
    assert 0.10 <= len(val) / total <= 0.20
    assert 0.10 <= len(holdout) / total <= 0.20


def test_target_is_positive(splits):
    """All house prices must be positive."""
    for df in splits:
        assert (df["price"] > 0).all()


def test_splits_non_overlapping(splits):
    """Train, val, holdout rows must be disjoint (by price+age identity)."""
    train, val, holdout = splits
    # Use a composite key that should be unique enough
    t = set(zip(train["price"].round(2), train["house_age"].round(2)))
    v = set(zip(val["price"].round(2), val["house_age"].round(2)))
    h = set(zip(holdout["price"].round(2), holdout["house_age"].round(2)))
    # Allow small overlap from true duplicates in raw data, but not systematic
    assert len(t & v) / len(v) < 0.05
    assert len(t & h) / len(h) < 0.05
