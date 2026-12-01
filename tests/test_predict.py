"""Tests for Module 5 — Prediction Challenge"""
import pytest


@pytest.fixture(scope="module")
def single_result():
    from src.predict import run_challenge
    return run_challenge(index=0)


def test_result_has_required_keys(single_result):
    required = {"predicted", "actual", "residual", "abs_error", "pct_error"}
    assert required <= set(single_result.keys())


def test_residual_correct(single_result):
    expected = single_result["predicted"] - single_result["actual"]
    assert abs(single_result["residual"] - expected) < 1e-6


def test_abs_error_correct(single_result):
    assert abs(single_result["abs_error"] - abs(single_result["residual"])) < 1e-6


def test_predicted_positive(single_result):
    assert single_result["predicted"] > 0


def test_actual_positive(single_result):
    assert single_result["actual"] > 0


def test_pct_error_non_negative(single_result):
    assert single_result["pct_error"] >= 0


def test_index_out_of_range_raises():
    from src.predict import run_challenge
    with pytest.raises(IndexError):
        run_challenge(index=999999)


def test_batch_challenge_shape():
    from src.predict import run_batch_challenge
    results = run_batch_challenge()
    assert len(results) > 0
    assert "actual" in results.columns
    assert "predicted" in results.columns
    assert "residual" in results.columns


def test_batch_residual_consistent():
    from src.predict import run_batch_challenge
    results = run_batch_challenge()
    expected = results["predicted"] - results["actual"]
    import numpy as np
    np.testing.assert_allclose(results["residual"].values, expected.values, rtol=1e-5)
