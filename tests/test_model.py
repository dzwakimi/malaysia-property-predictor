"""Tests for Module 3 — Model Building"""
import pathlib
import numpy as np
import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "random_forest.pkl"
PROCESSED = ROOT / "data" / "processed"


def test_model_file_exists():
    assert MODEL_PATH.exists(), f"Model not found at {MODEL_PATH}"


@pytest.fixture(scope="module")
def model_and_val():
    import joblib
    from src.features import build_features
    reg = joblib.load(MODEL_PATH)
    df_val = pd.read_csv(PROCESSED / "val.csv")
    X_val, y_val = build_features(df_val, is_train=False)
    return reg, X_val, y_val


def test_predict_shape(model_and_val):
    reg, X_val, y_val = model_and_val
    preds = reg.predict(X_val)
    assert preds.shape == (len(X_val),)


def test_predictions_are_positive(model_and_val):
    reg, X_val, _ = model_and_val
    preds = reg.predict(X_val)
    assert (preds > 0).all(), "Negative price predictions found"


def test_r2_above_threshold(model_and_val):
    from sklearn.metrics import r2_score
    reg, X_val, y_val = model_and_val
    r2 = r2_score(y_val, reg.predict(X_val))
    assert r2 > 0.5, f"R² {r2:.4f} is below minimum threshold 0.5"


def test_model_feature_count(model_and_val):
    reg, _, _ = model_and_val
    assert reg.n_features_in_ == 8


def test_rmse_reasonable(model_and_val):
    reg, X_val, y_val = model_and_val
    preds = reg.predict(X_val)
    rmse = float(np.sqrt(np.mean((preds - y_val.values) ** 2)))
    # RMSE should be less than 1 standard deviation of the target
    std_target = float(y_val.std())
    assert rmse < std_target, f"RMSE {rmse:.2f} >= std {std_target:.2f}"
