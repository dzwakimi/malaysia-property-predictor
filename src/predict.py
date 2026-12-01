"""
Module 5 — Prediction Challenge
Runs predicted vs. actual on holdout rows and reports residuals.
"""

import pathlib
import numpy as np
import pandas as pd
import joblib

ROOT = pathlib.Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
MODEL_PATH = ROOT / "models" / "random_forest.pkl"


def load_holdout(holdout_path: pathlib.Path = PROCESSED / "holdout.csv") -> pd.DataFrame:
    return pd.read_csv(holdout_path)


def predict_property(row: pd.Series, reg=None) -> dict:
    """
    Predict price for a single holdout row.

    Returns dict with: predicted, actual, residual, abs_error, pct_error
    """
    from src.features import build_features

    if reg is None:
        reg = joblib.load(MODEL_PATH)

    row_df = row.to_frame().T.reset_index(drop=True)
    X, y = build_features(row_df, is_train=False)

    predicted = float(reg.predict(X)[0])
    actual = float(y.iloc[0])
    residual = predicted - actual
    abs_error = abs(residual)
    pct_error = abs_error / actual * 100 if actual != 0 else 0.0

    return {
        "predicted": predicted,
        "actual": actual,
        "residual": residual,
        "abs_error": abs_error,
        "pct_error": pct_error,
    }


def run_challenge(index: int = 0) -> dict:
    """Run prediction challenge on a specific holdout row by integer position."""
    holdout = load_holdout()
    if index < 0 or index >= len(holdout):
        raise IndexError(f"Index {index} out of range (0-{len(holdout)-1})")
    row = holdout.iloc[index]
    reg = joblib.load(MODEL_PATH)
    result = predict_property(row, reg)
    return result


def run_batch_challenge() -> pd.DataFrame:
    """Run predictions on all holdout rows and return a comparison DataFrame."""
    from src.features import build_features

    holdout = load_holdout()
    reg = joblib.load(MODEL_PATH)
    X_hold, y_hold = build_features(holdout, is_train=False)
    y_pred = reg.predict(X_hold)

    results = pd.DataFrame({
        "actual": y_hold.values,
        "predicted": y_pred,
        "residual": y_pred - y_hold.values,
        "abs_error": np.abs(y_pred - y_hold.values),
    })
    results["house_age"] = holdout["house_age"].values
    results["mrt_distance"] = holdout["mrt_distance"].values
    results["convenience_stores"] = holdout["convenience_stores"].values
    results["latitude"] = holdout["latitude"].values
    results["longitude"] = holdout["longitude"].values
    return results


if __name__ == "__main__":
    print("=== Phase 6: Prediction Challenge ===")
    holdout = load_holdout()
    sample = holdout.sample(5, random_state=7).reset_index()
    print(f"\n{'#':<4} {'Actual':>8} {'Predicted':>10} {'Residual':>10} {'%Err':>7}")
    print("-" * 44)
    for _, row in sample.iterrows():
        r = run_challenge(holdout.index.get_loc(row["index"]))
        print(f"     {r['actual']:>8.2f} {r['predicted']:>10.2f} {r['residual']:>10.2f} {r['pct_error']:>6.1f}%")
    print("\nDone.")
