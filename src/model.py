"""
Module 3 — Model Building
Trains a RandomForestRegressor, evaluates R²/RMSE/MAE on validation,
and serialises the model.
"""

import pathlib
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

ROOT = pathlib.Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "random_forest.pkl"


def train(train_path: pathlib.Path = PROCESSED / "train.csv") -> RandomForestRegressor:
    """Train the model and save to disk."""
    from src.features import build_features

    df_train = pd.read_csv(train_path)
    X_train, y_train = build_features(df_train, is_train=True)

    reg = RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        random_state=42,
        n_jobs=-1,
    )
    reg.fit(X_train, y_train)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(reg, MODEL_PATH)
    print(f"  Model saved to {MODEL_PATH}")
    return reg


def evaluate(
    reg: RandomForestRegressor | None = None,
    val_path: pathlib.Path = PROCESSED / "val.csv",
) -> dict:
    """Evaluate on validation set. Loads model from disk if reg is None."""
    from src.features import build_features

    if reg is None:
        reg = joblib.load(MODEL_PATH)

    df_val = pd.read_csv(val_path)
    X_val, y_val = build_features(df_val, is_train=False)

    y_pred = reg.predict(X_val)

    r2 = r2_score(y_val, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_val, y_pred)))
    mae = float(mean_absolute_error(y_val, y_pred))

    print(f"\n  Validation R²   : {r2:.4f}")
    print(f"  Validation RMSE : {rmse:.4f}")
    print(f"  Validation MAE  : {mae:.4f}")

    return {"r2": r2, "rmse": rmse, "mae": mae}


if __name__ == "__main__":
    print("=== Phase 4: Model Building ===")
    print("\n  Training RandomForestRegressor (300 trees) ...")
    reg = train()
    metrics = evaluate(reg)
    print("\nDone.")
