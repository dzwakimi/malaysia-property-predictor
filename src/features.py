"""
Module 2 — Feature Engineering
Builds an 8-feature numeric matrix from the cleaned splits.
Transformers (median lat/lon for center_distance) are ALWAYS fit on training data only.
"""

import pathlib
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"

FEATURE_COLUMNS = [
    "house_age",
    "mrt_distance",
    "log_mrt_distance",
    "convenience_stores",
    "latitude",
    "longitude",
    "center_distance",
    "stores_per_distance",
]

TARGET_COL = "price"

# ---------------------------------------------------------------------------
# Transformer state — fit on train, applied to all splits
# ---------------------------------------------------------------------------
_CENTER_LAT: float | None = None
_CENTER_LON: float | None = None


def fit_transformers(train_df: pd.DataFrame) -> None:
    """
    Compute and store the median lat/lon from the training split.
    Must be called before build_features() on val/holdout.
    """
    global _CENTER_LAT, _CENTER_LON
    _CENTER_LAT = float(train_df["latitude"].median())
    _CENTER_LON = float(train_df["longitude"].median())


def get_center() -> tuple[float, float]:
    """Return the fitted center coordinates."""
    if _CENTER_LAT is None or _CENTER_LON is None:
        # Auto-load from training data if not yet fitted
        train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
        fit_transformers(train_df)
    return _CENTER_LAT, _CENTER_LON


def build_features(
    df: pd.DataFrame,
    is_train: bool = False,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Build feature matrix X and target y.

    Parameters
    ----------
    df       : cleaned DataFrame (output of prepare.py)
    is_train : if True, fit center coordinates from this split

    Returns
    -------
    X : pd.DataFrame  — shape (n, 8), fully numeric
    y : pd.Series     — target price
    """
    if is_train:
        fit_transformers(df)

    center_lat, center_lon = get_center()

    feat = pd.DataFrame(index=df.index)

    # Base features
    feat["house_age"] = df["house_age"].astype(float)
    feat["mrt_distance"] = df["mrt_distance"].astype(float)
    feat["log_mrt_distance"] = np.log1p(df["mrt_distance"].astype(float))
    feat["convenience_stores"] = df["convenience_stores"].astype(float)
    feat["latitude"] = df["latitude"].astype(float)
    feat["longitude"] = df["longitude"].astype(float)

    # Engineered: Euclidean distance from median centre of training set
    feat["center_distance"] = np.sqrt(
        (df["latitude"].astype(float) - center_lat) ** 2
        + (df["longitude"].astype(float) - center_lon) ** 2
    )

    # Engineered: accessibility ratio (stores per unit distance)
    feat["stores_per_distance"] = (
        df["convenience_stores"].astype(float) / (df["mrt_distance"].astype(float) + 1)
    )

    X = feat[FEATURE_COLUMNS].copy()
    y = df[TARGET_COL].astype(float)

    assert not X.isnull().any().any(), "NaN values found in feature matrix"
    return X, y


if __name__ == "__main__":
    print("=== Phase 3: Feature Engineering ===")
    for split_name in ["train", "val", "holdout"]:
        df = pd.read_csv(PROCESSED_DIR / f"{split_name}.csv")
        is_train = split_name == "train"
        X, y = build_features(df, is_train=is_train)
        print(f"  {split_name:8s}: X shape {X.shape}  |  y mean: {y.mean():.2f}")
        string_cols = [c for c in X.columns if X[c].dtype == object]
        assert not string_cols, f"String columns in X: {string_cols}"
    print(f"\nFeature columns: {FEATURE_COLUMNS}")
    print("Done.")
