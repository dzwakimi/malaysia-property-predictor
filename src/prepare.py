"""
Module 1 — Data Preparation
Loads malaysia_real_estate.csv, drops the row-ID column, and produces random
train / validation / holdout splits (70 / 15 / 15) with a fixed seed.
"""

import pathlib
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = pathlib.Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "malaysia_real_estate.csv"
PROCESSED_DIR = ROOT / "data" / "processed"

TARGET = "Y house price of unit area"
DROP_COLS = ["No"]


def load_and_prepare(
    csv_path: pathlib.Path = RAW_CSV,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load, clean, and split the dataset.

    Returns
    -------
    train_df, val_df, holdout_df : pd.DataFrame
        Each contains the 5 base feature columns + target.
    """
    df = pd.read_csv(csv_path)

    # Drop row ID — never used as a feature
    df = df.drop(columns=DROP_COLS, errors="ignore")

    # Rename for convenience (shorter internal names)
    df = df.rename(columns={
        "X2 house age": "house_age",
        "X3 distance to the nearest MRT station": "mrt_distance",
        "X4 number of convenience stores": "convenience_stores",
        "X5 latitude": "latitude",
        "X6 longitude": "longitude",
        "Y house price of unit area": "price",
    })

    # Confirm no missing values
    assert df.isnull().sum().sum() == 0, "Unexpected missing values found"

    # Random 70 / 15 / 15 split (fixed seed for reproducibility)
    train_df, temp_df = train_test_split(df, test_size=0.30, random_state=42)
    val_df, holdout_df = train_test_split(temp_df, test_size=0.50, random_state=42)

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    holdout_df = holdout_df.reset_index(drop=True)

    # Persist splits
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(PROCESSED_DIR / "train.csv", index=False)
    val_df.to_csv(PROCESSED_DIR / "val.csv", index=False)
    holdout_df.to_csv(PROCESSED_DIR / "holdout.csv", index=False)

    for name, split in [("train", train_df), ("val", val_df), ("holdout", holdout_df)]:
        print(
            f"  {name:8s}: {len(split):4d} rows | "
            f"price range: {split['price'].min():.1f} - {split['price'].max():.1f} | "
            f"mean: {split['price'].mean():.2f}"
        )

    return train_df, val_df, holdout_df


if __name__ == "__main__":
    print("=== Phase 2: Data Preparation ===")
    train, val, holdout = load_and_prepare()
    print(f"\nSaved splits to: {PROCESSED_DIR}")
    print("Done.")
