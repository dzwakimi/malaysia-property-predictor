"""
Module 4 — Model Interpretation
Generates built-in and permutation feature importance charts.
"""

import pathlib
import pandas as pd
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance

ROOT = pathlib.Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "random_forest.pkl"
BUILTIN_CHART = MODELS_DIR / "feature_importance_builtin.png"
PERMUTATION_CHART = MODELS_DIR / "feature_importance_permutation.png"

TEAL = "#226F6D"
TERRACOTTA = "#D96B43"


def run_interpretation(
    model_path: pathlib.Path = MODEL_PATH,
    val_path: pathlib.Path = PROCESSED / "val.csv",
) -> dict:
    from src.features import build_features, FEATURE_COLUMNS

    reg = joblib.load(model_path)
    df_val = pd.read_csv(val_path)
    X_val, y_val = build_features(df_val, is_train=False)

    # --- Built-in importance ----------------------------------------------
    builtin_imp = reg.feature_importances_
    builtin_s = pd.Series(builtin_imp, index=FEATURE_COLUMNS).sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    builtin_s.sort_values().plot.barh(ax=ax, color=TEAL)
    ax.set_title("Built-in Feature Importance (Mean Decrease Impurity)", fontsize=12)
    ax.set_xlabel("Importance")
    ax.set_facecolor("#FAF7F2")
    fig.patch.set_facecolor("#FAF7F2")
    plt.tight_layout()
    fig.savefig(BUILTIN_CHART, dpi=120)
    plt.close(fig)
    print(f"  Saved: {BUILTIN_CHART}")

    # --- Permutation importance -------------------------------------------
    perm_result = permutation_importance(
        reg, X_val, y_val, n_repeats=10, random_state=42, n_jobs=-1
    )
    perm_s = pd.Series(perm_result.importances_mean, index=FEATURE_COLUMNS).sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    perm_s.sort_values().plot.barh(ax=ax, color=TERRACOTTA)
    ax.set_title("Permutation Feature Importance (Validation Set)", fontsize=12)
    ax.set_xlabel("Mean R² Decrease")
    ax.set_facecolor("#FAF7F2")
    fig.patch.set_facecolor("#FAF7F2")
    plt.tight_layout()
    fig.savefig(PERMUTATION_CHART, dpi=120)
    plt.close(fig)
    print(f"  Saved: {PERMUTATION_CHART}")

    # --- Comparison table -------------------------------------------------
    comp = pd.DataFrame({
        "builtin_rank": range(1, len(FEATURE_COLUMNS) + 1),
        "builtin_score": builtin_s.values,
    }, index=builtin_s.index)

    perm_r = perm_s.reset_index()
    perm_r.columns = ["feature", "perm_score"]
    perm_r["perm_rank"] = range(1, len(FEATURE_COLUMNS) + 1)
    perm_r = perm_r.set_index("feature")
    comp = comp.join(perm_r)

    print("\n  Feature Importance Comparison:")
    print(f"  {'Feature':<22} {'B-Rank':>7} {'B-Score':>9} {'P-Rank':>7} {'P-Score':>9}")
    print("  " + "-" * 58)
    for feat, row in comp.iterrows():
        print(f"  {feat:<22} {int(row['builtin_rank']):>7} {row['builtin_score']:>9.4f} {int(row['perm_rank']):>7} {row['perm_score']:>9.4f}")

    return {"builtin": builtin_s.to_dict(), "permutation": perm_s.to_dict()}


if __name__ == "__main__":
    print("=== Phase 5: Model Interpretation ===")
    run_interpretation()
    print("\nDone.")
