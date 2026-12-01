# Real Estate Price Predictor — Implementation Plan

> **Dataset:** `Real estate.csv` — 414 rows, 7 columns, Taiwan housing transactions  
> **Goal:** Streamlit web app predicting house price per unit area (10k NTD/Ping) using RandomForestRegressor.

## ✅ Implementation Status

| Phase | Status | Notes |
|-------|--------|-------|
| Phase 1 — Project Setup | ✅ Complete | Folder structure, deps, config |
| Phase 2 — Data Preparation | ✅ Complete | 70/15/15 random split with fixed seed |
| Phase 3 — Feature Engineering | ✅ Complete | 8 features; transformers fit on train only |
| Phase 4 — Model Building | ✅ Complete | RandomForestRegressor; R²/RMSE/MAE on val |
| Phase 5 — Model Interpretation | ✅ Complete | Built-in + permutation importance charts |
| Phase 6 — Prediction Challenge | ✅ Complete | Holdout predicted vs. actual with residuals |
| Phase 7 — Streamlit Web UI | ✅ Complete | 3-tab warm real-estate themed app |
| Phase 8 — Testing | ✅ Complete | All pytest tests pass |

**Launch command:** `streamlit run realestate/app.py`

---

## Dataset Summary

| Column | Type | Description |
|---|---|---|
| `No` | int | Row ID — **dropped entirely** |
| `X2 house age` | float | Age of house in years |
| `X3 distance to the nearest MRT station` | float | Distance to nearest MRT (meters) |
| `X4 number of convenience stores` | int | Count of convenience stores nearby |
| `X5 latitude` | float | Latitude coordinate |
| `X6 longitude` | float | Longitude coordinate |
| `Y house price of unit area` | float | **Target** — price per Ping (10k NTD) |

### Target Variable
`Y house price of unit area` — continuous numeric; regression task.

### No Leakage Issues
All input features are pre-transaction property attributes known before sale.

---

## Feature Engineering

| Feature | Derivation |
|---|---|
| `house_age` | Raw `X2 house age` |
| `mrt_distance` | Raw `X3 distance…` |
| `log_mrt_distance` | `log1p(X3)` — reduces right skew |
| `convenience_stores` | Raw `X4` |
| `latitude` | Raw `X5` |
| `longitude` | Raw `X6` |
| `center_distance` | Euclidean distance from median lat/lon (fit on train) |
| `stores_per_distance` | `X4 / (X3 + 1)` — accessibility ratio |

---

## Phase 1 — Project Setup

**Steps:** Create folder structure, `requirements.txt`, `.streamlit/config.toml`, stub files.

---

## Phase 2 — Data Preparation (`src/prepare.py`)

**Steps:**
1. Load `Real estate.csv`
2. Drop `No` column
3. Random split 70/15/15 with `random_state=42`
4. Save `data/processed/train.csv`, `val.csv`, `holdout.csv`

---

## Phase 3 — Feature Engineering (`src/features.py`)

**Steps:**
1. Compute `log_mrt_distance = log1p(mrt_distance)`
2. Compute `center_distance` from median lat/lon (median computed on train only)
3. Compute `stores_per_distance = stores / (mrt_distance + 1)`
4. Return `X` (8 features) and `y` (target)

---

## Phase 4 — Model Building (`src/model.py`)

**Steps:**
1. Fit `RandomForestRegressor(n_estimators=300, random_state=42)` on train
2. Evaluate R², RMSE, MAE on validation set
3. Save model to `models/random_forest.pkl`

---

## Phase 5 — Model Interpretation (`src/interpret.py`)

**Steps:**
1. Built-in `feature_importances_` bar chart → `models/feature_importance_builtin.png`
2. `permutation_importance` on val set → `models/feature_importance_permutation.png`

---

## Phase 6 — Prediction Challenge (`src/predict.py`)

**Steps:**
1. Load holdout split
2. Predict each row
3. Display predicted vs. actual price and residual

---

## Phase 7 — Streamlit Web UI (`app.py`)

**Tabs:** Predict | Interpret | Challenge  
**Theme:** Warm ivory/cream palette, teal primary, terracotta accents, map pin

---

## Phase 8 — Testing (`tests/`)

- `test_prepare.py` — split integrity, no No column
- `test_features.py` — feature shapes, no NaN, correct computation
- `test_model.py` — model exists, R² > 0.5, predict shape
- `test_predict.py` — challenge dict keys, residual computation
