# Malaysia Property Price Predictor — PropVal KL

An AI-powered residential property valuation dashboard for the **Kuala Lumpur metropolitan area**, built with Python, scikit-learn, and Streamlit.

## Live App
> Deploy via [Streamlit Community Cloud](https://streamlit.io/cloud) — connect this repo and set main file to `app.py`.

## Features
- 🗺️ **Interactive map** — click to place a property pin and auto-update coordinates
- 🤖 **Random Forest Regressor** — R² = 0.715 on unseen holdout data
- 📊 **Model interpretation** — built-in and permutation feature importance charts
- 🎯 **Validation challenge** — compare predictions vs. actual prices on holdout set
- 💾 **Prediction history** — save and compare multiple property estimates

## Model Performance

| Metric | Value |
|--------|-------|
| R² Score | 0.715 |
| RMSE | MYR 113/sqft |
| MAE | MYR 91/sqft |

## Project Structure

```
realestate/
├── app.py                      # Streamlit web UI
├── malaysia_real_estate.csv    # Raw dataset (414 rows, KL area)
├── requirements.txt
├── src/
│   ├── prepare.py              # Data cleaning & 70/15/15 split
│   ├── features.py             # Feature engineering (8 features)
│   ├── model.py                # RandomForestRegressor training
│   ├── interpret.py            # Feature importance charts
│   └── predict.py              # Holdout prediction challenge
├── tests/                      # pytest test suite (29 tests)
└── models/                     # Saved model & charts (generated)
```

## Setup & Run

```bash
# Install dependencies
pip install -r requirements.txt

# Run the full pipeline (first time only)
python -m src.prepare
python -m src.model
python -m src.interpret

# Launch the app
streamlit run app.py
```

## Run Tests

```bash
pytest tests/ -v
```

## Dataset

`malaysia_real_estate.csv` — 414 residential property transactions in the Kuala Lumpur area.

| Column | Description |
|--------|-------------|
| X2 house age | Age of property (years) |
| X3 distance to the nearest MRT station | Distance to nearest rail station (m) |
| X4 number of convenience stores | Nearby stores (~500 m) |
| X5 latitude | WGS-84 latitude |
| X6 longitude | WGS-84 longitude |
| Y house price of unit area | **Target** — price in MYR/sqft |

## Tech Stack
- Python 3.12
- scikit-learn (RandomForestRegressor)
- Streamlit + streamlit-folium
- pandas, numpy, matplotlib
- pytest
