"""
Malaysia Property Valuation Dashboard — PropTech SaaS UI
Tabs: Predict | Interpret | Challenge
"""
import contextlib
import io
import pathlib
import sys

import folium
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

ROOT = pathlib.Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import build_features, FEATURE_COLUMNS, get_center
from src.predict import run_batch_challenge
from src.model import evaluate

MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "random_forest.pkl"
BUILTIN_CHART = MODELS_DIR / "feature_importance_builtin.png"
PERMUTATION_CHART = MODELS_DIR / "feature_importance_permutation.png"
PROCESSED = ROOT / "data" / "processed"

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="PropVal KL — Property Valuation",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# CSS — clean SaaS design
# ---------------------------------------------------------------------------
st.markdown("""
<style>
/* ---- Global ---- */
html, body, [class*="css"] { font-family: "Inter", "Segoe UI", system-ui, sans-serif; }
.block-container { padding: 1.5rem 2rem 2rem; max-width: 1400px; }

/* ---- App header ---- */
.app-header-bar {
    padding-bottom: 0.75rem;
    border-bottom: 2px solid #E4DDD0;
    margin-bottom: 1rem;
}

/* ---- Section labels ---- */
.section-label {
    font-size: 0.72rem; font-weight: 700; color: #226F6D;
    text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 0.4rem;
}

/* ---- Metric card ---- */
div[data-testid="metric-container"] {
    background: #FFFFFF; border: 1.5px solid #E8E3DB;
    border-radius: 10px; padding: 0.9rem 1.1rem;
}

/* ---- Valuation result card ---- */
.val-card {
    background: linear-gradient(135deg, #1a5c5a 0%, #226F6D 100%);
    border-radius: 14px; padding: 1.6rem 1.8rem; color: #fff; margin-bottom: 1rem;
}
.val-price { font-size: 2.6rem; font-weight: 800; letter-spacing: -0.02em; line-height: 1; }
.val-unit  { font-size: 0.9rem; opacity: 0.8; margin-top: 0.3rem; }
.val-badge {
    display: inline-block; background: rgba(255,255,255,0.2);
    border-radius: 20px; padding: 0.2rem 0.75rem;
    font-size: 0.78rem; font-weight: 600; margin-top: 0.75rem;
}

/* ---- Input panel card ---- */
.input-panel {
    background: #FFFFFF; border: 1.5px solid #E8E3DB;
    border-radius: 12px; padding: 1.25rem 1.4rem; margin-bottom: 1rem;
}

/* ---- History table ---- */
.history-row {
    display: flex; justify-content: space-between; align-items: center;
    padding: 0.5rem 0.75rem; border-radius: 8px; margin-bottom: 0.3rem;
    background: #FAFAF9; border: 1px solid #EEEBE5; font-size: 0.85rem;
}

/* ---- Tooltip helper ---- */
.tooltip-hint { font-size: 0.75rem; color: #9CA3AF; margin-top: -0.3rem; margin-bottom: 0.5rem; }

/* ---- Buttons ---- */
div[data-testid="stButton"] > button[kind="primary"] {
    background: #226F6D; border: none; border-radius: 8px;
    font-weight: 700; letter-spacing: 0.03em; font-size: 0.9rem;
    padding: 0.6rem 1.5rem;
}
div[data-testid="stButton"] > button[kind="primary"]:hover { background: #1a5c5a; }
div[data-testid="stButton"] > button[kind="secondary"] {
    border-radius: 8px; font-size: 0.85rem;
}

/* ---- Tab bar ---- */
button[data-baseweb="tab"] { font-weight: 600; font-size: 0.95rem; }

/* ---- Divider ---- */
hr { border-color: #E4DDD0; margin: 0.75rem 0; }

/* ---- Responsive: stack on narrow screens ---- */
@media (max-width: 768px) {
    .block-container { padding: 1rem; }
    .val-price { font-size: 2rem; }
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Cached loaders — model, metrics, bounds, holdout (never re-computed)
# ---------------------------------------------------------------------------

def _ensure_artifacts():
    """Run the full pipeline if artifacts are missing or pkl cannot be loaded."""
    from src.prepare import load_and_prepare
    from src.model import train as train_model

    if not (PROCESSED / "train.csv").exists():
        load_and_prepare()

    # Validate the pkl — delete and retrain if it's corrupt or version-incompatible
    if MODEL_PATH.exists():
        try:
            joblib.load(MODEL_PATH)
        except Exception:
            MODEL_PATH.unlink(missing_ok=True)
            # Also clear charts so they get rebuilt against the new model
            BUILTIN_CHART.unlink(missing_ok=True)
            PERMUTATION_CHART.unlink(missing_ok=True)

    if not MODEL_PATH.exists():
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        train_model()

    # Feature-importance charts are optional — skip if not present
    if not BUILTIN_CHART.exists() or not PERMUTATION_CHART.exists():
        try:
            from src.interpret import run_interpretation
            run_interpretation()
        except Exception:
            pass  # Non-fatal — charts show a warning in the UI


@st.cache_resource
def load_model():
    _ensure_artifacts()
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_validation_metrics() -> dict:
    reg = load_model()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        metrics = evaluate(reg)
    return metrics


@st.cache_data
def load_holdout_results() -> pd.DataFrame:
    return run_batch_challenge()


@st.cache_data
def get_data_bounds() -> dict:
    _ensure_artifacts()
    df = pd.read_csv(PROCESSED / "train.csv")
    return {
        "age_max": float(df["house_age"].max()),
        "mrt_max": float(df["mrt_distance"].max()),
        "lat_min": float(df["latitude"].min()),
        "lat_max": float(df["latitude"].max()),
        "lon_min": float(df["longitude"].min()),
        "lon_max": float(df["longitude"].max()),
        "lat_med": float(df["latitude"].median()),
        "lon_med": float(df["longitude"].median()),
    }


def build_ui_feature_row(age, mrt, stores, lat, lon) -> pd.DataFrame:
    center_lat, center_lon = get_center()
    row = {
        "house_age": float(age),
        "mrt_distance": float(mrt),
        "log_mrt_distance": float(np.log1p(mrt)),
        "convenience_stores": float(stores),
        "latitude": float(lat),
        "longitude": float(lon),
        "center_distance": float(np.sqrt((lat - center_lat) ** 2 + (lon - center_lon) ** 2)),
        "stores_per_distance": float(stores / (mrt + 1)),
    }
    return pd.DataFrame([row])[FEATURE_COLUMNS]


# ---------------------------------------------------------------------------
# Session state defaults
# ---------------------------------------------------------------------------
reg    = load_model()
bounds = get_data_bounds()
metrics = load_validation_metrics()

_ss = st.session_state
if "map_lat"         not in _ss: _ss.map_lat         = bounds["lat_med"]
if "map_lon"         not in _ss: _ss.map_lon         = bounds["lon_med"]
if "history"         not in _ss: _ss.history         = []
if "last_prediction" not in _ss: _ss.last_prediction = None
if "input_age"       not in _ss: _ss.input_age       = 10.0
if "input_mrt"       not in _ss: _ss.input_mrt       = 500.0
if "input_stores"    not in _ss: _ss.input_stores     = 5

# ---------------------------------------------------------------------------
# App header — native Streamlit (avoids emoji/HTML rendering issues)
# ---------------------------------------------------------------------------
st.markdown('<div class="app-header-bar">', unsafe_allow_html=True)
st.markdown("## 🏢 PropVal KL")
st.caption("AI-powered residential property valuation · Kuala Lumpur Metropolitan Area")
st.markdown('</div>', unsafe_allow_html=True)

tab_predict, tab_interpret, tab_challenge = st.tabs(
    ["🏷️ Predict", "📊 Model Insights", "🎯 Validation Challenge"]
)

# ===========================================================================
# TAB 1 — PREDICT
# ===========================================================================
with tab_predict:

    # 3-column layout: inputs | map | result
    col_inputs, col_map, col_result = st.columns([1, 1.4, 1], gap="medium")

    # ---- LEFT: property inputs ----
    with col_inputs:
        st.markdown('<p class="section-label">Property Details</p>', unsafe_allow_html=True)

        house_age = st.slider(
            "House Age",
            min_value=0.0, max_value=float(bounds["age_max"]) + 5.0,
            value=float(_ss.input_age), step=0.5,
            help="Age of the property in years",
        )
        st.markdown('<p class="tooltip-hint">Years since construction</p>', unsafe_allow_html=True)

        mrt_distance = st.slider(
            "Distance to MRT",
            min_value=30.0, max_value=float(bounds["mrt_max"]) + 200.0,
            value=float(_ss.input_mrt), step=10.0,
            help="Straight-line distance to nearest MRT/LRT station in metres",
        )
        st.markdown('<p class="tooltip-hint">Metres to nearest rail station</p>', unsafe_allow_html=True)

        num_stores = st.slider(
            "Convenience Stores Nearby",
            min_value=0, max_value=10,
            value=int(_ss.input_stores), step=1,
            help="Number of convenience stores within walking distance",
        )
        st.markdown('<p class="tooltip-hint">Stores within ~500 m radius</p>', unsafe_allow_html=True)

        # ---- Advanced: lat/lon under expander ----
        with st.expander("📍 Advanced: Set exact coordinates"):
            st.caption("Or simply click on the map to the right.")
            adv_lat, adv_lon = st.columns(2)
            with adv_lat:
                latitude = st.number_input(
                    "Latitude", format="%.5f", step=0.001,
                    min_value=bounds["lat_min"] - 0.05,
                    max_value=bounds["lat_max"] + 0.05,
                    value=float(_ss.map_lat),
                )
            with adv_lon:
                longitude = st.number_input(
                    "Longitude", format="%.5f", step=0.001,
                    min_value=bounds["lon_min"] - 0.05,
                    max_value=bounds["lon_max"] + 0.05,
                    value=float(_ss.map_lon),
                )
            # Typed coordinates → sync to session state
            if (abs(latitude - _ss.map_lat) > 1e-5 or abs(longitude - _ss.map_lon) > 1e-5):
                _ss.map_lat = latitude
                _ss.map_lon = longitude
                st.rerun()
        # Use session-state coords as the live values
        latitude  = float(_ss.map_lat)
        longitude = float(_ss.map_lon)

        # Persist slider values across reruns
        _ss.input_age    = house_age
        _ss.input_mrt    = mrt_distance
        _ss.input_stores = num_stores

        st.markdown("---")
        btn_col, rst_col = st.columns([3, 1])
        with btn_col:
            predict_clicked = st.button("Predict Price", type="primary", use_container_width=True)
        with rst_col:
            if st.button("Reset", use_container_width=True):
                for k in ["map_lat","map_lon","input_age","input_mrt","input_stores",
                          "history","last_prediction"]:
                    del _ss[k]
                st.rerun()

    # ---- CENTRE: interactive map ----
    with col_map:
        st.markdown('<p class="section-label">Location — click to place pin</p>', unsafe_allow_html=True)

        fmap = folium.Map(
            location=[latitude, longitude],
            zoom_start=13,
            tiles="OpenStreetMap",
            zoom_control=True,
            scrollWheelZoom=True,
            doubleClickZoom=False,
        )
        folium.Marker(
            location=[latitude, longitude],
            tooltip=f"📍 {latitude:.5f}, {longitude:.5f}",
            icon=folium.Icon(color="green", icon="home", prefix="fa"),
        ).add_to(fmap)

        # Plot history pins in terracotta
        for h in _ss.history[-5:]:
            folium.CircleMarker(
                location=[h["lat"], h["lon"]],
                radius=5, color="#D96B43", fill=True, fill_opacity=0.6,
                tooltip=f"MYR {h['price']:.0f}/sqft",
            ).add_to(fmap)

        map_data = st_folium(
            fmap, width="100%", height=520,
            returned_objects=["last_clicked"],
            key="predict_map",
        )

        # Map click → update coordinates
        clicked = (map_data or {}).get("last_clicked")
        if clicked and clicked.get("lat") is not None:
            new_lat = round(float(clicked["lat"]), 5)
            new_lon = round(float(clicked["lng"]), 5)
            if abs(new_lat - _ss.map_lat) > 1e-5 or abs(new_lon - _ss.map_lon) > 1e-5:
                _ss.map_lat = new_lat
                _ss.map_lon = new_lon
                st.rerun()

        st.caption(f"📍 {latitude:.5f}°N, {longitude:.5f}°E  |  Click map to reposition")

    # ---- RIGHT: valuation result ----
    with col_result:
        st.markdown('<p class="section-label">Valuation</p>', unsafe_allow_html=True)

        # Always compute prediction live
        X_ui = build_ui_feature_row(house_age, mrt_distance, num_stores, latitude, longitude)
        predicted_price = float(reg.predict(X_ui)[0])
        r2_val = metrics["r2"]

        # Store for history on button click
        if predict_clicked:
            entry = {
                "age": round(house_age, 1),
                "mrt_m": round(mrt_distance, 0),
                "stores": num_stores,
                "lat": round(latitude, 5),
                "lon": round(longitude, 5),
                "price": round(predicted_price, 2),
            }
            _ss.last_prediction = entry
            # Avoid duplicate consecutive entries
            if not _ss.history or _ss.history[-1] != entry:
                _ss.history.append(entry)

        st.markdown(f"""
        <div class="val-card">
          <div class="val-price">MYR {predicted_price:,.0f}</div>
          <div class="val-unit">per sqft &nbsp;·&nbsp; estimated unit price</div>
          <div class="val-badge">Model R² = {r2_val:.3f}</div>
        </div>
        """, unsafe_allow_html=True)

        # Property summary strip
        st.markdown(f"""
        <div style="background:#F7F3EB;border:1.5px solid #E4DDD0;border-radius:8px;
                    padding:0.75rem 1rem;font-size:0.83rem;line-height:1.9">
          <b>🏠 House Age:</b> {house_age:.1f} yrs<br>
          <b>🚇 MRT Distance:</b> {mrt_distance:.0f} m<br>
          <b>🏪 Convenience Stores:</b> {num_stores}<br>
          <b>📍 Location:</b> {latitude:.4f}°N, {longitude:.4f}°E
        </div>
        """, unsafe_allow_html=True)

        # ---- Prediction history ----
        if _ss.history:
            st.markdown("---")
            st.markdown('<p class="section-label">Recent Estimates</p>', unsafe_allow_html=True)
            hist_df = pd.DataFrame(_ss.history[::-1]).rename(columns={
                "age": "Age (yr)", "mrt_m": "MRT (m)",
                "stores": "Stores", "lat": "Lat", "lon": "Lon",
                "price": "MYR/sqft",
            })
            st.dataframe(
                hist_df[["Age (yr)", "MRT (m)", "Stores", "MYR/sqft"]],
                use_container_width=True,
                hide_index=True,
                height=min(180, 38 + 35 * len(_ss.history)),
            )
            # Simple delta vs previous estimate
            if len(_ss.history) >= 2:
                delta = _ss.history[-1]["price"] - _ss.history[-2]["price"]
                colour = "green" if delta >= 0 else "red"
                arrow  = "▲" if delta >= 0 else "▼"
                st.markdown(
                    f'<p style="font-size:0.8rem;color:{colour};margin-top:-0.3rem">'
                    f'{arrow} {abs(delta):.1f} MYR/sqft vs previous estimate</p>',
                    unsafe_allow_html=True,
                )

# ===========================================================================
# TAB 2 — MODEL INSIGHTS
# ===========================================================================
with tab_interpret:
    st.markdown('<p class="section-label">Model Performance — Validation Set</p>', unsafe_allow_html=True)

    mc1, mc2, mc3, mc4 = st.columns(4)
    with mc1:
        st.metric("R² Score", f"{metrics['r2']:.3f}",
                  help="Coefficient of determination. 1.0 = perfect fit.")
    with mc2:
        st.metric("RMSE", f"MYR {metrics['rmse']:.1f}",
                  help="Root Mean Squared Error — penalises large errors more.")
    with mc3:
        st.metric("MAE", f"MYR {metrics['mae']:.1f}",
                  help="Mean Absolute Error — average prediction error in MYR/sqft.")
    with mc4:
        pct_err = metrics["mae"] / load_holdout_results()["actual"].mean() * 100
        st.metric("MAPE (approx)", f"{pct_err:.1f}%",
                  help="Mean Absolute Percentage Error on holdout mean price.")

    st.divider()

    fi1, fi2 = st.columns(2)
    with fi1:
        st.markdown('<p class="section-label">Built-in Feature Importance</p>', unsafe_allow_html=True)
        st.caption("Mean Decrease in Impurity — fast but can overstate correlated features.")
        if BUILTIN_CHART.exists():
            st.image(str(BUILTIN_CHART), use_container_width=True)
        else:
            st.warning("Run `python -m src.interpret` to generate chart.")
    with fi2:
        st.markdown('<p class="section-label">Permutation Importance (Validation Set)</p>', unsafe_allow_html=True)
        st.caption("Measures actual drop in R² when each feature is shuffled — more reliable.")
        if PERMUTATION_CHART.exists():
            st.image(str(PERMUTATION_CHART), use_container_width=True)
        else:
            st.warning("Run `python -m src.interpret` to generate chart.")

    st.divider()
    st.markdown('<p class="section-label">Feature Descriptions</p>', unsafe_allow_html=True)
    feat_desc = pd.DataFrame({
        "Feature": ["house_age", "mrt_distance", "log_mrt_distance", "convenience_stores",
                    "latitude", "longitude", "center_distance", "stores_per_distance"],
        "Type": ["Raw","Raw","Engineered","Raw","Raw","Raw","Engineered","Engineered"],
        "Description": [
            "Age of the property (years)",
            "Straight-line distance to nearest MRT/LRT (m)",
            "log(1 + mrt_distance) — reduces right skew",
            "Number of convenience stores within ~500 m",
            "WGS-84 latitude coordinate",
            "WGS-84 longitude coordinate",
            "Euclidean distance from training-set median centre",
            "stores / (mrt_distance + 1) — accessibility ratio",
        ],
    })
    st.dataframe(feat_desc, use_container_width=True, hide_index=True)

# ===========================================================================
# TAB 3 — VALIDATION CHALLENGE
# ===========================================================================
with tab_challenge:
    st.markdown('<p class="section-label">Holdout Set — Unseen Properties</p>', unsafe_allow_html=True)
    st.write(
        "These 63 properties were held out during training **and** validation. "
        "Compare the model's predictions against actual sale prices."
    )

    results_df = load_holdout_results()

    # Summary row
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        st.metric("Properties", len(results_df))
    with s2:
        st.metric("Actual Mean", f"MYR {results_df['actual'].mean():.0f}")
    with s3:
        st.metric("Predicted Mean", f"MYR {results_df['predicted'].mean():.0f}")
    with s4:
        st.metric("Mean Abs Error", f"MYR {results_df['abs_error'].mean():.0f}")

    st.divider()

    # Property inspector
    st.markdown('<p class="section-label">Property Inspector</p>', unsafe_allow_html=True)
    row_idx = st.slider("Select holdout property", 0, len(results_df) - 1, 0,
                        help="Scroll through unseen holdout properties")
    picked = results_df.iloc[row_idx]

    ic1, ic2, ic3, ic4 = st.columns(4)
    with ic1:
        st.metric("Actual Price", f"MYR {picked['actual']:.0f}")
    with ic2:
        residual_pct = picked["residual"] / picked["actual"] * 100
        st.metric("Predicted", f"MYR {picked['predicted']:.0f}",
                  delta=f"{picked['residual']:+.0f} ({residual_pct:+.1f}%)",
                  delta_color="normal" if abs(residual_pct) < 15 else "inverse")
    with ic3:
        st.metric("Abs Error", f"MYR {picked['abs_error']:.0f}")
    with ic4:
        st.metric("House Age", f"{picked['house_age']:.1f} yr")

    # Map for picked property using folium
    fmap_hold = folium.Map(location=[picked["latitude"], picked["longitude"]],
                           zoom_start=14, tiles="OpenStreetMap")
    folium.Marker(
        location=[picked["latitude"], picked["longitude"]],
        tooltip=f"Actual: MYR {picked['actual']:.0f} | Predicted: MYR {picked['predicted']:.0f}",
        icon=folium.Icon(color="blue", icon="home", prefix="fa"),
    ).add_to(fmap_hold)
    st_folium(fmap_hold, width="100%", height=360, key="challenge_map",
              returned_objects=[])

    st.divider()
    st.markdown('<p class="section-label">All Holdout Predictions</p>', unsafe_allow_html=True)

    display_df = results_df[[
        "actual", "predicted", "residual", "abs_error",
        "house_age", "mrt_distance", "convenience_stores",
    ]].copy().round(1)
    display_df.columns = [
        "Actual (MYR/sqft)", "Predicted (MYR/sqft)", "Residual", "Abs Error",
        "Age (yr)", "MRT Dist (m)", "Stores",
    ]
    display_df.index.name = "Row"

    # Colour-code abs error column
    st.dataframe(
        display_df.style.background_gradient(
            subset=["Abs Error"], cmap="RdYlGn_r", vmin=0, vmax=200
        ),
        use_container_width=True,
        height=380,
    )

    st.caption("Green = low error, Red = high error. Data: Kuala Lumpur metropolitan area.")
