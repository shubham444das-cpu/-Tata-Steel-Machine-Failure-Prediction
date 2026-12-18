import io
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ----------------------------------------------------------------------------
# Page config
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Tata Steel | Machine Failure Prediction",
    page_icon="⚙️",
    layout="wide",
)

# ----------------------------------------------------------------------------
# Model location: MODEL_PATH env var -> ./models/ -> same folder as app.py
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_FILE = "tata_steel_failure_xgb_model.pkl"
CANDIDATE_PATHS = [
    os.environ.get("MODEL_PATH"),
    BASE_DIR / "models" / MODEL_FILE,
    BASE_DIR / MODEL_FILE,
]

# Raw column names used in the original train/test CSV  ->  names used in the notebook
RAW_RENAME = {
    "Air temperature [K]": "air_temperature",
    "Process temperature [K]": "process_temperature",
    "Rotational speed [rpm]": "rotational_speed",
    "Torque [Nm]": "torque",
    "Tool wear [min]": "tool_wear",
}
RAW_FEATURES = list(RAW_RENAME.values()) + ["Type"]


# ----------------------------------------------------------------------------
# Artifact loading
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model...")
def load_from_path(path):
    return joblib.load(path)


@st.cache_resource(show_spinner="Loading uploaded model...")
def load_from_bytes(raw_bytes):
    return joblib.load(io.BytesIO(raw_bytes))


def get_artifacts():
    """Use an uploaded .pkl if given, otherwise search the default locations."""
    uploaded = st.sidebar.file_uploader(
        "Model artifact (.pkl) - optional", type=["pkl", "joblib"],
        help="Only needed if the app can't find the model automatically.",
    )
    if uploaded is not None:
        return load_from_bytes(uploaded.getvalue()), "uploaded file"

    for p in CANDIDATE_PATHS:
        if p and os.path.exists(p):
            return load_from_path(str(p)), str(p)

    return build_model_interactively()


@st.cache_resource(show_spinner="Training model (about a minute)...")
def train_cached(csv_bytes, quick):
    from train_model import fit_artifacts
    if csv_bytes is None:
        from demo_data import make_demo_data
        df = make_demo_data()
    else:
        df = pd.read_csv(io.BytesIO(csv_bytes))
    return fit_artifacts(df, quick=quick, verbose=0)


def build_model_interactively():
    """No saved model found: train one from data/train.csv, an uploaded
    train.csv, or (for a demo only) synthetic data."""
    data_csv = BASE_DIR / "data" / "train.csv"
    st.title("⚙️ Tata Steel Machine Failure Prediction")
    st.warning(f"No trained model (`{MODEL_FILE}`) found yet - let's create one.")

    def save(art):
        (BASE_DIR / "models").mkdir(exist_ok=True)
        joblib.dump(art, BASE_DIR / "models" / MODEL_FILE)

    if data_csv.exists():
        st.info(f"Found `{data_csv.relative_to(BASE_DIR)}`.")
        if st.button("Train model from data/train.csv", type="primary"):
            art = train_cached(data_csv.read_bytes(), True)
            save(art)
            st.rerun()
    up = st.file_uploader("Or upload the real train.csv", type=["csv"], key="train_csv")
    if up is not None and st.button("Train model from uploaded CSV", type="primary"):
        art = train_cached(up.getvalue(), True)
        save(art)
        st.rerun()
    st.divider()
    st.caption("No dataset available? Build a **demo** model on synthetic data "
               "(for trying the UI only - predictions are NOT from real Tata Steel data).")
    if st.button("Use demo model (synthetic data)"):
        art = train_cached(None, True)
        art["demo"] = True
        save(art)
        st.rerun()
    st.stop()


artifacts, model_source = get_artifacts()
model = artifacts["model"]
scaler = artifacts["scaler"]
numeric_features = artifacts["numeric_features"]
log_cols = artifacts["log_transform_cols"]
feature_columns = artifacts["feature_columns"]


# ----------------------------------------------------------------------------
# Preprocessing (must mirror the training pipeline exactly)
# ----------------------------------------------------------------------------
def engineer_features(df):
    df = df.copy()
    df["power"] = df["torque"] * df["rotational_speed"]
    df["temp_diff"] = df["process_temperature"] - df["air_temperature"]
    df["wear_torque"] = df["tool_wear"] * df["torque"]
    df["torque_per_speed"] = df["torque"] / df["rotational_speed"]
    return df


def preprocess(raw):
    """raw: DataFrame with air_temperature ... tool_wear + Type (L/M/H)."""
    df = raw.copy()
    df["Type_L"] = (df["Type"] == "L").astype(int)
    df["Type_M"] = (df["Type"] == "M").astype(int)
    df = df.drop(columns=["Type"])
    df = engineer_features(df)
    for c in log_cols:                      # log1p on skewed columns
        df[c] = np.log1p(df[c])
    df[numeric_features] = scaler.transform(df[numeric_features])
    return df[feature_columns]


def predict_proba(raw):
    return model.predict_proba(preprocess(raw))[:, 1]


# ----------------------------------------------------------------------------
# Helpers: engineering rules of thumb, gauge, risk label
# ----------------------------------------------------------------------------
def rule_checks(air, proc, rpm, torque, wear, mtype):
    """Heuristic failure-mode indicators (from the original AI4I 2020 dataset
    documentation). They are only a sanity check - the ML model makes the call."""
    temp_diff = proc - air
    power_w = torque * rpm * 2 * np.pi / 60
    osf_limit = {"L": 11000, "M": 12000, "H": 13000}[mtype]
    return [
        ("Heat dissipation (HDF)", temp_diff < 8.6 and rpm < 1380,
         f"Temp. difference {temp_diff:.1f} K and speed {rpm:.0f} rpm "
         "(risk when difference < 8.6 K and speed < 1380 rpm)"),
        ("Power (PWF)", power_w < 3500 or power_w > 9000,
         f"Mechanical power {power_w:,.0f} W (safe band 3,500 - 9,000 W)"),
        ("Overstrain (OSF)", wear * torque > osf_limit,
         f"Tool wear x torque = {wear * torque:,.0f} (limit for type {mtype}: {osf_limit:,})"),
        ("Tool wear (TWF)", 200 <= wear <= 240,
         f"Tool wear {wear:.0f} min (replacement window 200 - 240 min)"),
    ]


def risk_label(p, thr):
    if p >= thr:
        return "HIGH", "#E63946"
    if p >= thr / 2:
        return "MEDIUM", "#F4A261"
    return "LOW", "#2A9D8F"


def gauge(p, thr):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=p * 100,
        number={"suffix": "%", "valueformat": ".2f"},
        title={"text": "Failure probability"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#264653"},
            "steps": [
                {"range": [0, thr * 50], "color": "#C7F0DB"},
                {"range": [thr * 50, thr * 100], "color": "#FFE8C2"},
                {"range": [thr * 100, 100], "color": "#F9C6C9"},
            ],
            "threshold": {"line": {"color": "#E63946", "width": 4},
                          "thickness": 0.8, "value": thr * 100},
        },
    ))
    fig.update_layout(height=300, margin=dict(l=20, r=20, t=60, b=10))
    return fig


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    threshold = st.slider(
        "Decision threshold", 0.05, 0.95, 0.50, 0.05,
        help="Probability above which a machine is flagged as 'will fail'. "
             "Lower it to catch more failures (higher recall, more false alarms).",
    )
    st.divider()
    st.header("About")
    st.write(
        "Tuned **XGBoost** classifier trained on the Tata Steel predictive-"
        "maintenance dataset. It flags machines at risk of failure from live "
        "sensor readings."
    )
    st.caption(f"Model loaded from: `{model_source}`")
    if artifacts.get("demo"):
        st.warning("DEMO model trained on synthetic data - not real Tata Steel results. "
                   "Delete `models/` and train on the real train.csv for real use.")


# ----------------------------------------------------------------------------
# Main UI
# ----------------------------------------------------------------------------
st.title("⚙️ Tata Steel Machine Failure Prediction")
st.caption("Enter sensor readings for one machine, or upload a CSV to score many at once.")

tab_single, tab_batch, tab_insights = st.tabs(
    ["🔧 Single Prediction", "📁 Batch Prediction", "📊 Model Insights"]
)

# ============================== SINGLE ======================================
with tab_single:
    PRESETS = {
        "Typical normal operation": dict(air=300.0, proc=310.0, rpm=1500, torque=40.0, wear=100, mtype="L"),
        "High stress (overstrain)": dict(air=300.0, proc=310.5, rpm=1350, torque=65.0, wear=210, mtype="L"),
        "Poor heat dissipation":    dict(air=302.0, proc=309.8, rpm=1300, torque=45.0, wear=60, mtype="M"),
        "Custom": None,
    }
    preset_name = st.selectbox("Quick-start preset", list(PRESETS.keys()), index=0)
    d = PRESETS[preset_name] or dict(air=300.0, proc=310.0, rpm=1500, torque=40.0, wear=100, mtype="L")

    with st.form(f"prediction_form_{preset_name}"):
        st.subheader("Sensor readings")
        c1, c2 = st.columns(2)
        with c1:
            air = st.number_input("Air Temperature [K]", 290.0, 310.0, float(d["air"]), 0.1)
            proc = st.number_input("Process Temperature [K]", 300.0, 320.0, float(d["proc"]), 0.1)
            rpm = st.number_input("Rotational Speed [rpm]", 500, 3500, int(d["rpm"]), 10)
        with c2:
            torque = st.number_input("Torque [Nm]", 0.0, 100.0, float(d["torque"]), 0.1)
            wear = st.number_input("Tool Wear [min]", 0, 300, int(d["wear"]), 1)
            mtype = st.selectbox("Machine Type (quality)", ["L", "M", "H"],
                                 index=["L", "M", "H"].index(d["mtype"]))
        submitted = st.form_submit_button("Predict Machine Failure", width="stretch")

    if submitted:
        if proc <= air:
            st.warning("Process temperature is not higher than air temperature - "
                       "please double-check the readings.")
        raw = pd.DataFrame([{
            "air_temperature": air, "process_temperature": proc,
            "rotational_speed": rpm, "torque": torque,
            "tool_wear": wear, "Type": mtype,
        }])
        try:
            prob = float(predict_proba(raw)[0])
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.stop()

        level, color = risk_label(prob, threshold)
        will_fail = prob >= threshold

        st.subheader("Prediction result")
        left, right = st.columns([1, 1])
        with left:
            st.plotly_chart(gauge(prob, threshold), width="stretch")
        with right:
            st.markdown(
                f"<div style='padding:14px;border-radius:10px;background:{color}22;"
                f"border-left:6px solid {color}'>"
                f"<h3 style='margin:0;color:{color}'>Risk level: {level}</h3></div>",
                unsafe_allow_html=True,
            )
            st.write("")
            if will_fail:
                st.error(f"⚠️ Machine is **predicted to FAIL** ({prob:.2%} probability)")
                st.warning("Immediate inspection / maintenance action recommended.")
            else:
                st.success(f"✅ Machine is **predicted to be NORMAL** ({prob:.2%} probability)")
                st.info("No immediate failure detected.")
            m1, m2 = st.columns(2)
            m1.metric("Failure probability", f"{prob:.2%}")
            m2.metric("Threshold used", f"{threshold:.0%}")

        with st.expander("Engineered features used by the model"):
            eng = engineer_features(raw.drop(columns=["Type"])).T
            eng.columns = ["value"]
            st.dataframe(eng.style.format("{:.3f}"), width="stretch")

        with st.expander("Physical failure-mode indicators (rule-of-thumb check)", expanded=True):
            st.caption("Heuristics from the original AI4I 2020 dataset documentation - "
                       "a quick sanity check alongside the ML prediction.")
            for name, hit, detail in rule_checks(air, proc, rpm, torque, wear, mtype):
                st.markdown(f"{'🔴' if hit else '🟢'} **{name}** - {detail}")

# ============================== BATCH =======================================
with tab_batch:
    st.subheader("Score many machines from a CSV")
    st.write(
        "Required columns (either style works): "
        "`Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, "
        "`Torque [Nm]`, `Tool wear [min]`, `Type`. An `id` column is kept if present."
    )

    template = pd.DataFrame({
        "id": [1, 2],
        "Type": ["L", "M"],
        "Air temperature [K]": [300.0, 301.5],
        "Process temperature [K]": [310.0, 311.2],
        "Rotational speed [rpm]": [1500, 1350],
        "Torque [Nm]": [40.0, 62.0],
        "Tool wear [min]": [100, 215],
    })
    st.download_button("Download CSV template", template.to_csv(index=False).encode(),
                       "template.csv", "text/csv")

    csv_file = st.file_uploader("Upload CSV", type=["csv"], key="batch_csv")
    if csv_file is not None:
        try:
            data = pd.read_csv(csv_file)
            data = data.rename(columns=RAW_RENAME)
            missing = [c for c in RAW_FEATURES if c not in data.columns]
            if missing:
                st.error(f"Missing required column(s): {missing}")
                st.stop()

            data["Type"] = data["Type"].astype(str).str.strip().str.upper()
            num_cols = list(RAW_RENAME.values())
            data[num_cols] = data[num_cols].apply(pd.to_numeric, errors="coerce")
            valid = (
                data[num_cols].notna().all(axis=1)
                & data["Type"].isin(["L", "M", "H"])
                & (data["rotational_speed"] > 0)
            )
            n_bad = int((~valid).sum())
            if n_bad:
                st.warning(f"{n_bad} invalid row(s) were skipped "
                           "(missing/non-numeric values, rpm <= 0, or Type not in L/M/H).")
            good = data[valid].copy()
            if good.empty:
                st.error("No valid rows to score.")
                st.stop()

            good["failure_probability"] = predict_proba(good[RAW_FEATURES])
            good["predicted_failure"] = (good["failure_probability"] >= threshold).astype(int)
            good["risk_level"] = good["failure_probability"].apply(
                lambda p: risk_label(p, threshold)[0])

            k1, k2, k3 = st.columns(3)
            k1.metric("Rows scored", f"{len(good):,}")
            k2.metric("Predicted failures", f"{int(good['predicted_failure'].sum()):,}")
            k3.metric("Predicted failure rate", f"{good['predicted_failure'].mean():.2%}")

            fig = go.Figure(go.Histogram(x=good["failure_probability"], nbinsx=40,
                                         marker_color="#2A9D8F"))
            fig.add_vline(x=threshold, line_color="#E63946", line_dash="dash",
                          annotation_text="threshold")
            fig.update_layout(title="Distribution of failure probabilities",
                              xaxis_title="Failure probability", yaxis_title="Machines",
                              template="plotly_white", height=350)
            st.plotly_chart(fig, width="stretch")

            st.write("**Highest-risk machines**")
            st.dataframe(good.sort_values("failure_probability", ascending=False).head(50),
                         width="stretch")
            st.download_button("Download all predictions (CSV)",
                               good.to_csv(index=False).encode(),
                               "predictions.csv", "text/csv")
        except Exception as e:
            st.error(f"Could not process the file: {e}")

# ============================== INSIGHTS ====================================
with tab_insights:
    st.subheader("What drives the model's predictions?")
    try:
        imp = pd.Series(model.feature_importances_, index=feature_columns).sort_values()
        fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h",
                               marker_color="#2A9D8F"))
        fig.update_layout(title="XGBoost feature importance", xaxis_title="Importance",
                          template="plotly_white", height=450)
        st.plotly_chart(fig, width="stretch")
    except Exception:
        st.info("Feature importance is not available for this model.")

    st.markdown(
        "**Reading the results**\n"
        "- A *missed* failure costs unplanned downtime; a *false alarm* costs only an inspection - "
        "so lowering the threshold in the sidebar is often the safer choice.\n"
        "- Only ~1.6% of the training rows were failures, so probabilities are "
        "naturally small for most machines.\n"
        "- Torque, tool wear and their interaction (`wear_torque`) are among the strongest drivers."
    )
