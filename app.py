"""Tata Steel Machine Failure Prediction - Streamlit front end.

Run locally:   streamlit run app.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Machine Failure Prediction", page_icon="⚙️", layout="centered")

# Model path is relative to this file, so it works locally, on GitHub Codespaces
# and on Streamlit Community Cloud (no Google Drive / Colab paths).
MODEL_PATH = Path(__file__).parent / "models" / "tata_steel_failure_xgb_model.pkl"


TRAIN_CSV = Path(__file__).parent / "data" / "train.csv"


@st.cache_resource(show_spinner="Training model from data/train.csv (first run only)...")
def load_artifacts(path: Path):
    """Load the saved model; if it's missing but data/train.csv exists, train it once."""
    if path.exists():
        return joblib.load(path)
    if TRAIN_CSV.exists():
        from train_model import build_artifacts
        artifacts = build_artifacts(fast=True)
        try:
            path.parent.mkdir(exist_ok=True)
            joblib.dump(artifacts, path)
        except OSError:
            pass
        return artifacts
    return None


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Must exactly mirror the feature engineering used during training."""
    df = df.copy()
    df["power"] = df["torque"] * df["rotational_speed"]
    df["temp_diff"] = df["process_temperature"] - df["air_temperature"]
    df["wear_torque"] = df["tool_wear"] * df["torque"]
    df["torque_per_speed"] = df["torque"] / df["rotational_speed"]
    return df


artifacts = load_artifacts(MODEL_PATH)
if artifacts is None:
    st.error(
        "No model found. Upload **one** of these to your GitHub repo:\n\n"
        "- `models/tata_steel_failure_xgb_model.pkl`, or\n"
        "- `data/train.csv` (the app will train the model automatically on first run)"
    )
    st.stop()
model = artifacts["model"]
scaler = artifacts["scaler"]
numeric_features = artifacts["numeric_features"]
log_cols = artifacts["log_transform_cols"]
feature_columns = artifacts["feature_columns"]

st.title("⚙️ Tata Steel Machine Failure Prediction")
st.markdown(
    "Enter the machine's current sensor readings and click **Predict** "
    "to estimate the probability of a machine failure."
)

with st.sidebar:
    st.header("About")
    st.write(
        "A tuned **XGBoost** classifier trained on the Tata Steel predictive-maintenance "
        "dataset flags machines at risk of failure from live sensor readings."
    )
    threshold = st.slider(
        "Decision threshold",
        0.05, 0.95, 0.50, 0.05,
        help="Lower = catch more failures (higher recall) but more false alarms.",
    )
    st.caption("Model artifact: `models/tata_steel_failure_xgb_model.pkl`")

with st.form("prediction_form"):
    st.subheader("Sensor Readings")
    c1, c2 = st.columns(2)
    with c1:
        air_temperature = st.number_input("Air Temperature [K]", 290.0, 310.0, 300.0, 0.1)
        process_temperature = st.number_input("Process Temperature [K]", 300.0, 320.0, 310.0, 0.1)
        rotational_speed = st.number_input("Rotational Speed [rpm]", 1000, 3000, 1500, 10)
    with c2:
        torque = st.number_input("Torque [Nm]", 0.0, 100.0, 40.0, 0.1)
        tool_wear = st.number_input("Tool Wear [min]", 0, 300, 100, 1)
        machine_type = st.selectbox("Machine Type", ["L", "M", "H"])
    submitted = st.form_submit_button("Predict Machine Failure", use_container_width=True)

if submitted:
    raw = pd.DataFrame({
        "air_temperature": [air_temperature],
        "process_temperature": [process_temperature],
        "rotational_speed": [float(rotational_speed)],
        "torque": [torque],
        "tool_wear": [float(tool_wear)],
        "Type_L": [int(machine_type == "L")],
        "Type_M": [int(machine_type == "M")],
    })

    X = engineer_features(raw)
    for col in log_cols:
        X[col] = np.log1p(X[col])
    X[numeric_features] = scaler.transform(X[numeric_features])
    X = X[feature_columns]

    proba = float(model.predict_proba(X)[:, 1][0])

    st.subheader("Prediction Result")
    if proba >= threshold:
        st.error(f"⚠️ Machine is **predicted to FAIL** (failure probability: {proba:.2%})")
        st.warning("Immediate inspection / maintenance action recommended.")
    else:
        st.success(f"✅ Machine is **predicted to be NORMAL** (failure probability: {proba:.2%})")
        st.info("No immediate failure detected.")
    st.progress(min(max(proba, 0.0), 1.0))

    if process_temperature <= air_temperature:
        st.caption("Note: process temperature is not above air temperature, which is unusual for this machine.")
