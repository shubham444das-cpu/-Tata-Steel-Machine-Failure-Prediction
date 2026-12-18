"""Tata Steel Machine Failure Prediction - Streamlit front-end.

Run locally:      streamlit run app.py
Deploy:           push this repo to GitHub -> Streamlit Community Cloud -> main file = app.py

The model artifact (model/tata_steel_failure_xgb_model.pkl) is created by the
notebook (Section 8 - "Save the File") and must be committed to the repo.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Machine Failure Prediction", page_icon="⚙️", layout="centered")

# --- Locate the model relative to this file (works locally and on Streamlit Cloud) ---
BASE_DIR = Path(__file__).resolve().parent
MODEL_FILENAME = "tata_steel_failure_xgb_model.pkl"
MODEL_CANDIDATES = [BASE_DIR / "model" / MODEL_FILENAME, BASE_DIR / MODEL_FILENAME]


@st.cache_resource(show_spinner="Loading model...")
def load_model_artifacts():
    """Load the saved artifact dict (model, scaler, column lists). Returns None if missing."""
    for path in MODEL_CANDIDATES:
        if path.exists():
            return joblib.load(path)
    return None


artifacts = load_model_artifacts()
if artifacts is None:
    st.error(
        f"Model file `{MODEL_FILENAME}` not found.\n\n"
        "Run the notebook through the 'Save the File' cell (Section 8) and place the "
        f"resulting file at `model/{MODEL_FILENAME}` next to `app.py`."
    )
    st.stop()

loaded_model = artifacts["model"]
loaded_scaler = artifacts["scaler"]
loaded_numeric_features = artifacts["numeric_features"]
loaded_log_transform_cols = artifacts["log_transform_cols"]
loaded_feature_columns = artifacts["feature_columns"]


# --- Feature engineering (must match the notebook exactly) ---
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["power"] = df["torque"] * df["rotational_speed"]
    df["temp_diff"] = df["process_temperature"] - df["air_temperature"]
    df["wear_torque"] = df["tool_wear"] * df["torque"]
    df["torque_per_speed"] = df["torque"] / df["rotational_speed"]
    return df


def predict(raw: pd.DataFrame):
    """Apply the same pipeline as training: engineer -> log1p -> scale -> predict."""
    X = engineer_features(raw)
    for col in loaded_log_transform_cols:
        if col in X.columns:
            X[col] = np.log1p(X[col])
    X[loaded_numeric_features] = loaded_scaler.transform(X[loaded_numeric_features])
    X = X[loaded_feature_columns]  # same column order as training
    label = int(loaded_model.predict(X)[0])
    proba = float(loaded_model.predict_proba(X)[:, 1][0])
    return label, proba


# --- UI ---
st.title("⚙️ Tata Steel Machine Failure Prediction")
st.markdown(
    "Enter the machine's current sensor readings below and click **Predict** "
    "to estimate the probability of a machine failure."
)

with st.sidebar:
    st.header("About")
    st.write(
        "This app uses a tuned **XGBoost** classifier trained on the Tata "
        "Steel predictive-maintenance dataset to flag machines at risk of "
        "failure from live sensor readings."
    )
    st.caption(f"Model artifact: `{MODEL_FILENAME}`")

with st.form("prediction_form"):
    st.subheader("Sensor Readings")
    col1, col2 = st.columns(2)

    with col1:
        air_temperature = st.number_input("Air Temperature [K]", min_value=290.0, max_value=310.0, value=300.0, step=0.1)
        process_temperature = st.number_input("Process Temperature [K]", min_value=300.0, max_value=320.0, value=310.0, step=0.1)
        rotational_speed = st.number_input("Rotational Speed [rpm]", min_value=1000, max_value=3000, value=1500, step=10)

    with col2:
        torque = st.number_input("Torque [Nm]", min_value=0.0, max_value=100.0, value=40.0, step=0.1)
        tool_wear = st.number_input("Tool Wear [min]", min_value=0, max_value=300, value=100, step=1)
        machine_type = st.selectbox("Machine Type", ["L", "M", "H"])

    submitted = st.form_submit_button("Predict Machine Failure", use_container_width=True)

if submitted:
    input_data = pd.DataFrame(
        {
            "air_temperature": [float(air_temperature)],
            "process_temperature": [float(process_temperature)],
            "rotational_speed": [float(rotational_speed)],
            "torque": [float(torque)],
            "tool_wear": [float(tool_wear)],
            # 'H' is the dropped baseline level (drop_first=True in training)
            "Type_L": [1 if machine_type == "L" else 0],
            "Type_M": [1 if machine_type == "M" else 0],
        }
    )

    try:
        label, proba = predict(input_data)
    except Exception as exc:  # e.g. sklearn/xgboost version mismatch with the saved pickle
        st.error(f"Prediction failed: {exc}")
        st.info(
            "If this mentions a version or attribute error, install the same "
            "scikit-learn / xgboost versions that were used to train the model "
            "(see requirements.txt)."
        )
        st.stop()

    st.subheader("Prediction Result")
    if label == 1:
        st.error(f"⚠️ Machine is **predicted to FAIL** (failure probability: {proba:.2%})")
        st.warning("Immediate inspection / maintenance action recommended.")
    else:
        st.success(f"✅ Machine is **predicted to be NORMAL** (failure probability: {proba:.2%})")
        st.info("No immediate failure detected.")

    st.progress(min(max(proba, 0.0), 1.0))
