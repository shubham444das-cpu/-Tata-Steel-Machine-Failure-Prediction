"""
Train the final Tata Steel machine-failure model (tuned XGBoost) and save it
to models/tata_steel_failure_xgb_model.pkl so that `streamlit run app.py` works.

This script reproduces the preprocessing used in the notebook:
  rename columns -> drop ids -> one-hot Type -> engineered features ->
  drop leakage columns -> log1p on skewed columns -> stratified 80/20 split ->
  StandardScaler -> XGBoost + RandomizedSearchCV (ROC-AUC).

Usage:
    python train_model.py            # full search (20 iterations x 5-fold CV)
    python train_model.py --quick    # fast search (6 iterations x 3-fold CV)
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, classification_report,
                             roc_auc_score)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     train_test_split)
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
MODEL_FILE = MODEL_DIR / "tata_steel_failure_xgb_model.pkl"

RENAME = {
    "Air temperature [K]": "air_temperature",
    "Process temperature [K]": "process_temperature",
    "Rotational speed [rpm]": "rotational_speed",
    "Torque [Nm]": "torque",
    "Tool wear [min]": "tool_wear",
    "Machine failure": "machine_failure",
}
LEAKAGE_COLS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
SKEWED_COLS = ["rotational_speed", "power", "torque_per_speed"]
NUMERIC_FEATURES = [
    "air_temperature", "process_temperature", "rotational_speed", "torque",
    "tool_wear", "power", "temp_diff", "wear_torque", "torque_per_speed",
]


def engineer_features(df):
    df = df.copy()
    df["power"] = df["torque"] * df["rotational_speed"]
    df["temp_diff"] = df["process_temperature"] - df["air_temperature"]
    df["wear_torque"] = df["tool_wear"] * df["torque"]
    df["torque_per_speed"] = df["torque"] / df["rotational_speed"]
    return df


def fit_artifacts(raw_df, quick: bool = False, verbose: int = 2):
    """Train on a raw train.csv-style DataFrame and return the artifact dict."""
    df = raw_df.rename(columns=RENAME)
    df = df.drop(columns=[c for c in ["id", "Product ID"] if c in df.columns])

    # One-hot encode Type (L / M / H) with H as the dropped reference level
    df["Type_L"] = (df["Type"] == "L").astype(int)
    df["Type_M"] = (df["Type"] == "M").astype(int)
    df = df.drop(columns=["Type"])

    df = engineer_features(df).drop(columns=LEAKAGE_COLS, errors="ignore")
    for col in SKEWED_COLS:
        df[col] = np.log1p(df[col])

    X = df.drop(columns=["machine_failure"])
    y = df["machine_failure"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    scaler = StandardScaler()
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[NUMERIC_FEATURES] = scaler.fit_transform(X_train[NUMERIC_FEATURES])
    X_test[NUMERIC_FEATURES] = scaler.transform(X_test[NUMERIC_FEATURES])

    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    n_iter, n_splits = (6, 3) if quick else (20, 5)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    param_dist = {
        "n_estimators": [200, 300, 400],
        "max_depth": [3, 4, 5, 6, 8],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "subsample": [0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    }
    search = RandomizedSearchCV(
        XGBClassifier(scale_pos_weight=scale_pos_weight, eval_metric="logloss",
                      random_state=42, n_jobs=-1),
        param_distributions=param_dist, n_iter=n_iter, scoring="roc_auc",
        cv=cv, random_state=42, n_jobs=1, verbose=verbose,
    )
    print(f"Training XGBoost ({n_iter} iterations x {n_splits}-fold CV)...")
    search.fit(X_train, y_train)
    best = search.best_estimator_
    print("Best params:", search.best_params_)
    print("Best CV ROC-AUC:", round(search.best_score_, 4))

    proba = best.predict_proba(X_test)[:, 1]
    pred = best.predict(X_test)
    print(classification_report(y_test, pred, digits=3))
    print("Test ROC-AUC:", round(roc_auc_score(y_test, proba), 4))
    print("Test PR-AUC :", round(average_precision_score(y_test, proba), 4))

    return {
        "model": best,
        "scaler": scaler,
        "numeric_features": NUMERIC_FEATURES,
        "log_transform_cols": SKEWED_COLS,
        "feature_columns": list(X_train.columns),
    }


def main(quick: bool):
    train_path = DATA_DIR / "train.csv"
    if not train_path.exists():
        raise SystemExit(f"Could not find {train_path}. Put train.csv (and test.csv) in the data/ folder.")
    artifacts = fit_artifacts(pd.read_csv(train_path), quick)
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(artifacts, MODEL_FILE)
    print("Model artifact saved to:", MODEL_FILE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="faster, smaller hyperparameter search")
    main(parser.parse_args().quick)
