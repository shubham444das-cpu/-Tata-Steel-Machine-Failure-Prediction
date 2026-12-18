"""Rebuild the model artifact from data/train.csv (same pipeline as the notebook).

Usage:
    python train_model.py            # full tuning (RandomizedSearchCV, 20 iters x 5 folds)
    python train_model.py --fast     # skip tuning, use the notebook's baseline XGBoost params
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, recall_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).parent
TRAIN_CSV = ROOT / "data" / "train.csv"
OUT = ROOT / "models" / "tata_steel_failure_xgb_model.pkl"

RENAME = {
    "Air temperature [K]": "air_temperature",
    "Process temperature [K]": "process_temperature",
    "Rotational speed [rpm]": "rotational_speed",
    "Torque [Nm]": "torque",
    "Tool wear [min]": "tool_wear",
    "Machine failure": "machine_failure",
}
LEAKAGE = ["TWF", "HDF", "PWF", "OSF", "RNF"]
SKEWED = ["rotational_speed", "power", "torque_per_speed"]
NUMERIC = ["air_temperature", "process_temperature", "rotational_speed", "torque",
           "tool_wear", "power", "temp_diff", "wear_torque", "torque_per_speed"]


def engineer_features(df):
    df = df.copy()
    df["power"] = df["torque"] * df["rotational_speed"]
    df["temp_diff"] = df["process_temperature"] - df["air_temperature"]
    df["wear_torque"] = df["tool_wear"] * df["torque"]
    df["torque_per_speed"] = df["torque"] / df["rotational_speed"]
    return df


def build_artifacts(fast: bool = True, csv_path=None):
    """Train on the given CSV (default data/train.csv) and return the artifact dict."""
    csv_path = Path(csv_path) if csv_path else TRAIN_CSV
    if not csv_path.exists():
        raise FileNotFoundError(f"Put the Kaggle train.csv at {csv_path}")

    df = pd.read_csv(csv_path).rename(columns=RENAME).drop(columns=["id", "Product ID"])
    df = pd.get_dummies(df, columns=["Type"], prefix="Type", drop_first=True)
    for c in ["Type_L", "Type_M"]:
        if c not in df.columns:
            df[c] = 0
    df[["Type_L", "Type_M"]] = df[["Type_L", "Type_M"]].astype(int)

    df = engineer_features(df).drop(columns=LEAKAGE)
    for c in SKEWED:
        df[c] = np.log1p(df[c])

    X, y = df.drop(columns=["machine_failure"]), df["machine_failure"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    X_train, X_test = X_train.copy(), X_test.copy()

    scaler = StandardScaler()
    X_train[NUMERIC] = scaler.fit_transform(X_train[NUMERIC])
    X_test[NUMERIC] = scaler.transform(X_test[NUMERIC])

    spw = (y_train == 0).sum() / (y_train == 1).sum()

    if fast:
        model = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                              scale_pos_weight=spw, eval_metric="logloss",
                              random_state=42, n_jobs=-1).fit(X_train, y_train)
    else:
        search = RandomizedSearchCV(
            XGBClassifier(scale_pos_weight=spw, eval_metric="logloss", random_state=42, n_jobs=-1),
            param_distributions={
                "n_estimators": [200, 300, 400],
                "max_depth": [3, 4, 5, 6, 8],
                "learning_rate": [0.01, 0.05, 0.1, 0.2],
                "subsample": [0.7, 0.8, 0.9, 1.0],
                "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
            },
            n_iter=20, scoring="roc_auc", random_state=42, n_jobs=-1,
            cv=StratifiedKFold(5, shuffle=True, random_state=42),
        ).fit(X_train, y_train)
        print("Best params:", search.best_params_)
        model = search.best_estimator_

    proba = model.predict_proba(X_test)[:, 1]
    print(f"ROC-AUC {roc_auc_score(y_test, proba):.4f} | "
          f"PR-AUC {average_precision_score(y_test, proba):.4f} | "
          f"Recall {recall_score(y_test, proba >= 0.5):.4f}")

    return {
        "model": model,
        "scaler": scaler,
        "numeric_features": NUMERIC,
        "log_transform_cols": SKEWED,
        "feature_columns": list(X_train.columns),
    }


def main(fast: bool):
    artifacts = build_artifacts(fast)
    OUT.parent.mkdir(exist_ok=True)
    joblib.dump(artifacts, OUT)
    print("Saved:", OUT)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fast", action="store_true")
    main(p.parse_args().fast)
