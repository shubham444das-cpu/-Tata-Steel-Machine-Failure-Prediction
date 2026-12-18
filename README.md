# Tata Steel Machine Failure Prediction

Streamlit app that predicts machine failure from sensor readings using a tuned XGBoost model.

## Repo layout
```
app.py
requirements.txt
model/tata_steel_failure_xgb_model.pkl   <- created by the notebook
03Tata_Steel_Machine_Failure_Prediction_with_streamlit.ipynb
data/train.csv, data/test.csv            <- only for the notebook (don't commit if large)
```

## 1. Create the model file (once)
Open the notebook and run all cells (locally with `data/train.csv` + `data/test.csv`, or in Colab).
The "Save the File" cell writes `model/tata_steel_failure_xgb_model.pkl` and prints the
scikit-learn / xgboost versions - copy them into `requirements.txt`.

## 2. Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## 3. Deploy from GitHub
1. Push `app.py`, `requirements.txt` and `model/*.pkl` to GitHub.
2. https://share.streamlit.io -> New app -> select repo -> Main file path: `app.py` -> Deploy.
