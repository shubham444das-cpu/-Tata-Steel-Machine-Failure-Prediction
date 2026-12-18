# ⚙️ Tata Steel Machine Failure Prediction

Streamlit app that predicts machine failure from sensor readings using a tuned XGBoost model.

## Project structure
```
.
├── app.py                # Streamlit front end
├── train_model.py        # Rebuilds the model artifact from data/train.csv
├── requirements.txt
├── models/
│   └── tata_steel_failure_xgb_model.pkl   # model artifact (commit this)
└── data/                 # put train.csv here only if you retrain (git-ignored)
```

## Run locally
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Getting the model file
**Option A – from your Colab run:** download `tata_steel_failure_xgb_model.pkl` from Google Drive
and place it in `models/`.

**Option B – retrain here:** put the Kaggle `train.csv` in `data/`, then
```bash
python train_model.py --fast   # quick
python train_model.py          # full hyperparameter search (slow)
```
> Pickles depend on library versions. If you see version/unpickle errors, use Option B so the
> model is built with the same `scikit-learn` / `xgboost` versions as `requirements.txt`.

## Run it from GitHub
- **Streamlit Community Cloud (public URL):** push to GitHub → https://share.streamlit.io →
  *New app* → pick the repo, branch `main`, main file `app.py` → Deploy.
- **GitHub Codespaces:** *Code → Codespaces → Create*, then in the terminal:
  `pip install -r requirements.txt && streamlit run app.py` (open the forwarded port 8501).
