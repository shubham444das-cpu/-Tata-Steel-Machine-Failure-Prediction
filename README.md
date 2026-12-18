# Tata Steel Machine Failure Prediction (VS Code version)

## Folder layout
```
tata_steel_project/
├── data/
│   ├── train.csv          <- YOU must copy these two files here
│   └── test.csv
├── models/                <- trained model is saved here
├── Tata_Steel_Machine_Failure_Prediction.ipynb
├── train_model.py         <- trains + saves the final model without the notebook
├── app.py                 <- Streamlit app
└── requirements.txt
```

## Setup (once)
Open the **tata_steel_project** folder in VS Code (File > Open Folder), then in the terminal:

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```
Install the VS Code **Python** and **Jupyter** extensions, then pick the `.venv` interpreter
(Ctrl+Shift+P > "Python: Select Interpreter") and select the same kernel at the top-right of the notebook.

## Run
1. **Notebook:** open the `.ipynb` and click *Run All*. It saves the model to `models/`.
2. **Or skip the notebook:** `python train_model.py` (add `--quick` for a faster search).
3. **App:** `streamlit run app.py` -> opens http://localhost:8501

## No model / no dataset?
`streamlit run app.py` now works even before training: if no model is found, the app offers to
train one from `data/train.csv`, from an uploaded `train.csv`, or (demo only) from synthetic data
(`demo_data.py`). The demo model shows a warning banner; delete `models/` to retrain on real data.

## Troubleshooting
- `FileNotFoundError ... data/train.csv`: the CSVs are not in `data/`, or VS Code was opened on a different folder.
- "Model file ... not found" in the app: run step 1 or 2 first.
- Always retrain locally rather than reusing a `.pkl` made in Colab; scikit-learn/XGBoost versions can differ.
