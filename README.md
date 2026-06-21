# Sentiment Analysis on Twitter Data (Project #2)

A simple, end-to-end tweet sentiment classifier using **TF-IDF + Logistic Regression**.

## Features
- Train model on a labeled sentiment dataset (CSV with `text` and `label`).
- Export trained model as `sentiment_model.joblib`.
- Streamlit UI to classify user-entered tweets.

## Project structure
- `data/` (optional - your CSV dataset)
- `train.py` (training script)
- `app.py` (Streamlit app)
- `model/` (saved model artifacts)

## Quick start (local)

### 1) Create environment
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### 2) Train
Put your dataset CSV in `data/`.
CSV columns required:
- `text` (tweet text)
- `label` (one of: `positive`, `negative`, `neutral`)

Then run:
```bash
python train.py --data data/tweets.csv --model-dir model
```

### 3) Run UI
```bash
streamlit run app.py
```

## Notes
If you don’t have a dataset, you can still run the code after creating a small CSV file with the required columns.

