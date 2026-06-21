import argparse
import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

LABELS = ["positive", "negative", "neutral"]


def build_pipeline():
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    max_features=50000,
                    min_df=2,
                    stop_words="english",
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000,
                    multi_class="auto",
                    class_weight="balanced",
                ),
            ),
        ]
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to CSV with columns: text,label")
    parser.add_argument("--model-dir", default="model", help="Directory to save trained model")
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError("CSV must contain columns: text, label")

    df = df.dropna(subset=["text", "label"]).copy()
    df["label"] = df["label"].astype(str).str.lower().str.strip()

    # Keep only supported labels
    df = df[df["label"].isin(LABELS)]
    if len(df) < 30:
        raise ValueError("Not enough labeled rows after filtering. Please provide more data.")

    X = df["text"].astype(str)
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = build_pipeline()
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    print("\n=== Classification Report ===")
    print(classification_report(y_test, preds, labels=LABELS))
    print("\n=== Confusion Matrix ===")
    print(confusion_matrix(y_test, preds, labels=LABELS))

    os.makedirs(args.model_dir, exist_ok=True)
    model_path = os.path.join(args.model_dir, "sentiment_model.joblib")
    joblib.dump(model, model_path)
    print(f"\nSaved model to: {model_path}")


if __name__ == "__main__":
    main()

