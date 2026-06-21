import os
import joblib
import streamlit as st

MODEL_PATH = os.path.join("model", "sentiment_model.joblib")
LABELS = ["positive", "negative", "neutral"]

st.set_page_config(page_title="Tweet Sentiment", layout="centered")
st.title("Tweet Sentiment Analysis")
st.caption("Predicts: positive / negative / neutral")

if not os.path.exists(MODEL_PATH):
    st.warning(
        "Model file not found. Run training first:\n"
        "python train.py --data data/tweets.csv --model-dir model"
    )
else:
    model = joblib.load(MODEL_PATH)

    text = st.text_area("Enter tweet text", height=150, placeholder="Type a tweet...")

    if st.button("Predict", type="primary"):
        text_clean = (text or "").strip()
        if not text_clean:
            st.error("Please enter tweet text.")
        else:
            pred = model.predict([text_clean])[0]

            st.subheader("Prediction")
            st.markdown(f"**{pred.upper()}**")

            # Try to show probabilities if available
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba([text_clean])[0]
                prob_map = {lbl: float(probs[i]) for i, lbl in enumerate(LABELS) if i < len(probs)}
                st.write("Confidence by class:")
                st.json(prob_map)

