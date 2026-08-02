import os
import joblib

BASE_DIR = os.path.dirname(os.path.dirname(__file__))

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models",
    "sentiment"
)

model = joblib.load(
    os.path.join(MODEL_DIR, "sentiment_model.pkl")
)

vectorizer = joblib.load(
    os.path.join(MODEL_DIR, "vectorizer.pkl")
)


def predict_sentiment(text: str):

    vector = vectorizer.transform([text])

    probabilities = model.predict_proba(vector)[0]

    prediction = model.predict(vector)[0]

    confidence = float(max(probabilities) * 100)

    return {
        "sentiment": prediction,
        "confidence": round(confidence, 2)
    }