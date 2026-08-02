import os
import json
import random
import joblib

BASE_DIR = os.path.dirname(os.path.dirname(__file__))

MODEL_DIR = os.path.join(BASE_DIR, "models", "chatbot")

INTENT_FILE = os.path.join(BASE_DIR, "data", "intents.json")

model = joblib.load(
    os.path.join(MODEL_DIR, "chatbot_model.pkl")
)

vectorizer = joblib.load(
    os.path.join(MODEL_DIR, "vectorizer.pkl")
)

with open(INTENT_FILE, "r") as f:
    intents = json.load(f)


def get_response(message: str):

    vector = vectorizer.transform([message])

    tag = model.predict(vector)[0]

    probabilities = model.predict_proba(vector)[0]

    confidence = float(max(probabilities) * 100)

    for intent in intents["intents"]:
        if intent["tag"] == tag:
            return {
                "intent": tag,
                "confidence": round(confidence, 2),
                "response": random.choice(intent["responses"])
            }

    return {
        "intent": "unknown",
        "confidence": 0,
        "response": "Sorry, I couldn't understand your question."
    }