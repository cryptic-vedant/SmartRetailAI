import json
import os
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

BASE_DIR = os.path.dirname(os.path.dirname(__file__))

INTENT_FILE = os.path.join(
    BASE_DIR,
    "data",
    "intents.json"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models",
    "chatbot"
)

os.makedirs(MODEL_DIR, exist_ok=True)

with open(INTENT_FILE, "r") as f:
    intents = json.load(f)

texts = []
labels = []

for intent in intents["intents"]:

    for pattern in intent["patterns"]:

        texts.append(pattern)

        labels.append(intent["tag"])

vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(texts)

model = LogisticRegression()

model.fit(X, labels)

joblib.dump(
    model,
    os.path.join(MODEL_DIR, "chatbot_model.pkl")
)

joblib.dump(
    vectorizer,
    os.path.join(MODEL_DIR, "vectorizer.pkl")
)

print("Chatbot Model Saved!")