import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# -----------------------------
# Paths
# -----------------------------

BASE_DIR = os.path.dirname(os.path.dirname(__file__))

DATASET_PATH = os.path.join(
    BASE_DIR,
    "data",
    "sentiment",
    "sentiment_dataset.csv"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models",
    "sentiment"
)

os.makedirs(MODEL_DIR, exist_ok=True)

# -----------------------------
# Load Dataset
# -----------------------------

df = pd.read_csv(DATASET_PATH)

print("\nDataset Loaded")
print(df.head())

X = df["text"]
y = df["sentiment"]

# -----------------------------
# TF-IDF
# -----------------------------

vectorizer = TfidfVectorizer()

X_vectorized = vectorizer.fit_transform(X)

# -----------------------------
# Train/Test Split
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -----------------------------
# Train Logistic Regression
# -----------------------------

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

# -----------------------------
# Evaluation
# -----------------------------

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nAccuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report\n")
print(classification_report(y_test, predictions))

# -----------------------------
# Save Model
# -----------------------------

joblib.dump(
    model,
    os.path.join(MODEL_DIR, "sentiment_model.pkl")
)

joblib.dump(
    vectorizer,
    os.path.join(MODEL_DIR, "vectorizer.pkl")
)

print("\nModel Saved!")

print(os.path.join(MODEL_DIR, "sentiment_model.pkl"))
print(os.path.join(MODEL_DIR, "vectorizer.pkl"))