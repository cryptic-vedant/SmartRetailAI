import os
import cv2

BASE_DIR = os.path.dirname(os.path.dirname(__file__))

CASCADE_PATH = os.path.join(
    BASE_DIR,
    "..",
    "data",
    "haarcascades",
    "haarcascade_frontalface_default.xml"
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "lbph",
    "trainer.yml"
)

LABELS_PATH = os.path.join(
    BASE_DIR,
    "models",
    "lbph",
    "labels.txt"
)

# Load recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read(MODEL_PATH)

# Load Haar Cascade
face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

# Load labels
labels = {}

with open(LABELS_PATH, "r") as file:
    for line in file:
        idx, name = line.strip().split(",")
        labels[int(idx)] = name


def recognize_face(image_path):

    image = cv2.imread(image_path)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    detected = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5
    )

    results = []

    for (x, y, w, h) in detected:

        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (200, 200))

        label, confidence = recognizer.predict(face)

        results.append({
            "name": labels.get(label, "Unknown"),
            "confidence": round(100 - confidence, 2)
        })

    return results