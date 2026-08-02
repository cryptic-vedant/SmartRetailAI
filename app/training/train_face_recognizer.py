import os
import cv2
import numpy as np

# -----------------------------
# Paths
# -----------------------------

BASE_DIR = os.path.dirname(os.path.dirname(__file__))

DATASET_PATH = os.path.join(
    BASE_DIR,
    "data",
    "known_faces"
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "lbph"
)

os.makedirs(MODEL_PATH, exist_ok=True)

CASCADE_PATH = os.path.join(
    BASE_DIR,
    "..",
    "data",
    "haarcascades",
    "haarcascade_frontalface_default.xml"
)

face_detector = cv2.CascadeClassifier(CASCADE_PATH)

recognizer = cv2.face.LBPHFaceRecognizer_create()

faces = []
labels = []

label_dict = {}
current_label = 0

print("Reading Dataset...\n")

for person_name in os.listdir(DATASET_PATH):

    person_folder = os.path.join(DATASET_PATH, person_name)

    if not os.path.isdir(person_folder):
        continue

    label_dict[current_label] = person_name

    for image_name in os.listdir(person_folder):

        image_path = os.path.join(person_folder, image_name)

        image = cv2.imread(image_path)

        if image is None:
            continue

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        detected = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.2,
            minNeighbors=5
        )

        for (x, y, w, h) in detected:

            face = gray[y:y+h, x:x+w]
            face = cv2.resize(face, (200, 200))

            faces.append(face)
            labels.append(current_label)

    print(f"{person_name} loaded")

    current_label += 1

print(f"\nTotal Faces : {len(faces)}")

recognizer.train(
    faces,
    np.array(labels)
)

trainer_path = os.path.join(
    MODEL_PATH,
    "trainer.yml"
)

recognizer.save(trainer_path)

print("\nLBPH model saved!")

print(trainer_path)

# Save label mapping

mapping_path = os.path.join(
    MODEL_PATH,
    "labels.txt"
)

with open(mapping_path, "w") as file:

    for label, name in label_dict.items():
        file.write(f"{label},{name}\n")

print("labels.txt saved!")