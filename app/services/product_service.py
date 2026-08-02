import os
import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# -----------------------------
# Load Model Once
# -----------------------------

BASE_DIR = os.path.dirname(os.path.dirname(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "saved_models",
    "product_classifier.keras"
)

model = tf.keras.models.load_model(MODEL_PATH)

# Fashion-MNIST Labels
CLASS_NAMES = [
    "T-shirt/Top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle Boot"
]


def predict_product(image_file):

    image = Image.open(image_file).convert("RGB")

    image = image.resize((96, 96))

    image = np.array(image)

    image = preprocess_input(image)

    image = np.expand_dims(image, axis=0)

    prediction = model.predict(image, verbose=0)

    class_index = np.argmax(prediction)

    confidence = float(np.max(prediction) * 100)

    return {
        "product": CLASS_NAMES[class_index],
        "confidence": round(confidence, 2)
    }