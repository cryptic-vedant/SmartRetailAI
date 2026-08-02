import os
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ----------------------------
# Configuration
# ----------------------------

IMAGE_SIZE = (96, 96)
BATCH_SIZE = 16
EPOCHS = 3
NUM_CLASSES = 10
TRAIN_SAMPLES = 10000
TEST_SAMPLES = 2000

MODEL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "models",
    "saved_models"
)

os.makedirs(MODEL_DIR, exist_ok=True)

# ----------------------------
# Load Fashion-MNIST
# ----------------------------

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()

# Use only a subset (faster & less RAM)
x_train = x_train[:TRAIN_SAMPLES]
y_train = y_train[:TRAIN_SAMPLES]

x_test = x_test[:TEST_SAMPLES]
y_test = y_test[:TEST_SAMPLES]

# ----------------------------
# Build tf.data Dataset
# ----------------------------

def preprocess(image, label):
    image = tf.expand_dims(image, -1)
    image = tf.image.grayscale_to_rgb(image)
    image = tf.image.resize(image, IMAGE_SIZE)
    image = preprocess_input(image)
    return image, label

train_ds = (
    tf.data.Dataset.from_tensor_slices((x_train, y_train))
    .map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    .shuffle(1000)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

test_ds = (
    tf.data.Dataset.from_tensor_slices((x_test, y_test))
    .map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

# ----------------------------
# MobileNetV2
# ----------------------------

base_model = MobileNetV2(
    input_shape=(96, 96, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(NUM_CLASSES, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# ----------------------------
# Train
# ----------------------------

print("\nTraining Product Classifier...\n")

model.fit(
    train_ds,
    validation_data=test_ds,
    epochs=EPOCHS
)

# ----------------------------
# Evaluate
# ----------------------------

loss, acc = model.evaluate(test_ds)

print(f"\nTest Accuracy : {acc:.4f}")

# ----------------------------
# Save Model
# ----------------------------

save_path = os.path.join(
    MODEL_DIR,
    "product_classifier.keras"
)

model.save(save_path)

print("\nModel Saved Successfully!")
print(save_path)