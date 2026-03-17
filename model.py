import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split

IMG_SIZE = 224
BATCH_SIZE = 32

IMAGE_DIR = "Fruit Quality Classification/train/images"
LABEL_DIR = "Fruit Quality Classification/train/labels"

# ── Class mapping (from data.yaml) ───────────────────────────────────────────
# 14 classes total:
#   0–5  → Bad_* (Rotten) → binary label 1
#   6–13 → Good_* (Fresh) → binary label 0
ROTTEN_IDS = set(range(0, 6))   # 0,1,2,3,4,5
FRESH_IDS  = set(range(6, 14))  # 6,7,8,9,10,11,12,13

def class_id_to_binary(class_id):
    if class_id in FRESH_IDS:
        return 0  # Fresh
    elif class_id in ROTTEN_IDS:
        return 1  # Rotten
    else:
        return None  # unknown / ignore

# ── Custom data loader ────────────────────────────────────────────────────────
# YOLO segmentation format: class_id x1 y1 x2 y2 ... (polygon vertices)
# Only the first token (class_id) is used; polygon coords are ignored.
# If an image has multiple objects, majority vote decides the binary label.

def load_dataset(image_dir, label_dir):
    images, labels = [], []

    for label_file in os.listdir(label_dir):
        if not label_file.endswith(".txt"):
            continue

        stem = os.path.splitext(label_file)[0]

        # find matching image (jpg / jpeg / png)
        img_path = None
        for ext in (".jpg", ".jpeg", ".png"):
            candidate = os.path.join(image_dir, stem + ext)
            if os.path.exists(candidate):
                img_path = candidate
                break

        if img_path is None:
            print(f"[WARNING] No image found for label: {label_file}")
            continue

        # parse label file → binary labels via class mapping
        label_path = os.path.join(label_dir, label_file)
        binary_labels = []
        with open(label_path, "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    cid = int(line.split()[0])
                    bl = class_id_to_binary(cid)
                    if bl is not None:
                        binary_labels.append(bl)

        if not binary_labels:
            # re-read to show what class IDs were found
            raw_ids = []
            with open(label_path, "r") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        raw_ids.append(int(line.split()[0]))
            print(f"[WARNING] Skipping {label_file} — unrecognised class IDs: {raw_ids}")
            continue

        # majority vote across all objects in the image
        label = 0 if binary_labels.count(0) >= binary_labels.count(1) else 1

        # load & preprocess image
        img = cv2.imread(img_path)
        if img is None:
            print(f"[WARNING] Could not read image: {img_path}")
            continue

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img / 255.0
        images.append(img)
        labels.append(label)

    return np.array(images, dtype=np.float32), np.array(labels, dtype=np.float32)


print("Loading dataset...")
X, y = load_dataset(IMAGE_DIR, LABEL_DIR)
print(f"Loaded {len(X)} samples | Fresh: {int((y==0).sum())} | Rotten: {int((y==1).sum())}")

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── Data augmentation (tf.data pipeline) ─────────────────────────────────────

def augment(image, label):
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, max_delta=0.3)
    image = tf.image.random_contrast(image, lower=0.7, upper=1.3)
    image = tf.image.rot90(image, k=tf.random.uniform(shape=[], minval=0, maxval=4, dtype=tf.int32))
    return image, label

def make_dataset(X, y, augment_data=False):
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if augment_data:
        ds = ds.map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.shuffle(buffer_size=len(X)).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return ds

train_ds = make_dataset(X_train, y_train, augment_data=True)
val_ds   = make_dataset(X_val,   y_val,   augment_data=False)

# ── Model ─────────────────────────────────────────────────────────────────────

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights="imagenet"
)
base_model.trainable = False

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ── Train ─────────────────────────────────────────────────────────────────────

history = model.fit(
    train_ds,
    epochs=10,
    validation_data=val_ds
)

model.save("food_quality_model.h5")
print("Model saved to food_quality_model.h5")
# ── Training curves ───────────────────────────────────────────────────────────

import matplotlib.pyplot as plt

epochs_range = range(1, len(history.history["accuracy"]) + 1)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Training Results", fontsize=15, fontweight="bold")

# — Accuracy —
axes[0].plot(epochs_range, history.history["accuracy"],     label="Train Accuracy", marker="o")
axes[0].plot(epochs_range, history.history["val_accuracy"], label="Val Accuracy",   marker="o", linestyle="--")
axes[0].set_title("Accuracy over Epochs")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()
axes[0].grid(True)

# — Loss —
axes[1].plot(epochs_range, history.history["loss"],     label="Train Loss", marker="o")
axes[1].plot(epochs_range, history.history["val_loss"], label="Val Loss",   marker="o", linestyle="--")
axes[1].set_title("Loss over Epochs")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.savefig("training_curves.png", dpi=150)
print("Training curves saved to training_curves.png")
plt.show()