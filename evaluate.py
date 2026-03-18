import os
import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report, confusion_matrix,
    ConfusionMatrixDisplay, roc_curve, auc
)

IMG_SIZE   = 224
VAL_IMAGE_DIR = "Fruit Quality Classification/valid/images"
VAL_LABEL_DIR = "Fruit Quality Classification/valid/labels"

# ── Class mapping (same as model.py) ─────────────────────────────────────────
ROTTEN_IDS = set(range(0, 6))   # 0–5  → Bad_*  → 1
FRESH_IDS  = set(range(6, 14))  # 6–13 → Good_* → 0

def class_id_to_binary(class_id):
    if class_id in FRESH_IDS:
        return 0  # Fresh
    elif class_id in ROTTEN_IDS:
        return 1  # Rotten
    return None

# ── Load validation data ──────────────────────────────────────────────────────

def load_val_dataset(image_dir, label_dir):
    images, true_labels, image_paths = [], [], []

    for label_file in sorted(os.listdir(label_dir)):
        if not label_file.endswith(".txt"):
            continue

        stem = os.path.splitext(label_file)[0]

        img_path = None
        for ext in (".jpg", ".jpeg", ".png"):
            candidate = os.path.join(image_dir, stem + ext)
            if os.path.exists(candidate):
                img_path = candidate
                break

        if img_path is None:
            print(f"[WARNING] No image found for: {label_file}")
            continue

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
            raw = []
            with open(label_path, "r") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        raw.append(int(line.split()[0]))
            print(f"[WARNING] Skipping {label_file} — unrecognised class IDs: {raw}")
            continue

        true_label = 0 if binary_labels.count(0) >= binary_labels.count(1) else 1

        img = cv2.imread(img_path)
        if img is None:
            print(f"[WARNING] Could not read image: {img_path}")
            continue

        img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE)) / 255.0
        images.append(img_resized)
        true_labels.append(true_label)
        image_paths.append(img_path)

    return np.array(images, dtype=np.float32), np.array(true_labels), image_paths


print("Loading validation dataset...")
X_val, y_true, img_paths = load_val_dataset(VAL_IMAGE_DIR, VAL_LABEL_DIR)
print(f"Loaded {len(X_val)} samples | Fresh: {int((y_true==0).sum())} | Rotten: {int((y_true==1).sum())}")

# ── Load model & predict ──────────────────────────────────────────────────────

print("\nLoading model...")
model = tf.keras.models.load_model("food_quality_model.h5")

print("Running predictions...")
raw_preds = model.predict(X_val, verbose=1).flatten()  # sigmoid scores
y_pred    = (raw_preds > 0.5).astype(int)              # 0 = Fresh, 1 = Rotten

# ── Console report ────────────────────────────────────────────────────────────

print("\n" + "="*50)
print("CLASSIFICATION REPORT")
print("="*50)
print(classification_report(y_true, y_pred, target_names=["Fresh (0)", "Rotten (1)"]))

accuracy = np.mean(y_pred == y_true) * 100
print(f"Overall Accuracy: {accuracy:.2f}%")

# ── Plot 1: Confusion Matrix ──────────────────────────────────────────────────

cm = confusion_matrix(y_true, y_pred)
fig, ax = plt.subplots(figsize=(6, 5))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Fresh", "Rotten"])
disp.plot(ax=ax, colorbar=False, cmap="Blues")
ax.set_title("Confusion Matrix", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
print("\nSaved: confusion_matrix.png")

# ── Plot 2: ROC Curve ─────────────────────────────────────────────────────────

fpr, tpr, _ = roc_curve(y_true, raw_preds)
roc_auc = auc(fpr, tpr)

fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC Curve (AUC = {roc_auc:.3f})")
ax.plot([0, 1], [0, 1], color="navy", lw=1, linestyle="--", label="Random Classifier")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve", fontsize=14, fontweight="bold")
ax.legend(loc="lower right")
ax.grid(True)
plt.tight_layout()
plt.savefig("roc_curve.png", dpi=150)
print("Saved: roc_curve.png")

# ── Plot 3: Prediction score distribution ────────────────────────────────────

fig, ax = plt.subplots(figsize=(8, 5))
fresh_scores  = raw_preds[y_true == 0]
rotten_scores = raw_preds[y_true == 1]
ax.hist(fresh_scores,  bins=20, alpha=0.7, color="green",  label="Fresh (true)")
ax.hist(rotten_scores, bins=20, alpha=0.7, color="red",    label="Rotten (true)")
ax.axvline(0.5, color="black", linestyle="--", label="Decision threshold (0.5)")
ax.set_xlabel("Model Output (sigmoid score)")
ax.set_ylabel("Number of Images")
ax.set_title("Prediction Score Distribution", fontsize=14, fontweight="bold")
ax.legend()
ax.grid(True)
plt.tight_layout()
plt.savefig("score_distribution.png", dpi=150)
print("Saved: score_distribution.png")

# ── Plot 4: Sample predictions grid ──────────────────────────────────────────
# Shows 12 images — correct predictions with green border, wrong with red

N = min(12, len(X_val))
indices = np.random.choice(len(X_val), N, replace=False)

fig, axes = plt.subplots(3, 4, figsize=(14, 10))
fig.suptitle("Sample Predictions  |  ✓ Correct   ✗ Wrong", fontsize=13, fontweight="bold")

for ax, idx in zip(axes.flatten(), indices):
    img_display = (X_val[idx] * 255).astype(np.uint8)
    img_display = cv2.cvtColor(img_display, cv2.COLOR_BGR2RGB)

    true  = "Fresh"  if y_true[idx] == 0 else "Rotten"
    pred  = "Fresh"  if y_pred[idx] == 0 else "Rotten"
    score = (1 - raw_preds[idx]) * 10  # freshness score

    correct = y_true[idx] == y_pred[idx]
    border_color = [0, 200, 0] if correct else [220, 0, 0]

    # draw coloured border
    img_display = cv2.copyMakeBorder(img_display, 5, 5, 5, 5,
                                     cv2.BORDER_CONSTANT, value=border_color)

    ax.imshow(img_display)
    ax.axis("off")
    symbol = "✓" if correct else "✗"
    ax.set_title(
        f"{symbol} Pred: {pred} ({score:.1f}/10)\nTrue: {true}",
        fontsize=8,
        color="green" if correct else "red"
    )

plt.tight_layout()
plt.savefig("sample_predictions.png", dpi=150)
print("Saved: sample_predictions.png")

plt.show()
print("\nEvaluation complete.")