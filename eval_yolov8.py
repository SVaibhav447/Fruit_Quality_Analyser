from ultralytics import YOLO
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import cv2
import os
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────

MODEL_PATH    = "runs/fruit_quality/train/weights/best.pt"
VAL_IMAGE_DIR = "Fruit Quality Classification/valid/images"
VAL_LABEL_DIR = "Fruit Quality Classification/valid/labels"

# ── Class mapping ─────────────────────────────────────────────────────────────

ROTTEN_IDS = set(range(0, 6))
FRESH_IDS  = set(range(6, 14))

def to_binary(class_id):
    if class_id in FRESH_IDS:
        return 0   # Fresh
    if class_id in ROTTEN_IDS:
        return 1   # Rotten
    return None

CLASS_NAMES = [
    "Bad_Apple", "Bad_Banana", "Bad_Guava", "Bad_Lime",
    "Bad_Orange", "Bad_Pomegranate",
    "Good_Apple", "Good_Banana", "Good_Guava", "Good_Lime",
    "Good_Lime", "Good_Orange", "Good_Pomegranate", "Good_Pomegranate"
]

# ── Load model ────────────────────────────────────────────────────────────────

print("Loading model...")
model = YOLO(MODEL_PATH)

# ── Run validation (built-in YOLOv8 metrics) ─────────────────────────────────

print("\nRunning built-in YOLOv8 validation...")
metrics = model.val(data="data.yaml", verbose=True)

print(f"\n{'='*50}")
print(f"mAP50      (mask): {metrics.seg.map50:.4f}")
print(f"mAP50-95   (mask): {metrics.seg.map:.4f}")
print(f"Precision  (mask): {metrics.seg.mp:.4f}")
print(f"Recall     (mask): {metrics.seg.mr:.4f}")
print(f"{'='*50}")

# ── Per-image binary evaluation ───────────────────────────────────────────────
# Collect true and predicted binary labels for confusion matrix / ROC

print("\nRunning per-image binary evaluation...")

y_true, y_pred, y_conf, image_paths = [], [], [], []

for label_file in sorted(os.listdir(VAL_LABEL_DIR)):
    if not label_file.endswith(".txt"):
        continue

    stem     = Path(label_file).stem
    img_path = None
    for ext in (".jpg", ".jpeg", ".png"):
        c = os.path.join(VAL_IMAGE_DIR, stem + ext)
        if os.path.exists(c):
            img_path = c
            break

    if img_path is None:
        continue

    # ground truth binary label (majority vote)
    binary_labels = []
    with open(os.path.join(VAL_LABEL_DIR, label_file)) as f:
        for line in f:
            line = line.strip()
            if line:
                bl = to_binary(int(line.split()[0]))
                if bl is not None:
                    binary_labels.append(bl)

    if not binary_labels:
        continue

    true_label = 0 if binary_labels.count(0) >= binary_labels.count(1) else 1

    # model prediction
    result = model(img_path, verbose=False)[0]

    if result.boxes is None or len(result.boxes) == 0:
        continue

    # take highest-confidence detection as image-level prediction
    confs    = result.boxes.conf.cpu().numpy()
    classes  = result.boxes.cls.cpu().numpy().astype(int)
    best_idx = confs.argmax()
    pred_cls = classes[best_idx]
    pred_bin = to_binary(pred_cls)

    if pred_bin is None:
        continue

    # freshness confidence: if Fresh predicted, conf = confidence; if Rotten, conf = 1 - confidence
    fresh_conf = confs[best_idx] if pred_bin == 0 else 1 - confs[best_idx]

    y_true.append(true_label)
    y_pred.append(pred_bin)
    y_conf.append(fresh_conf)
    image_paths.append(img_path)

y_true = np.array(y_true)
y_pred = np.array(y_pred)
y_conf = np.array(y_conf)

accuracy = np.mean(y_true == y_pred) * 100
print(f"\nBinary Accuracy (Fresh vs Rotten): {accuracy:.2f}%")
print(f"Total evaluated: {len(y_true)} images")

# ── Plot 1: Confusion Matrix ──────────────────────────────────────────────────

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc

cm   = confusion_matrix(y_true, y_pred)
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay(cm, display_labels=["Fresh", "Rotten"]).plot(ax=ax, colorbar=False, cmap="Blues")
ax.set_title("Confusion Matrix", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
print("Saved: confusion_matrix.png")

# ── Plot 2: ROC Curve ─────────────────────────────────────────────────────────

fpr, tpr, _ = roc_curve(y_true, y_conf)
roc_auc     = auc(fpr, tpr)

fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(fpr, tpr, color="darkorange", lw=2, label=f"AUC = {roc_auc:.3f}")
ax.plot([0, 1], [0, 1], "navy", lw=1, linestyle="--", label="Random")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve", fontsize=14, fontweight="bold")
ax.legend(loc="lower right")
ax.grid(True)
plt.tight_layout()
plt.savefig("roc_curve.png", dpi=150)
print("Saved: roc_curve.png")

# ── Plot 3: Sample predictions grid ──────────────────────────────────────────

N       = min(12, len(image_paths))
indices = np.random.choice(len(image_paths), N, replace=False)

fig, axes = plt.subplots(3, 4, figsize=(16, 10))
fig.suptitle("Sample Predictions  |  ✓ Correct   ✗ Wrong", fontsize=13, fontweight="bold")

for ax, idx in zip(axes.flatten(), indices):
    img    = cv2.imread(image_paths[idx])
    result = model(image_paths[idx], verbose=False)[0]

    # draw masks + boxes from YOLO result onto image
    annotated = result.plot()
    annotated = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

    correct      = y_true[idx] == y_pred[idx]
    border_color = [0, 200, 0] if correct else [220, 0, 0]
    annotated    = cv2.copyMakeBorder(annotated, 5, 5, 5, 5,
                                      cv2.BORDER_CONSTANT, value=border_color)

    true_str = "Fresh"  if y_true[idx] == 0 else "Rotten"
    pred_str = "Fresh"  if y_pred[idx] == 0 else "Rotten"

    ax.imshow(annotated)
    ax.axis("off")
    symbol = "✓" if correct else "✗"
    ax.set_title(f"{symbol} Pred: {pred_str}\nTrue: {true_str}",
                 fontsize=8, color="green" if correct else "red")

plt.tight_layout()
plt.savefig("sample_predictions.png", dpi=150)
print("Saved: sample_predictions.png")

plt.show()
print("\nEvaluation complete.")