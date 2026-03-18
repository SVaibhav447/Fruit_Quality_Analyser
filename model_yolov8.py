from ultralytics import YOLO
import matplotlib.pyplot as plt
import pandas as pd
import os

# ── Config ────────────────────────────────────────────────────────────────────

import os
DATA_YAML  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data.yaml")
EPOCHS     = 50
IMG_SIZE   = 640        # YOLOv8 works best at 640
BATCH_SIZE = 16
MODEL_BASE = "yolov8n-seg.pt"   # nano seg — swap to yolov8s-seg.pt for better accuracy
PROJECT    = "runs/fruit_quality"
RUN_NAME   = "train"

# ── Train ─────────────────────────────────────────────────────────────────────

model = YOLO(MODEL_BASE)

results = model.train(
    data      = DATA_YAML,
    epochs    = EPOCHS,
    imgsz     = IMG_SIZE,
    batch     = BATCH_SIZE,
    project   = PROJECT,
    name      = RUN_NAME,
    patience  = 10,          # early stopping: stop if no improvement for 10 epochs
    save      = True,
    plots     = True,        # YOLOv8 auto-saves training curve plots to runs/
    verbose      = True,
    overlap_mask = False,   # instance segmentation polygons, not semantic
    mask_ratio   = 4,
    retina_masks = False
)

print(f"\nTraining complete.")
print(f"Best model saved at: {results.save_dir}/weights/best.pt")

# ── Plot training curves from results.csv ─────────────────────────────────────

csv_path = os.path.join(results.save_dir, "results.csv")

if os.path.exists(csv_path):
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    epochs_range = df["epoch"] + 1

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("YOLOv8 Training Results", fontsize=15, fontweight="bold")

    axes[0, 0].plot(epochs_range, df["train/seg_loss"], label="Train Seg Loss", marker="o", markersize=3)
    axes[0, 0].plot(epochs_range, df["val/seg_loss"],   label="Val Seg Loss",   marker="o", markersize=3, linestyle="--")
    axes[0, 0].set_title("Segmentation Loss")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].legend()
    axes[0, 0].grid(True)

    axes[0, 1].plot(epochs_range, df["train/cls_loss"], label="Train Cls Loss", marker="o", markersize=3)
    axes[0, 1].plot(epochs_range, df["val/cls_loss"],   label="Val Cls Loss",   marker="o", markersize=3, linestyle="--")
    axes[0, 1].set_title("Classification Loss")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Loss")
    axes[0, 1].legend()
    axes[0, 1].grid(True)

    axes[1, 0].plot(epochs_range, df["metrics/mAP50(M)"],    label="mAP50",    marker="o", markersize=3, color="green")
    axes[1, 0].plot(epochs_range, df["metrics/mAP50-95(M)"], label="mAP50-95", marker="o", markersize=3, color="orange", linestyle="--")
    axes[1, 0].set_title("mAP (Mask)")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("mAP")
    axes[1, 0].legend()
    axes[1, 0].grid(True)

    axes[1, 1].plot(epochs_range, df["metrics/precision(M)"], label="Precision", marker="o", markersize=3, color="blue")
    axes[1, 1].plot(epochs_range, df["metrics/recall(M)"],    label="Recall",    marker="o", markersize=3, color="red", linestyle="--")
    axes[1, 1].set_title("Precision & Recall")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("Score")
    axes[1, 1].legend()
    axes[1, 1].grid(True)

    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=150)
    print("Training curves saved to training_curves.png")
    plt.show()
else:
    print(f"[INFO] results.csv not found — check {results.save_dir}")