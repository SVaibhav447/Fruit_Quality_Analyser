import cv2
import numpy as np
from ultralytics import YOLO
from tkinter import Tk
from tkinter.filedialog import askopenfilename

MODEL_PATH = "runs/fruit_quality/train/weights/best.pt"

# ── Class mapping ─────────────────────────────────────────────────────────────

ROTTEN_IDS = set(range(0, 6))
FRESH_IDS  = set(range(6, 14))

CLASS_NAMES = [
    "Bad Apple",  "Bad Banana",  "Bad Guava",       "Bad Lime",
    "Bad Orange", "Bad Pomegranate",
    "Good Apple", "Good Banana", "Good Guava",       "Good Lime",
    "Good Lime",  "Good Orange", "Good Pomegranate", "Good Pomegranate"
]

def get_label(class_id, confidence):
    is_fresh  = class_id in FRESH_IDS
    freshness = confidence if is_fresh else 1.0 - confidence

    if freshness > 0.9:
        quality, color = "Excellent", (0, 255, 0)
    elif freshness > 0.7:
        quality, color = "Good",      (0, 200, 100)
    elif freshness > 0.4:
        quality, color = "Average",   (0, 165, 255)
    else:
        quality, color = "Rotten",    (0, 0, 255)

    return quality, freshness * 10, color

# ── File picker ───────────────────────────────────────────────────────────────

root = Tk()
root.withdraw()
image_path = askopenfilename(
    title="Select Fruit Image",
    filetypes=[("Image files", "*.jpg *.jpeg *.png")]
)

if not image_path:
    print("No image selected.")
    exit()

print("Selected:", image_path)

# ── Load model & predict ──────────────────────────────────────────────────────

model  = YOLO(MODEL_PATH)
result = model(image_path, verbose=False)[0]
frame  = cv2.imread(image_path)

if result.boxes is None or len(result.boxes) == 0:
    print("No fruits detected in image.")
else:
    boxes   = result.boxes.xyxy.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy().astype(int)
    confs   = result.boxes.conf.cpu().numpy()
    masks   = result.masks.data.cpu().numpy() if result.masks is not None else [None] * len(boxes)

    print(f"\nDetected {len(boxes)} fruit(s):\n")

    for i, (box, cls, conf, mask) in enumerate(zip(boxes, classes, confs, masks)):
        quality, score, color = get_label(cls, conf)
        fruit_name = CLASS_NAMES[cls]

        print(f"  [{i+1}] {fruit_name}  →  {quality}  |  Score: {score:.1f}/10  |  Confidence: {conf*100:.1f}%")

        x1, y1, x2, y2 = map(int, box)

        # mask overlay
        if mask is not None:
            overlay     = frame.copy()
            mask_scaled = cv2.resize(mask, (frame.shape[1], frame.shape[0]))
            binary      = (mask_scaled > 0.5).astype(np.uint8)
            overlay[binary == 1] = (
                np.array(color) * 0.4 + overlay[binary == 1] * 0.6
            ).astype(np.uint8)
            cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

        # bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # label
        label_text = f"{quality}  {score:.1f}/10"
        (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(frame, (x1, y1 - th - 12), (x1 + tw + 8, y1), color, -1)
        cv2.putText(frame, label_text, (x1 + 4, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

cv2.imshow("Food Quality Analysis", frame)
cv2.waitKey(0)
cv2.destroyAllWindows()