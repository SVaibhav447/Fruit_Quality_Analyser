import cv2
import numpy as np
from ultralytics import YOLO

MODEL_PATH = "runs/fruit_quality/train/weights/best.pt"

# ── Class mapping ─────────────────────────────────────────────────────────────

ROTTEN_IDS = set(range(0, 6))
FRESH_IDS  = set(range(6, 14))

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

    score = freshness * 10
    return quality, score, color

# ── Draw box + mask + label ───────────────────────────────────────────────────

def draw_detection(frame, box, mask, quality, score, color):
    x1, y1, x2, y2 = map(int, box)

    # draw semi-transparent mask overlay
    if mask is not None:
        overlay = frame.copy()
        mask_resized = cv2.resize(mask, (frame.shape[1], frame.shape[0]))
        binary_mask  = (mask_resized > 0.5).astype(np.uint8)
        overlay[binary_mask == 1] = (
            np.array(color) * 0.4 + overlay[binary_mask == 1] * 0.6
        ).astype(np.uint8)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    # bounding box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    # label background + text
    label_text = f"{quality}  {score:.1f}/10"
    (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 8, y1), color, -1)
    cv2.putText(frame, label_text, (x1 + 4, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

# ── Load model ────────────────────────────────────────────────────────────────

print("Loading model...")
model = YOLO(MODEL_PATH)
print("Model loaded. Starting webcam... press Q to exit")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, verbose=False)[0]

    fruit_count = 0

    if results.boxes is not None and len(results.boxes) > 0:
        boxes   = results.boxes.xyxy.cpu().numpy()
        classes = results.boxes.cls.cpu().numpy().astype(int)
        confs   = results.boxes.conf.cpu().numpy()
        masks   = results.masks.data.cpu().numpy() if results.masks is not None else [None] * len(boxes)

        for box, cls, conf, mask in zip(boxes, classes, confs, masks):
            quality, score, color = get_label(cls, conf)
            draw_detection(frame, box, mask, quality, score, color)
            fruit_count += 1

    cv2.putText(frame,
                f"Fruits detected: {fruit_count}",
                (10, frame.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow("Food Quality Analyzer", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()