import cv2
import numpy as np
from ultralytics import YOLO
from collections import defaultdict, deque

# ── Config ────────────────────────────────────────────────────────────────────

# After training, point this to your exported ONNX model for faster inference:
#   runs/fruit_quality/train/weights/best.onnx
# During development you can use the .pt file:
#   runs/fruit_quality/train/weights/best.pt
MODEL_PATH = "runs/fruit_quality/train/weights/best.onnx"

CONFIDENCE_THRESHOLD = 0.50   # ignore detections below this confidence
UNCERTAIN_THRESHOLD  = 0.65   # show "?" label below this (detected but unsure)
SMOOTH_FRAMES        = 8      # number of frames to average score over per track
IOU_THRESHOLD        = 0.45   # NMS threshold

# ── Class mapping ─────────────────────────────────────────────────────────────

ROTTEN_IDS = set(range(0, 6))
FRESH_IDS  = set(range(6, 14))

CLASS_NAMES = [
    "Bad Apple",  "Bad Banana",  "Bad Guava",        "Bad Lime",
    "Bad Orange", "Bad Pomegranate",
    "Good Apple", "Good Banana", "Good Guava",        "Good Lime",
    "Good Lime",  "Good Orange", "Good Pomegranate",  "Good Pomegranate"
]

def freshness_score(class_id, confidence):
    """Convert class_id + confidence → freshness score 0–10."""
    if class_id in FRESH_IDS:
        return confidence * 10          # high conf fresh  → high score
    else:
        return (1.0 - confidence) * 10  # high conf rotten → low score

def quality_label(score):
    if score >= 9.0:   return "Excellent", (0, 255, 0)
    elif score >= 7.0: return "Good",      (0, 200, 100)
    elif score >= 4.0: return "Average",   (0, 165, 255)
    else:              return "Rotten",    (0, 0, 255)

# ── Temporal smoother ─────────────────────────────────────────────────────────
# Tracks recent scores per detection region and returns a rolling average.
# This prevents the label from flickering every frame.

class TemporalSmoother:
    def __init__(self, maxlen=SMOOTH_FRAMES):
        self.maxlen   = maxlen
        self.trackers = defaultdict(lambda: deque(maxlen=maxlen))

    def update(self, track_id, score):
        self.trackers[track_id].append(score)

    def get_smooth_score(self, track_id):
        buf = self.trackers[track_id]
        return sum(buf) / len(buf) if buf else 0.0

    def cleanup(self, active_ids):
        """Remove trackers for fruits no longer in frame."""
        dead = [k for k in self.trackers if k not in active_ids]
        for k in dead:
            del self.trackers[k]

# ── Draw detection ────────────────────────────────────────────────────────────

def draw_detection(frame, x1, y1, x2, y2, label_text, color, conf, uncertain=False):
    # box
    thickness = 1 if uncertain else 2
    box_color = (128, 128, 128) if uncertain else color
    cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, thickness)

    if uncertain:
        label_text = f"? ({conf*100:.0f}%)"

    # label background
    (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 8, y1), box_color, -1)
    cv2.putText(frame, label_text, (x1 + 4, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

# ── Load model ────────────────────────────────────────────────────────────────

print("Loading model...")
model   = YOLO(MODEL_PATH)
smoother = TemporalSmoother()
print("Model loaded. Starting webcam... press Q to exit")

cap = cv2.VideoCapture(0)

# track frame timing for FPS display
import time
prev_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # ── Run inference ─────────────────────────────────────────────────────────
    results = model.track(
        frame,
        persist    = True,       # enables object tracking across frames
        conf       = CONFIDENCE_THRESHOLD,
        iou        = IOU_THRESHOLD,
        verbose    = False,
    )[0]

    active_ids = set()
    fruit_count = 0

    if results.boxes is not None and len(results.boxes) > 0:
        boxes   = results.boxes.xyxy.cpu().numpy()
        classes = results.boxes.cls.cpu().numpy().astype(int)
        confs   = results.boxes.conf.cpu().numpy()

        # track IDs (None if tracking failed for a frame)
        track_ids = (
            results.boxes.id.cpu().numpy().astype(int)
            if results.boxes.id is not None
            else list(range(len(boxes)))
        )

        for box, cls, conf, tid in zip(boxes, classes, confs, track_ids):
            x1, y1, x2, y2 = map(int, box)
            active_ids.add(tid)

            # compute raw score and smooth it
            raw_score = freshness_score(cls, conf)
            smoother.update(tid, raw_score)
            smooth_score = smoother.get_smooth_score(tid)

            fruit_count += 1

            if conf < UNCERTAIN_THRESHOLD:
                # detected but not confident enough — show grey "?" box
                draw_detection(frame, x1, y1, x2, y2,
                               "", (128, 128, 128), conf, uncertain=True)
            else:
                quality, color = quality_label(smooth_score)
                fruit_name     = CLASS_NAMES[cls].split()[1]   # e.g. "Apple"
                label_text     = f"{fruit_name}: {quality} {smooth_score:.1f}/10"
                draw_detection(frame, x1, y1, x2, y2,
                               label_text, color, conf, uncertain=False)

    # cleanup stale trackers
    smoother.cleanup(active_ids)

    # ── Overlays ──────────────────────────────────────────────────────────────

    # FPS counter
    curr_time = time.time()
    fps       = 1.0 / (curr_time - prev_time + 1e-6)
    prev_time = curr_time

    cv2.putText(frame, f"FPS: {fps:.1f}",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)
    cv2.putText(frame, f"Fruits: {fruit_count}",
                (10, frame.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    cv2.imshow("Food Quality Analyzer", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()