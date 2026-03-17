import cv2
import numpy as np
import tensorflow as tf

IMG_SIZE = 224

# ── Scoring ───────────────────────────────────────────────────────────────────
# Model output: sigmoid → 0.0 = Fresh, 1.0 = Rotten
# Freshness score = (1 - prediction) mapped to 1–10

def get_label(prediction):
    freshness = 1.0 - prediction  # higher = fresher

    if freshness > 0.9:
        quality = "Excellent"
        color = (0, 255, 0)        # green
    elif freshness > 0.7:
        quality = "Good"
        color = (0, 200, 100)      # light green
    elif freshness > 0.4:
        quality = "Average"
        color = (0, 165, 255)      # orange
    else:
        quality = "Rotten"
        color = (0, 0, 255)        # red

    score = freshness * 10
    text = f"{quality} | Score: {score:.1f}/10"
    return text, color

# ── Load model ────────────────────────────────────────────────────────────────

model = tf.keras.models.load_model("food_quality_model.h5")

print("Starting webcam... press Q to exit")

# ── Webcam loop ───────────────────────────────────────────────────────────────

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img, verbose=0)[0][0]
    text, color = get_label(prediction)

    cv2.putText(frame, text, (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, color, 2)

    cv2.imshow("Food Quality Analyzer", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()