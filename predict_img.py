import cv2
import numpy as np
import tensorflow as tf
from tkinter import Tk
from tkinter.filedialog import askopenfilename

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

# ── File picker ───────────────────────────────────────────────────────────────

root = Tk()
root.withdraw()

image_path = askopenfilename(
    title="Select Fruit Image",
    filetypes=[("Image files", "*.jpg *.jpeg *.png")]
)

if image_path == "":
    print("No image selected.")
    exit()

print("Selected image:", image_path)

# ── Load model ────────────────────────────────────────────────────────────────

model = tf.keras.models.load_model("food_quality_model.h5")

# ── Read & preprocess image ───────────────────────────────────────────────────

img = cv2.imread(image_path)

if img is None:
    print("Error loading image.")
    exit()

img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
img_resized = img_resized / 255.0
img_resized = np.expand_dims(img_resized, axis=0)

# ── Predict ───────────────────────────────────────────────────────────────────

prediction = model.predict(img_resized, verbose=0)[0][0]
text, color = get_label(prediction)

print(text)

# ── Display result ────────────────────────────────────────────────────────────

cv2.putText(img, text, (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1, color, 2)

cv2.imshow("Food Quality Analysis", img)
cv2.waitKey(0)
cv2.destroyAllWindows()