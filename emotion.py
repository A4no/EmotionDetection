from pathlib import Path
import cv2
import numpy as np
from keras.models import load_model

labels = {
    "angry": 0,
    "confused": 1,
    "disgust": 2,
    "fear": 3,
    "happy": 4,
    "neutral": 5,
    "sad": 6,
    "shy": 7,
    "surprise": 8,
}
idx_to_label = {v: k for k, v in labels.items()}

model_path = Path("model/best_model.keras")
if not model_path.exists():
    raise FileNotFoundError(f"Model file not found: {model_path}")

model = load_model(model_path)

cam = cv2.VideoCapture(0)
if not cam.isOpened():
    raise RuntimeError("Could not open camera (index 0)")

IMG_SIZE = 64
color = (0, 0, 255)

try:
    while True:
        ret, frame = cam.read()
        if not ret:
            break

        display_frame = frame.copy()

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        img = (resized.astype(np.float32) / 255.0).reshape(1, IMG_SIZE, IMG_SIZE, 1)

        probs = model.predict(img, verbose=0)
        pred_idx = int(np.argmax(probs, axis=1)[0])
        confidence = float(np.max(probs, axis=1)[0])

        text = f"{idx_to_label.get(pred_idx, str(pred_idx))} ({confidence:.2f})"
        cv2.putText(
            display_frame,
            text,
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            color,
            2,
        )

        cv2.imshow("Human Classification", display_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord("q"):
            break
finally:
    cam.release()
    cv2.destroyAllWindows()