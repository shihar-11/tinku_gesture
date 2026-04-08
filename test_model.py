"""Tinku 2.0 — Live gesture prediction test (no Arduino needed)."""

import logging
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np
import tensorflow as tf

logger = logging.getLogger(__name__)

MODEL_PATH   = Path("model/gesture_model.h5")
ENCODER_PATH = Path("model/label_encoder.pkl")
CONFIDENCE   = 0.88
MODEL_FILE   = Path("hand_landmarker.task")

def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    # Load model + encoder
    logger.info("Loading model...")
    model   = tf.keras.models.load_model(str(MODEL_PATH))
    encoder = joblib.load(ENCODER_PATH)
    logger.info("Classes: %s", list(encoder.classes_))

    # MediaPipe setup
    BaseOptions           = mp.tasks.BaseOptions
    HandLandmarker        = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    VisionRunningMode     = mp.tasks.vision.RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_FILE)),
        running_mode=VisionRunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        logger.error("Cannot open webcam")
        return

    logger.info("Webcam open — press Q to quit")

    with HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame    = cv2.flip(frame, 1)
            rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result   = landmarker.detect(mp_image)

            gesture_text = "no hand"
            conf_text    = ""
            color        = (100, 100, 100)

            if result.hand_landmarks:
                lm  = result.hand_landmarks[0]
                row = []
                for point in lm:
                    row.extend([point.x, point.y, point.z])

                # Draw hand dots
                h, w, _ = frame.shape
                for point in lm:
                    cx, cy = int(point.x * w), int(point.y * h)
                    cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)

                # Predict
                features = np.array(row, dtype=np.float32).reshape(1, -1)
                pred     = model.predict(features, verbose=0)[0]
                idx      = int(np.argmax(pred))
                conf     = float(pred[idx])
                label    = encoder.inverse_transform([idx])[0]

                if conf >= CONFIDENCE:
                    gesture_text = label.upper()
                    color        = (0, 255, 80)
                else:
                    gesture_text = f"uncertain"
                    color        = (0, 165, 255)

                conf_text = f"{conf:.0%}"

            # HUD
            cv2.rectangle(frame, (0, 0), (380, 85), (0, 0, 0), -1)
            cv2.putText(frame, f"Gesture: {gesture_text}", (10, 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
            cv2.putText(frame, f"Confidence: {conf_text}", (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 180), 1)

            cv2.imshow("Tinku 2.0 — Gesture Test", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()
    logger.info("Done.")

if __name__ == "__main__":
    main()