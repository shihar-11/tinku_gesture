"""Tinku 2.0 — Collect hand gesture training data from the webcam."""

import csv
import logging
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

logger = logging.getLogger(__name__)

GESTURES   = ["forward", "backward", "left", "right", "stop"]
SAMPLES    = 300
OUTPUT_CSV = Path("gesture_data.csv")

# New MediaPipe API setup
BaseOptions        = mp.tasks.BaseOptions
HandLandmarker     = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode  = mp.tasks.vision.RunningMode

def collect():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot open webcam")
        return

    # Download model file if not present
    model_path = Path("hand_landmarker.task")
    if not model_path.exists():
        print("Downloading MediaPipe hand landmark model...")
        import urllib.request
        urllib.request.urlretrieve(
            "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
            model_path
        )
        print("Downloaded!")

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=VisionRunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )

    with open(OUTPUT_CSV, "a", newline="") as f:
        writer = csv.writer(f)

        with HandLandmarker.create_from_options(options) as landmarker:
            for gesture in GESTURES:
                input(f"\n>>> Press ENTER to collect: {gesture.upper()}")
                count = 0
                print(f"Collecting {SAMPLES} samples for '{gesture}'...")

                while count < SAMPLES:
                    ret, frame = cap.read()
                    if not ret:
                        break

                    frame = cv2.flip(frame, 1)
                    rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(
                        image_format=mp.ImageFormat.SRGB,
                        data=rgb
                    )

                    result = landmarker.detect(mp_image)

                    if result.hand_landmarks:
                        lm = result.hand_landmarks[0]
                        row = []
                        for point in lm:
                            row.extend([point.x, point.y, point.z])
                        row.append(gesture)
                        writer.writerow(row)
                        count += 1

                        # Draw dots on hand
                        for point in lm:
                            h, w, _ = frame.shape
                            cx, cy = int(point.x * w), int(point.y * h)
                            cv2.circle(frame, (cx, cy), 4, (0, 255, 0), -1)

                    cv2.putText(frame, f"{gesture}: {count}/{SAMPLES}",
                                (10, 40), cv2.FONT_HERSHEY_SIMPLEX,
                                1.1, (0, 220, 60), 2)
                    cv2.imshow("Tinku 2.0 — Collecting Gestures", frame)

                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        print("Skipped.")
                        break

                print(f"Done: {gesture} — {count} samples saved.")

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nAll gestures collected! Saved to {OUTPUT_CSV}")

if __name__ == "__main__":
    collect()