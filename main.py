"""Tinku 2.0 — Live gesture control: webcam → Keras → serial commands to Arduino.

Sends F/B/L/R/S only when the command changes. No hand or confidence < 88% → S.
Reads serial lines; if one starts with OBSTACLE, shows a red HUD warning.

If the serial port cannot be opened, runs in demo mode (no bytes sent).
Press Q to quit; sends S before exit.
"""

import logging
import time
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np
import serial
import tensorflow as tf

# ---------------------------------------------------------------------------
# Serial port — change this to match your Arduino (Device Manager / ls COM*)
# ---------------------------------------------------------------------------
SERIAL_PORT = "COM3"  # e.g. "COM3" on Windows, "/dev/ttyUSB0" on Linux
SERIAL_BAUD = 9600

logger = logging.getLogger(__name__)

MODEL_DIR = Path("model")
MODEL_PATH = MODEL_DIR / "gesture_model.h5"
ENCODER_PATH = MODEL_DIR / "label_encoder.pkl"
CONFIDENCE_MIN = 0.88

# Gesture name → single byte for Arduino
GESTURE_TO_CMD = {
    "forward": b"F",
    "backward": b"B",
    "left": b"L",
    "right": b"R",
    "stop": b"S",
}

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles


def landmarks_to_features(
    hand_landmarks: mp.framework.formats.landmark_pb2.NormalizedLandmarkList,
) -> np.ndarray:
    """Convert MediaPipe hand landmarks to a (1, 63) feature array."""
    out = []
    for lm in hand_landmarks.landmark:
        out.extend([lm.x, lm.y, lm.z])
    return np.array(out, dtype=np.float32).reshape(1, -1)


def try_open_serial(port: str, baud: int) -> tuple[serial.Serial | None, str]:
    """Return ``(serial.Serial or None, status message)``."""
    try:
        ser = serial.Serial(port, baud, timeout=0)
    except serial.SerialException as e:
        logger.warning("=" * 60)
        logger.warning("WARNING: Could not open serial port (demo mode).")
        logger.warning("  Port: %s", port)
        logger.warning("  Reason: %s", e)
        logger.warning(
            "  Gestures will still run on screen; no commands sent to Arduino.",
        )
        logger.warning("=" * 60)
        return None, "Serial: DISCONNECTED (demo)"
    else:
        logger.info("Serial opened: %s @ %s", port, baud)
        return ser, f"Serial OK: {port}"


def read_serial_lines(ser: serial.Serial | None) -> list[str]:
    """Non-blocking read of complete lines from Arduino."""
    lines = []
    if ser is None or not ser.is_open:
        return lines
    try:
        while ser.in_waiting > 0:
            raw = ser.readline()
            text = raw.decode("utf-8", errors="ignore").strip()
            if text:
                lines.append(text)
    except serial.SerialException:
        pass
    return lines


def main() -> None:  # noqa: C901, PLR0912, PLR0915
    """Run the full pipeline: webcam + model inference + Arduino serial."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    logger.info("=" * 60)
    logger.info("Tinku 2.0 — main (webcam + model + Arduino)")
    logger.info("=" * 60)

    if not MODEL_PATH.is_file() or not ENCODER_PATH.is_file():
        logger.error(
            "ERROR: Train the model first (train_model.py). Missing model or encoder.",
        )
        return

    logger.info("Loading model from %s ...", MODEL_PATH)
    model = tf.keras.models.load_model(str(MODEL_PATH))
    encoder = joblib.load(ENCODER_PATH)
    logger.info("Classes: %s", list(encoder.classes_))

    ser, serial_status = try_open_serial(SERIAL_PORT, SERIAL_BAUD)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        logger.error("ERROR: Webcam not available.")
        if ser is not None:
            ser.close()
        return
    logger.info("Webcam ready.")

    hands = mp_hands.Hands(
        max_num_hands=1,
        model_complexity=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7,
    )

    last_cmd: bytes | None = None
    obstacle_active = False
    obstacle_until = 0.0

    def send_command(cmd: bytes, reason: str, *, force: bool = False) -> None:
        """Send only when cmd changes, unless force=True (e.g. quit cleanup)."""
        nonlocal last_cmd
        if not force and cmd == last_cmd:
            return
        last_cmd = cmd
        if ser is not None and ser.is_open:
            ser.write(cmd)
            logger.info("Serial TX %r (%s)", cmd, reason)
        else:
            logger.info("[Demo] Would send %r (%s)", cmd, reason)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue

            # ----- Serial feedback (OBSTACLE) -----
            for line in read_serial_lines(ser):
                logger.info("Serial RX: %s", line)
                if line.startswith("OBSTACLE"):
                    obstacle_active = True
                    obstacle_until = time.time() + 5.0  # show warning ~5 s
            if obstacle_active and time.time() > obstacle_until:
                obstacle_active = False

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = hands.process(rgb)
            display = frame.copy()

            gesture_name = "stop"
            conf = 0.0
            hand_seen = False

            if results.multi_hand_landmarks:
                hand_seen = True
                hl = results.multi_hand_landmarks[0]
                mp_drawing.draw_landmarks(
                    display,
                    hl,
                    mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style(),
                )
                x = landmarks_to_features(hl)
                probs = model.predict(x, verbose=0)[0]
                idx = int(np.argmax(probs))
                conf = float(probs[idx])
                gesture_name = str(encoder.inverse_transform([idx])[0])

            # ----- Decide command -----
            if not hand_seen or conf < CONFIDENCE_MIN:
                cmd = b"S"
                reason = "no hand" if not hand_seen else f"low confidence ({conf:.2f})"
            else:
                cmd = GESTURE_TO_CMD.get(gesture_name, b"S")
                reason = f"{gesture_name} ({conf:.2f})"

            send_command(cmd, reason)

            # ----- HUD -----
            y0 = 28
            cv2.putText(
                display,
                f"Gesture: {gesture_name.upper()}  |  Conf: {conf * 100:.1f}%",
                (10, y0),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0) if hand_seen and conf >= CONFIDENCE_MIN else (0, 200, 255),
                2,
            )
            cv2.putText(
                display,
                serial_status,
                (10, y0 + 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 0),
                2,
            )
            if obstacle_active:
                cv2.putText(
                    display,
                    "OBSTACLE WARNING",
                    (10, y0 + 56),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                )

            cv2.putText(
                display,
                "Q = quit (sends S)",
                (10, display.shape[0] - 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (220, 220, 220),
                1,
            )

            cv2.imshow("Tinku 2.0 — Main", display)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), ord("Q")):
                break

    finally:
        logger.info("Shutting down: sending STOP (S) ...")
        send_command(b"S", "quit cleanup", force=True)
        hands.close()
        cap.release()
        cv2.destroyAllWindows()
        if ser is not None and ser.is_open:
            ser.close()
            logger.info("Serial port closed.")
        logger.info("Goodbye.")


if __name__ == "__main__":
    main()