"""Tinku 2.0 — Train a Keras classifier on gesture_data.csv.

Saves:
  - model/gesture_model.h5
  - model/label_encoder.pkl
"""

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow import keras

layers = keras.layers

logger = logging.getLogger(__name__)

DATA_CSV     = Path("gesture_data.csv")
MODEL_DIR    = Path("model")
MODEL_PATH   = MODEL_DIR / "gesture_model.h5"
ENCODER_PATH = MODEL_DIR / "label_encoder.pkl"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    logger.info("=" * 60)
    logger.info("Tinku 2.0 — Train gesture model")
    logger.info("=" * 60)

    if not DATA_CSV.is_file():
        logger.error("ERROR: %s not found. Run collect_gestures.py first.", DATA_CSV)
        return

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Loading %s ...", DATA_CSV)
    df = pd.read_csv(DATA_CSV, header=None)

    x    = df.iloc[:, :63].to_numpy(dtype=np.float32)
    y_raw = df.iloc[:, 63].to_numpy()

    logger.info("Samples: %d, feature columns: 63", len(df))

    encoder = LabelEncoder()
    y = encoder.fit_transform(y_raw)
    joblib.dump(encoder, ENCODER_PATH)
    logger.info("Label classes: %s", list(encoder.classes_))
    logger.info("Saved label encoder to %s", ENCODER_PATH)

    x_train, x_test, y_train, y_test = train_test_split(
        x, y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
    logger.info("Train: %d  |  Test: %d", len(x_train), len(x_test))

    num_classes = len(encoder.classes_)
    model = tf.keras.Sequential(
        [
            layers.Input(shape=(63,)),
            layers.Dense(128, activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(64, activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(0.2),
            layers.Dense(32, activation="relu"),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="tinku_gesture_classifier",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    early = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True,
        verbose=1,
    )

    logger.info("\nTraining started...")
    history = model.fit(
        x_train, y_train,
        validation_data=(x_test, y_test),
        epochs=200,
        batch_size=32,
        callbacks=[early],
        verbose=1,
    )

    _, test_acc = model.evaluate(x_test, y_test, verbose=0)
    best_val_acc = max(history.history.get("val_accuracy", [test_acc]))

    logger.info("\nBest val_accuracy : %.4f", best_val_acc)
    logger.info("Final test accuracy: %.4f", test_acc)

    y_pred = np.argmax(model.predict(x_test, verbose=0), axis=1)
    target_names = [str(c) for c in encoder.classes_]
    logger.info(
        "\nClassification report:\n%s",
        classification_report(y_test, y_pred, target_names=target_names),
    )

    model.save(str(MODEL_PATH))
    logger.info("\nSaved model to %s", MODEL_PATH)
    logger.info("Training complete!")


if __name__ == "__main__":
    main()