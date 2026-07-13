#!/usr/bin/env python

import os
import tensorflow as tf
import tensorflow.keras.backend as K
from tensorflow.keras.models import load_model

os.makedirs("step2", exist_ok=True)


def focal_loss(alpha: float = 0.12, gamma: float = 1.5):
    def _loss(y_true, y_pred):
        y_true = K.cast(y_true, tf.float32)
        y_pred = K.clip(y_pred, 1e-7, 1 - 1e-7)
        pt = tf.where(K.equal(y_true, 1), y_pred, 1 - y_pred)
        w = tf.where(K.equal(y_true, 1), alpha, 1 - alpha)
        return K.mean(w * K.pow(1 - pt, gamma) * K.binary_crossentropy(y_true, y_pred), axis=-1)
    return _loss


MODEL_PATH = os.path.join("data", "model.h5")
if not os.path.isfile(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

model = load_model(MODEL_PATH, custom_objects={"focal_loss": focal_loss}, compile=False)
print("Model loaded successfully (without recompilation).\n")

model.summary()

SUMMARY_PATH = os.path.join("step2", "model_summary.txt")
with open(SUMMARY_PATH, "w") as f:
    model.summary(print_fn=lambda line: f.write(line + "\n"))

print(f"\nModel architecture written to: {SUMMARY_PATH}")
