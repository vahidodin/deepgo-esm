#!/usr/bin/env python

import os

import numpy as np
import pandas as pd
import tensorflow as tf
import tensorflow.keras.backend as K
from tensorflow.keras.models import Model, load_model

GO_TERM = "GO:0008047"


def focal_loss(alpha=0.12, gamma=1.5):
    def _loss(y_true, y_pred):
        y_true = K.cast(y_true, tf.float32)
        y_pred = K.clip(y_pred, 1e-7, 1 - 1e-7)
        pt = tf.where(K.equal(y_true, 1), y_pred, 1 - y_pred)
        w = tf.where(K.equal(y_true, 1), alpha, 1 - alpha)
        return K.mean(w * K.pow(1 - pt, gamma) * K.binary_crossentropy(y_true, y_pred), axis=-1)
    return _loss


print("1. Loading model and data ...")
MODEL_PATH = "data/model.h5"
base_model = load_model(MODEL_PATH, custom_objects={"focal_loss": focal_loss}, compile=False)

terms = pd.read_pickle("data/terms.pkl")["terms"].values.flatten().tolist()
GO_INDEX = terms.index(GO_TERM)

LAYER_NAME = "conv1d_1"
conv_layer = base_model.get_layer(LAYER_NAME)
interp_model = Model(inputs=base_model.input, outputs=[base_model.output, conv_layer.output])

N_TOP_FILTERS = 10
ACT_MAX_STEPS = 100
LEARNING_RATE = 0.05

OUTPUT_DIR = "step4_cnn"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"\n2. Selecting the {N_TOP_FILTERS} most important filters for the target class ...")
dummy_input = tf.random.normal((1, 1280, 1))

with tf.GradientTape() as tape:
    model_predictions, conv_output = interp_model(dummy_input)
    target_class_score = model_predictions[:, GO_INDEX]

grads = tape.gradient(target_class_score, conv_output)

if grads is None:
    raise ValueError("Gradient computation failed and returned None. "
                     "Check the connectivity between the model layers.")

filter_importance = tf.reduce_mean(grads, axis=(0, 1)).numpy()
top_filter_indices = np.argsort(-filter_importance)[:N_TOP_FILTERS]
print(f"Top filters: {top_filter_indices}")


@tf.function
def run_activation_maximization(input_tensor, filter_index):
    with tf.GradientTape() as tape:
        tape.watch(input_tensor)
        _, conv_output = interp_model(input_tensor)
        filter_activation = tf.reduce_mean(conv_output[:, :, filter_index])
    grads = tape.gradient(filter_activation, input_tensor)
    grads /= (tf.math.sqrt(tf.reduce_mean(tf.square(grads))) + 1e-5)
    return input_tensor + grads * LEARNING_RATE


print(f"\n3. Extracting the optimal motif for each of the {N_TOP_FILTERS} top filters ...")
learned_motifs = []
for filter_idx in top_filter_indices:
    input_img = tf.random.normal((1, 1280, 1))
    for _ in range(ACT_MAX_STEPS):
        input_img = run_activation_maximization(input_img, filter_idx)
    motif_vector = input_img.numpy().squeeze()
    learned_motifs.append(motif_vector)

learned_motifs = np.array(learned_motifs)

MOTIFS_PATH = os.path.join(OUTPUT_DIR, "learned_motifs.npy")
np.save(MOTIFS_PATH, learned_motifs)

print("\nStep 4 (CNN motif analysis) finished successfully.")
print(f"Learned motifs saved to:\n  {MOTIFS_PATH}")
