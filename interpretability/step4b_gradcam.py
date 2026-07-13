#!/usr/bin/env python

import os

import numpy as np
import pandas as pd
import tensorflow as tf
import tensorflow.keras.backend as K
from tensorflow.keras.models import load_model

GO_TERM = "GO:0008047"


def focal_loss(alpha=0.12, gamma=1.5):
    def _loss(y_true, y_pred):
        y_true = K.cast(y_true, tf.float32)
        y_pred = K.clip(y_pred, 1e-7, 1 - 1e-7)
        pt = tf.where(K.equal(y_true, 1), y_pred, 1 - y_pred)
        w = tf.where(K.equal(y_true, 1), alpha, 1 - alpha)
        return K.mean(w * K.pow(1 - pt, gamma) * K.binary_crossentropy(y_true, y_pred), axis=-1)
    return _loss


MODEL_PATH = "data/model.h5"
if not os.path.isfile(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
model = load_model(MODEL_PATH, custom_objects={"focal_loss": focal_loss}, compile=False)
print("Model loaded.")

df_scores = pd.read_csv("step3/enzyme_activator_scores.csv")
protein_ids = df_scores["proteins"].tolist()

ESM_VECS = np.load("data/esm_vecs.npy")
ESM_IDS = pd.read_pickle("data/esm_vecs_ids.pkl")
ID2IDX = {pid: idx for idx, pid in enumerate(ESM_IDS)}

X_list = []
valid_ids = []
for pid in protein_ids:
    if pid in ID2IDX:
        X_list.append(ESM_VECS[ID2IDX[pid]])
        valid_ids.append(pid)

X = np.stack(X_list, axis=0).astype(np.float32)
FEAT_DIM = X.shape[1]
X = X.reshape((-1, FEAT_DIM, 1))
print(f"Built input matrix X with shape {X.shape} for Grad-CAM.")

terms = pd.read_pickle("data/terms.pkl")["terms"].values.flatten().tolist()
go_index = terms.index(GO_TERM)
print(f"Index of {GO_TERM} in the model output: {go_index}")


@tf.function
def get_gradcam(input_tensor, target_index):
    with tf.GradientTape() as tape:
        tape.watch(input_tensor)
        preds = model(input_tensor, training=False)[:, target_index]
    grads = tape.gradient(preds, input_tensor)
    return grads


attributions = []
for i in range(X.shape[0]):
    x_input = tf.convert_to_tensor(X[i:i + 1], dtype=tf.float32)
    grads = get_gradcam(x_input, go_index).numpy()[0]
    attr = np.abs(grads[:, 0])
    attributions.append(attr)

attributions = np.stack(attributions, axis=0)

os.makedirs("step4", exist_ok=True)
np.save("step4/gradcam_attributions.npy", attributions)
pd.DataFrame({"proteins": valid_ids}).to_csv(
    "step4/gradcam_protein_ids.csv", index=False)

print("Grad-CAM attributions computed and saved to step4/")
