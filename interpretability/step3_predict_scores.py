#!/usr/bin/env python

import os
import pickle

import numpy as np
import pandas as pd
import tensorflow as tf
import tensorflow.keras.backend as K
from tensorflow.keras.models import load_model

os.makedirs("step3", exist_ok=True)

GO_TERM = "GO:0008047"

MODEL_PATH = os.path.join("data", "model.h5")
if not os.path.isfile(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")


def focal_loss(alpha: float = 0.12, gamma: float = 1.5):
    def _loss(y_true, y_pred):
        y_true = K.cast(y_true, tf.float32)
        y_pred = K.clip(y_pred, 1e-7, 1 - 1e-7)
        pt = tf.where(K.equal(y_true, 1), y_pred, 1 - y_pred)
        w = tf.where(K.equal(y_true, 1), alpha, 1 - alpha)
        return K.mean(w * K.pow(1 - pt, gamma) * K.binary_crossentropy(y_true, y_pred), axis=-1)
    return _loss


model = load_model(MODEL_PATH, custom_objects={"focal_loss": focal_loss}, compile=False)
print("Model loaded.")

STEP1_PATH = os.path.join("step1", "enzyme_activators.pkl")
if not os.path.isfile(STEP1_PATH):
    raise FileNotFoundError(f"step1 output not found: {STEP1_PATH}")

df_targets = pd.read_pickle(STEP1_PATH)
protein_ids = df_targets["proteins"].tolist()
print(f"Number of filtered proteins: {len(protein_ids)}")

ESM_VEC_NPY = os.path.join("data", "esm_vecs.npy")
ESM_IDS_PKL = os.path.join("data", "esm_vecs_ids.pkl")

if not os.path.isfile(ESM_VEC_NPY) or not os.path.isfile(ESM_IDS_PKL):
    raise FileNotFoundError("ESM embedding files not found (data/esm_vecs.npy or data/esm_vecs_ids.pkl).")

ESM_VECS = np.load(ESM_VEC_NPY)
ESM_IDS = pickle.load(open(ESM_IDS_PKL, "rb"))
ID2IDX = {pid: idx for idx, pid in enumerate(ESM_IDS)}

TERMS_PKL = os.path.join("data", "terms.pkl")
if not os.path.isfile(TERMS_PKL):
    raise FileNotFoundError(f"terms.pkl not found: {TERMS_PKL}")

terms_df = pd.read_pickle(TERMS_PKL)
all_terms = terms_df["terms"].values.flatten().tolist()
if GO_TERM not in all_terms:
    raise ValueError(f"Class {GO_TERM} not found in the model term list.")

go_index = all_terms.index(GO_TERM)
print(f"Index of {GO_TERM} in the model output: {go_index}")

missing_proteins = [pid for pid in protein_ids if pid not in ID2IDX]
if missing_proteins:
    print(f"{len(missing_proteins)} proteins have no ESM embedding and will be dropped.")
    protein_ids = [pid for pid in protein_ids if pid in ID2IDX]

n = len(protein_ids)
FEAT_DIM = ESM_VECS.shape[1]
X = np.zeros((n, FEAT_DIM), dtype=np.float32)

for i, pid in enumerate(protein_ids):
    X[i, :] = ESM_VECS[ID2IDX[pid]]

X = X.reshape((n, FEAT_DIM, 1))
print(f"Built input matrix X with shape {X.shape} for prediction.")

batch_size = 128
preds_all = model.predict(X, batch_size=batch_size, verbose=1)
scores = preds_all[:, go_index]

df_scores = pd.DataFrame({
    "proteins": protein_ids,
    "score_GO_0008047": scores,
})

OUTPUT_CSV = os.path.join("step3", "enzyme_activator_scores.csv")
df_scores.to_csv(OUTPUT_CSV, index=False)
print(f"Scores written to: {OUTPUT_CSV}")

OUTPUT_PKL = os.path.join("step3", "enzyme_activator_scores.pkl")
df_scores.to_pickle(OUTPUT_PKL)
print(f"Scores written to: {OUTPUT_PKL}")
