#!/usr/bin/env python

import os

import numpy as np
import pandas as pd
from tqdm import tqdm

ATTR_PATH = "step4_alt/grad_attributions_raw.npy"
IDS_PATH = "step4_alt/grad_protein_ids.csv"
PER_RES_DIR = "step5/ig_tokens"
OUT_WINDOWS_DIR = "step6_alt/top_windows"

WINDOW_SIZES = [10, 25, 50, 100]
TOP_K = 600

os.makedirs(OUT_WINDOWS_DIR, exist_ok=True)

if not os.path.isfile(ATTR_PATH) or not os.path.isfile(IDS_PATH):
    raise FileNotFoundError("Output files from step4c not found. Run step4c_raw_gradients.py first.")

grad_vectors = np.load(ATTR_PATH)
protein_ids = pd.read_csv(IDS_PATH)["proteins"].tolist()


def cosine_similarity(v1, v2):
    v2_norm = np.linalg.norm(v2)
    if v2_norm == 0:
        return np.zeros(v1.shape[0])
    v1_norm = np.linalg.norm(v1, axis=1)
    v1_norm[v1_norm == 0] = 1e-7
    return np.dot(v1, v2) / (v1_norm * v2_norm)


for idx, pid in enumerate(tqdm(protein_ids, desc="Extracting top windows from peaks")):
    npz_path = os.path.join(PER_RES_DIR, f"{pid}_0.npz")
    if not os.path.isfile(npz_path):
        continue

    per_res_emb = np.load(npz_path)["embedding"]
    grad_vec = grad_vectors[idx]

    if per_res_emb.shape[0] == 0:
        continue

    importance_scores = cosine_similarity(per_res_emb, grad_vec)

    num_peaks = min(TOP_K, len(importance_scores))
    top_indices = np.argsort(importance_scores)[-num_peaks:][::-1]

    for W in WINDOW_SIZES:
        top_windows = []
        seq_len = len(importance_scores)

        for peak_idx in top_indices:
            start = peak_idx - (W // 2)
            end = start + W - 1

            if start < 0:
                start = 0
            if end >= seq_len:
                end = seq_len - 1

            is_duplicate = False
            for s, e, _ in top_windows:
                if s == start and e == end:
                    is_duplicate = True
                    break
            if not is_duplicate:
                sum_imp = np.sum(importance_scores[start:end + 1])
                top_windows.append((start, end, float(sum_imp)))

        df_windows = pd.DataFrame(top_windows, columns=["start", "end", "sum_importance"])
        out_csv = os.path.join(OUT_WINDOWS_DIR, f"{pid}_top_windows_W{W}.csv")
        df_windows.to_csv(out_csv, index=False)

print(f"Step 6 (raw-gradient windows) finished. Output in {OUT_WINDOWS_DIR}")
