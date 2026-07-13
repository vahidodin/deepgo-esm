#!/usr/bin/env python

import os

import numpy as np
import pandas as pd
from tqdm import tqdm

MOTIFS_PATH = "step4_cnn/learned_motifs.npy"
PROTEIN_IDS_PATH = "step3/enzyme_activator_scores.csv"
PER_RES_DIR = "step5/ig_tokens"

OUTPUT_DIR = "step6_cnn"
WINDOWS_SUBDIR = os.path.join(OUTPUT_DIR, "top_windows")
os.makedirs(WINDOWS_SUBDIR, exist_ok=True)

WINDOW_SIZES = [10, 25, 50, 100]
TOP_K_RESIDUES = 400

print("1. Loading input data ...")
if not os.path.isfile(MOTIFS_PATH):
    raise FileNotFoundError(f"Motif file not found: {MOTIFS_PATH}. Run step4a_cnn_motifs.py first.")
learned_motifs = np.load(MOTIFS_PATH)

protein_ids = pd.read_csv(PROTEIN_IDS_PATH)["proteins"].tolist()


def cosine_similarity(v1, v2_matrix):
    v1_norm = np.linalg.norm(v1)
    if v1_norm == 0:
        return np.zeros(v2_matrix.shape[0])
    v2_norm = np.linalg.norm(v2_matrix, axis=1)
    v2_norm[v2_norm == 0] = 1e-7
    return np.dot(v2_matrix, v1) / (v2_norm * v1_norm)


print("\n2. Scanning motifs and extracting windows ...")
for pid in tqdm(protein_ids, desc="Processing Proteins"):
    npz_path = os.path.join(PER_RES_DIR, f"{pid}_0.npz")
    if not os.path.isfile(npz_path):
        continue

    per_res_emb = np.load(npz_path)["embedding"]
    if per_res_emb.shape[0] == 0:
        continue

    all_sims = [cosine_similarity(motif, per_res_emb) for motif in learned_motifs]
    importance_scores = np.max(np.array(all_sims), axis=0)

    num_peaks = min(TOP_K_RESIDUES, len(importance_scores))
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

            is_duplicate = any(s == start and e == end for s, e, _ in top_windows)
            if not is_duplicate:
                sum_imp = np.sum(importance_scores[start:end + 1])
                top_windows.append((start, end, float(sum_imp)))

        df_windows = pd.DataFrame(top_windows, columns=["start", "end", "sum_importance"])
        out_csv = os.path.join(WINDOWS_SUBDIR, f"{pid}_top_windows_W{W}.csv")
        df_windows.to_csv(out_csv, index=False)

print("\nStep 6 (CNN motif windows) finished successfully.")
print(f"Top windows saved to:\n  {WINDOWS_SUBDIR}")
