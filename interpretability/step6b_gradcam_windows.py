#!/usr/bin/env python

import os

import numpy as np
import pandas as pd
from tqdm import tqdm

ATTR_PATH = "step4/gradcam_attributions.npy"
IDS_PATH = "step4/gradcam_protein_ids.csv"
PER_RES_DIR = "step5/ig_tokens"
OUT_IMPORTANCE_DIR = "step6/per_res_importance"
OUT_WINDOWS_DIR = "step6/top_windows"

WINDOW_SIZES = [5, 10, 25, 50, 100, 150, 200]
TOP_K = 400

os.makedirs(OUT_IMPORTANCE_DIR, exist_ok=True)
os.makedirs(OUT_WINDOWS_DIR, exist_ok=True)

if not os.path.isfile(ATTR_PATH) or not os.path.isfile(IDS_PATH):
    raise FileNotFoundError("Grad-CAM files from step 4 not found. Run step4b_gradcam.py first.")

gradcam_values = np.load(ATTR_PATH)
gradcam_ids = pd.read_csv(IDS_PATH)["proteins"].tolist()

for idx, pid in enumerate(tqdm(gradcam_ids, desc="Computing per-res importance")):
    npz_path = os.path.join(PER_RES_DIR, f"{pid}_0.npz")
    if not os.path.isfile(npz_path):
        continue

    data = np.load(npz_path)
    if "embedding" not in data:
        continue

    per_res_emb = data["embedding"]
    gradcam_vec = gradcam_values[idx]

    importance_vals = per_res_emb.dot(gradcam_vec)

    out_imp_path = os.path.join(OUT_IMPORTANCE_DIR, f"{pid}_importance.npy")
    np.save(out_imp_path, importance_vals)

for pid in tqdm(gradcam_ids, desc="Extracting top windows"):
    imp_path = os.path.join(OUT_IMPORTANCE_DIR, f"{pid}_importance.npy")
    if not os.path.isfile(imp_path):
        continue

    imp = np.load(imp_path)
    L = imp.shape[0]

    for W in WINDOW_SIZES:
        if L < W:
            sum_imp = float(imp.sum())
            top_windows = [(0, L - 1, sum_imp)]
        else:
            kernel = np.ones(W, dtype=np.float32)
            convolved = np.convolve(imp, kernel, mode="valid")
            top_indices = np.argsort(convolved)[-TOP_K:][::-1]

            top_windows = []
            for start in top_indices:
                end = start + W - 1
                sum_imp = float(convolved[start])
                top_windows.append((start, end, sum_imp))

        df_windows = pd.DataFrame(top_windows, columns=["start", "end", "sum_importance"])
        out_csv = os.path.join(OUT_WINDOWS_DIR, f"{pid}_top_windows_W{W}.csv")
        df_windows.to_csv(out_csv, index=False)

print("Step 6 (Grad-CAM windows) finished.")
