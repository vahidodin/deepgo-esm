#!/usr/bin/env python

import os
import pickle

import pandas as pd

TRAIN_PKL = "data/train_data.pkl"
OUTPUT_PKL = "data/uniprot_interpro_annotations.pkl"

if not os.path.isfile(TRAIN_PKL):
    raise FileNotFoundError(f"{TRAIN_PKL} not found. Make sure the previous steps have been run.")

df = pd.read_pickle(TRAIN_PKL)

required_cols = {"proteins", "interpros"}
missing = required_cols - set(df.columns)
if missing:
    raise KeyError(f"Missing columns in {TRAIN_PKL}: {missing}")

uniprot_ipr = {}
for _, row in df.iterrows():
    pid = row["proteins"]
    ipr_field = row["interpros"]
    if isinstance(ipr_field, list):
        uniprot_ipr[pid] = ipr_field
    else:
        try:
            uniprot_ipr[pid] = eval(ipr_field)
        except Exception:
            uniprot_ipr[pid] = []

os.makedirs(os.path.dirname(OUTPUT_PKL), exist_ok=True)
with open(OUTPUT_PKL, "wb") as f:
    pickle.dump(uniprot_ipr, f)

print(f"Reference InterPro annotation file created:\n   {OUTPUT_PKL}")
