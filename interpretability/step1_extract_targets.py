#!/usr/bin/env python

import os
import pandas as pd

os.makedirs("step1", exist_ok=True)

TRAIN_DATA_PATH = "data/train_data.pkl"
GO_TERM = "GO:0008047"
OUTPUT_PATH = "step1/enzyme_activators.pkl"

df = pd.read_pickle(TRAIN_DATA_PATH)

mask = df["prop_annotations"].apply(lambda ann_list: GO_TERM in ann_list)
df_targets = df[mask].reset_index(drop=True)

print(f"Number of proteins annotated with {GO_TERM}: {len(df_targets)}")

df_targets.to_pickle(OUTPUT_PATH)
print(f"Filtered subset saved to: {OUTPUT_PATH}")
