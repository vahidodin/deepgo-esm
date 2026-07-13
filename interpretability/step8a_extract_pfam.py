#!/usr/bin/env python

import os
import pickle
from collections import defaultdict

import pandas as pd

PFAM_HITS_FILES = [
    "step7/pfam_top_regions_W10.tsv",
    "step7/pfam_top_regions_W25.tsv",
    "step7/pfam_top_regions_W50.tsv",
    "step7/pfam_top_regions_W100.tsv",
    "step7/pfam_top_regions_W200.tsv",
]

pfam_preds = defaultdict(set)


def parse_tsv(tsv_path):
    if not os.path.isfile(tsv_path):
        return
    df = pd.read_csv(
        tsv_path, sep="\t", header=None,
        names=[
            "qseqid", "sseqid", "pident", "length", "mismatch",
            "gapopen", "qstart", "qend", "sstart", "send",
            "evalue", "bitscore",
        ],
    )
    for _, row in df.iterrows():
        qseqid = row["qseqid"]
        pfam_with_ver = row["sseqid"]
        pfam_base = pfam_with_ver.split(".")[0]
        parts = qseqid.split("_")
        protein_id = "_".join(parts[:-2])
        pfam_preds[protein_id].add(pfam_base)


for tsv_path in PFAM_HITS_FILES:
    parse_tsv(tsv_path)

for pid, pfams in list(pfam_preds.items())[:10]:
    print(f"{pid}: {sorted(pfams)}")

os.makedirs("step8", exist_ok=True)
with open("step8/pfam_preds.pkl", "wb") as f:
    pickle.dump(dict(pfam_preds), f)

print("Step 8.1 finished: step8/pfam_preds.pkl created.")
