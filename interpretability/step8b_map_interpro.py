#!/usr/bin/env python

import os
import pickle
from collections import defaultdict

PFAM_PREDS_PKL = "step8/pfam_preds.pkl"
PFAM2IPR_TSV = "data/pfam2ipr.tsv"
IPR_PREDS_PKL = "step8/ipr_preds.pkl"

if not os.path.isfile(PFAM_PREDS_PKL):
    raise FileNotFoundError(f"{PFAM_PREDS_PKL} not found. Run step8a_extract_pfam.py first.")
if not os.path.isfile(PFAM2IPR_TSV):
    raise FileNotFoundError(f"{PFAM2IPR_TSV} not found. Place pfam2ipr.tsv in the data folder.")

with open(PFAM_PREDS_PKL, "rb") as f:
    pfam_preds = pickle.load(f)

pfam2ipr = defaultdict(set)
with open(PFAM2IPR_TSV) as f:
    for line in f:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        pf, ipr = line.split("\t")
        pfam2ipr[pf].add(ipr)

ipr_preds = {}
for pid, pfams in pfam_preds.items():
    ipr_set = set()
    for pf in pfams:
        if pf in pfam2ipr:
            ipr_set.update(pfam2ipr[pf])
    ipr_preds[pid] = ipr_set

os.makedirs("step8", exist_ok=True)
with open(IPR_PREDS_PKL, "wb") as f:
    pickle.dump(ipr_preds, f)

print("Step 8.2 finished: step8/ipr_preds.pkl created.")
