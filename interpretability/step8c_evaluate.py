#!/usr/bin/env python

import os
import pickle

import pandas as pd

IPR_PREDS_PKL = "step8/ipr_preds.pkl"
REF_IPR_PKL = "data/uniprot_interpro_annotations.pkl"
OUTPUT_METRICS_CSV = "step8/protein_centric_metrics.csv"

if not os.path.isfile(IPR_PREDS_PKL):
    raise FileNotFoundError(f"{IPR_PREDS_PKL} not found. Run step8b_map_interpro.py first.")
if not os.path.isfile(REF_IPR_PKL):
    raise FileNotFoundError(f"{REF_IPR_PKL} not found. Make sure the reference annotation exists.")

with open(IPR_PREDS_PKL, "rb") as f:
    ipr_preds = pickle.load(f)

with open(REF_IPR_PKL, "rb") as f:
    ref_ipr = pickle.load(f)

common_proteins = sorted(set(ipr_preds.keys()) & set(ref_ipr.keys()))

if not common_proteins:
    raise RuntimeError("No protein in the intersection of ipr_preds and ref_ipr.")


def compute_metrics(true_set, pred_set):
    tp = len(true_set & pred_set)
    fp = len(pred_set - true_set)
    fn = len(true_set - pred_set)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    if (precision + recall) > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0
    return precision, recall, f1


rows = []
for pid in common_proteins:
    true_set = set(ref_ipr.get(pid, []))
    pred_set = ipr_preds.get(pid, set())

    prec, rec, f1 = compute_metrics(true_set, pred_set)
    rows.append({
        "protein_id": pid,
        "n_true_ipr": len(true_set),
        "n_pred_ipr": len(pred_set),
        "precision": prec,
        "recall": rec,
        "f1": f1,
    })

os.makedirs(os.path.dirname(OUTPUT_METRICS_CSV), exist_ok=True)
df_metrics = pd.DataFrame(rows)
df_metrics.to_csv(OUTPUT_METRICS_CSV, index=False)

mean_prec = df_metrics["precision"].mean()
mean_recall = df_metrics["recall"].mean()
mean_f1 = df_metrics["f1"].mean()

print("---- protein-centric results (mean over common proteins) ----")
print(f"Precision (mean over {len(common_proteins)} proteins): {mean_prec:.3f}")
print(f"Recall    (mean over {len(common_proteins)} proteins): {mean_recall:.3f}")
print(f"F1-score  (mean over {len(common_proteins)} proteins): {mean_f1:.3f}")
print(f"\nMetrics written to:\n  {OUTPUT_METRICS_CSV}")
