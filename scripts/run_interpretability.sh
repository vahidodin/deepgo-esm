#!/usr/bin/env bash
# Run the full interpretability pipeline for the proposed CNN-motif method.
# Run from the repository root.
#
# Prerequisites (see data/README.md):
#   - data/model.h5, data/terms.pkl, data/train_data.pkl, data/train_data.fa
#   - data/esm_vecs.npy, data/esm_vecs_ids.pkl        (global ESM embeddings)
#   - data/pfam2ipr.tsv and a Diamond Pfam database (Pfam-A.full.dmnd)
#
# The per-residue ESM embeddings (step5/ig_tokens/<PROTEIN>_0.npz) are produced
# by step5_extract_esm_embeddings.py below.
set -euo pipefail

python interpretability/step1_extract_targets.py
python interpretability/step2_inspect_model.py
python interpretability/step3_predict_scores.py

# Extract global + per-residue ESM embeddings (writes step5/ig_tokens/*.npz)
python interpretability/step5_extract_esm_embeddings.py

# Proposed method: CNN filter motifs -> per-residue windows
python interpretability/step4a_cnn_motifs.py
python interpretability/step6a_cnn_windows.py

# Map top regions to Pfam/InterPro and evaluate
python interpretability/step7_pfam_diamond.py
python interpretability/step8a_extract_pfam.py
python interpretability/step8b_map_interpro.py
python interpretability/prepare_interpro_reference.py
python interpretability/step8c_evaluate.py
