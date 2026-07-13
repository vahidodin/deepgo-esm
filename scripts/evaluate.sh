#!/usr/bin/env bash
# Compute Fmax, Smin and AUPR for each GO subontology.
# Requires data/predictions.pkl (produced by scripts/train.sh).
# Run from the repository root.
set -euo pipefail

mkdir -p results

for ONT in mf bp cc; do
    echo "=== Evaluating ontology: ${ONT} ==="
    python deepgoesm/evaluate.py \
        --test-data-file data/predictions.pkl \
        --ont "${ONT}"
done
