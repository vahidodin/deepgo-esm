#!/usr/bin/env bash
# Train the ESM -> 1D-CNN -> MLP model and write predictions on the test set.
# Run from the repository root.
set -euo pipefail

python deepgoesm/model.py \
    --go-file data/go.obo \
    --train-data-file data/train_data.pkl \
    --test-data-file data/test_data.pkl \
    --terms-file data/terms.pkl \
    --model-file data/model.h5 \
    --out-file data/predictions.pkl \
    --batch-size 128 \
    --epochs 15
