# Interpretable Protein Function Prediction with ESM Embeddings

Protein function prediction from sequence using **ESM protein-language-model
embeddings** with a **1D-CNN → MLP** classifier trained with **focal loss**,
plus an **interpretability pipeline** that maps the model's decisions back to
individual residues and validates them against Pfam/InterPro domains.

This repository accompanies an MSc thesis and is built on top of the
[DeepGOPlus](https://github.com/bio-ontology-research-group/deepgoplus)
framework.

---

## Table of contents

- [Overview](#overview)
- [Method](#method)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Data](#data)
- [Usage](#usage)
- [Interpretability pipeline](#interpretability-pipeline)
- [Results](#results)
- [Citation](#citation)
- [License and acknowledgements](#license-and-acknowledgements)

---

## Overview

Predicting Gene Ontology (GO) terms for a protein is a large-scale,
hierarchical, highly class-imbalanced multi-label problem. This project:

1. Replaces the one-hot sequence encoding of DeepGOPlus with **global ESM
   embeddings** as the model input.
2. Adds a **1D-CNN front end** before the MLP classifier to capture local
   patterns in the embedding space.
3. Trains with **focal loss** to counteract severe class imbalance.
4. Provides a **quantitative interpretability pipeline**: attribution methods
   are mapped to per-residue importance scores, converted into candidate
   sequence regions, and evaluated against known Pfam/InterPro domains.

The interpretability case study focuses on the GO term
`GO:0008047` (*enzyme activator activity*).

## Method

### Model architecture

```
ESM embedding (1280-d)  ->  reshape (1280, 1)
   -> Conv1D(256, k=9, ReLU) -> MaxPool(2)
   -> Conv1D(128, k=5, ReLU) -> MaxPool(2)
   -> Flatten -> Dropout
   -> Dense(512, ReLU) -> Dropout
   -> Residual block (Dense-Dense + Add + LayerNorm)
   -> Gated Linear Unit (Dense * sigmoid-gate)
   -> Dense(n_classes, sigmoid)
```

The model is defined in [`deepgoesm/model.py`](deepgoesm/model.py). Final
predictions can optionally be combined with a Diamond BLASTp
sequence-similarity baseline (see [`deepgoesm/evaluate.py`](deepgoesm/evaluate.py)),
following the DeepGOPlus score-combination scheme with per-ontology `alpha`
weights stored in [`metadata/last_release.json`](metadata/last_release.json).

### Loss

Focal loss is used for every output unit to focus learning on hard,
rare-positive labels. The implementation is a binary-cross-entropy variant
with a modulating factor `(1 - p_t)^gamma` and a class-balancing weight
`alpha`.

### Interpretability

Three attribution strategies are implemented and compared:

| Variant | Attribution | Residue mapping | Files |
|---------|-------------|-----------------|-------|
| **Proposed** | CNN filter **activation-maximization motifs** | cosine similarity between each motif and per-residue ESM embeddings | `step4a_cnn_motifs.py`, `step6a_cnn_windows.py` |
| Baseline | **Grad-CAM** (absolute input gradients) | dot product with per-residue embeddings | `step4b_gradcam.py`, `step6b_gradcam_windows.py` |
| Alternative | **Raw input gradients** | cosine similarity with per-residue embeddings | `step4c_raw_gradients.py`, `step6c_raw_windows.py` |

For every variant the most important residues are turned into fixed-size
sequence windows, aligned against Pfam with Diamond, mapped to InterPro, and
scored against the reference InterPro annotations.

## Repository structure

```
protein-function-esm-interpretability/
├── deepgoesm/                     # Core library: model, training, evaluation, data prep
│   ├── model.py                   # ESM -> CNN -> MLP model + focal loss + train/predict CLI
│   ├── evaluate.py                # Fmax / Smin / AUPR evaluation (+ Diamond combination)
│   ├── prepare_dataset.py         # Build train/test splits and the term list
│   ├── export_fasta.py            # Export sequences to FASTA (for Diamond)
│   ├── dataset_stats.py           # Dataset statistics per ontology
│   ├── utils.py                   # GO ontology parsing + helpers
│   └── aminoacids.py              # Amino-acid encodings / physicochemical properties
├── interpretability/              # Step-by-step interpretability pipeline
│   ├── step1_extract_targets.py   # Filter proteins annotated with GO:0008047
│   ├── step2_inspect_model.py     # Load model and dump its architecture
│   ├── step3_predict_scores.py    # Predict GO:0008047 scores for the target proteins
│   ├── step5_extract_esm_embeddings.py  # Global + per-residue ESM embeddings
│   ├── step4a_cnn_motifs.py       # (Proposed) CNN filter motifs
│   ├── step4b_gradcam.py          # (Baseline) Grad-CAM attributions
│   ├── step4c_raw_gradients.py    # (Alternative) raw input gradients
│   ├── step6a_cnn_windows.py      # (Proposed) motif -> residue windows
│   ├── step6b_gradcam_windows.py  # (Baseline) Grad-CAM -> residue windows
│   ├── step6c_raw_windows.py      # (Alternative) raw gradients -> residue windows
│   ├── step7_pfam_diamond.py      # Build region FASTA and run Diamond vs Pfam
│   ├── step8a_extract_pfam.py     # Aggregate Pfam hits per protein
│   ├── step8b_map_interpro.py     # Map Pfam -> InterPro
│   ├── step8c_evaluate.py         # Protein-centric precision / recall / F1
│   ├── prepare_interpro_reference.py  # Build the InterPro ground truth
│   └── generate_pfam2ipr.py       # Download the Pfam -> InterPro mapping
├── scripts/                       # Convenience shell entry points
├── docker/                        # Dockerfile (Python + Diamond)
├── metadata/last_release.json     # Score-combination alpha weights
├── data/README.md                 # How to obtain / regenerate every data file
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

> **Note on intermediate outputs.** All scripts are meant to be executed **from
> the repository root**. The interpretability scripts read and write
> intermediate artifacts using relative paths such as `data/`, `step1/`,
> `step4_cnn/`, `step5/ig_tokens/`, etc. These `stepN/` directories are created
> automatically and are git-ignored.

## Installation

```bash
git clone https://github.com/vahidodin/deepgo-esm.git
cd deepgo-esm

python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

The training stack targets **TensorFlow 2.3.1 (GPU)** with CUDA 10.1, matching
the environment the models were trained in. [Diamond](https://github.com/bbuchfink/diamond)
must be available on the `PATH` for the similarity baseline and the Pfam search.

A ready-to-use container is provided:

```bash
docker build -t deepgoesm -f docker/Dockerfile .
docker run --rm -it -v "$PWD:/app" deepgoesm
```

## Data

No datasets or model weights are committed to the repository. See
[`data/README.md`](data/README.md) for the complete list of required files and
instructions on how to download or regenerate each of them, including the
global and per-residue **ESM embeddings**.

## Usage

Run everything from the repository root.

### 1. Prepare the dataset

```bash
python deepgoesm/prepare_dataset.py      # -> data/train_data.pkl, data/test_data.pkl, data/terms.pkl
python deepgoesm/export_fasta.py         # -> data/*.fa
python deepgoesm/dataset_stats.py -o mf  # dataset statistics
```

### 2. Train the model

```bash
bash scripts/train.sh
# or:
python deepgoesm/model.py --batch-size 128 --epochs 15
```

### 3. Evaluate (Fmax / Smin / AUPR)

```bash
bash scripts/evaluate.sh
# or, per ontology:
python deepgoesm/evaluate.py --test-data-file data/predictions.pkl --ont mf
```

## Interpretability pipeline

The proposed method can be run end to end with:

```bash
bash scripts/run_interpretability.sh
```

Or step by step (proposed variant):

```bash
python interpretability/step1_extract_targets.py
python interpretability/step2_inspect_model.py
python interpretability/step3_predict_scores.py
python interpretability/step5_extract_esm_embeddings.py
python interpretability/step4a_cnn_motifs.py
python interpretability/step6a_cnn_windows.py
python interpretability/step7_pfam_diamond.py
python interpretability/step8a_extract_pfam.py
python interpretability/step8b_map_interpro.py
python interpretability/prepare_interpro_reference.py
python interpretability/step8c_evaluate.py
```

Swap `step4a`/`step6a` for `step4b`/`step6b` (Grad-CAM) or `step4c`/`step6c`
(raw gradients) to reproduce the baseline comparisons.

## Results

Representative numbers from the thesis experiments (Molecular Function,
time-delayed evaluation). See the thesis for the full protocol.

### Function prediction

| Input representation | Architecture | Fmax | AUPR |
|----------------------|--------------|------|------|
| One-hot | 1D-CNN (DeepGOPlus baseline) | 0.470 | — |
| Global ESM | CNN → MLP (proposed) | **0.485** | **0.476** |

### Interpretability (residue-level, vs Pfam/InterPro)

| Method | F1 |
|--------|----|
| **Proposed (CNN motifs + cosine similarity)** | **0.549** |

> Numbers depend on the exact GO/Swiss-Prot release, the ESM checkpoint and the
> chosen hyperparameters. Regenerate the data as described in
> [`data/README.md`](data/README.md) to reproduce them.

## Citation

If you use this code, please cite the thesis and the underlying tools. A
machine-readable citation is provided in [`CITATION.cff`](CITATION.cff).

This work builds on:

- Kulmanov & Hoehndorf, *DeepGOPlus: improved protein function prediction from
  sequence*, Bioinformatics, 2020.
- Lin et al., *Evolutionary-scale prediction of atomic-level protein structure
  with a language model* (ESM-2), Science, 2023.

## License and acknowledgements

Released under the [BSD 3-Clause License](LICENSE). The core prediction and
evaluation code derives from DeepGOPlus (© Bio-Ontology Research Group); the
ESM-embedding input, focal-loss training and interpretability pipeline are
contributions of this thesis.
