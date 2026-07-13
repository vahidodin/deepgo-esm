#!/usr/bin/env python

import os
import pickle

import numpy as np
import pandas as pd
import torch
import esm
from Bio import SeqIO
from tqdm import tqdm

STEP1_PKL = "step1/enzyme_activators.pkl"
TRAIN_FASTA = "data/train_data.fa"

OUT_GLOBAL_NPY = "data/esm_vecs_ext.npy"
OUT_GLOBAL_IDS = "data/esm_vecs_ext_ids.pkl"

PER_RES_DIR = "step5/ig_tokens"
os.makedirs(PER_RES_DIR, exist_ok=True)

MODEL_NAME = "esm2_t33_650M_UR50D"
REP_LAYER = 33
BATCH_SIZE = 2

if not os.path.isfile(STEP1_PKL):
    raise FileNotFoundError(f"{STEP1_PKL} not found. Run step1_extract_targets.py first.")

df_targets = pd.read_pickle(STEP1_PKL)
protein_ids = df_targets["proteins"].tolist()
print(f"Number of target proteins to embed: {len(protein_ids)}")

if not os.path.isfile(TRAIN_FASTA):
    raise FileNotFoundError(f"Source FASTA file not found: {TRAIN_FASTA}")

seq_dict = SeqIO.to_dict(SeqIO.parse(TRAIN_FASTA, "fasta"))

records = []
for pid in protein_ids:
    if pid not in seq_dict:
        print(f"Sequence for {pid} not found in FASTA; skipping.")
        continue
    seq = str(seq_dict[pid].seq)
    records.append((pid, seq))
print(f"Number of sequences after dropping missing ones: {len(records)}")

print(f"Loading {MODEL_NAME} model ...")
model, alphabet = esm.pretrained.load_model_and_alphabet(MODEL_NAME)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.eval().to(device)
batch_converter = alphabet.get_batch_converter()

global_vecs = []
global_ids = []

for i in tqdm(range(0, len(records), BATCH_SIZE), desc="Extracting ESM embeddings"):
    batch = records[i: i + BATCH_SIZE]
    batch_labels, batch_strs, batch_tokens = batch_converter(batch)
    batch_tokens = batch_tokens.to(device)

    with torch.no_grad():
        out = model(batch_tokens, repr_layers=[REP_LAYER], return_contacts=False)
    reps = out["representations"][REP_LAYER].cpu().numpy()

    for (pid, seq), rep, tok in zip(batch, reps, batch_tokens):
        length = (tok != alphabet.padding_idx).sum().item()
        per_res_emb = rep[1: length - 1]

        out_path = os.path.join(PER_RES_DIR, f"{pid}_0.npz")
        np.savez_compressed(out_path, embedding=per_res_emb.astype(np.float32))

        global_vec = per_res_emb.mean(axis=0)
        global_vecs.append(global_vec)
        global_ids.append(pid)

    del batch_tokens, out, reps
    torch.cuda.empty_cache()

global_vecs = np.stack(global_vecs, axis=0)
np.save(OUT_GLOBAL_NPY, global_vecs)
with open(OUT_GLOBAL_IDS, "wb") as f:
    pickle.dump(global_ids, f)

print(f"Global vectors saved to:\n  {OUT_GLOBAL_NPY} (shape={global_vecs.shape})")
print(f"Protein IDs saved to:\n  {OUT_GLOBAL_IDS}")
print(f"Per-residue NPZ files saved to:\n  {PER_RES_DIR}/*")
