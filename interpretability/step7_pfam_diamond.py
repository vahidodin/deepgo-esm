#!/usr/bin/env python

import os
import glob
import subprocess

import pandas as pd
from Bio import SeqIO

print("--- Step 7: build region FASTA files and run Diamond ---")

TOP_WINDOWS_DIR = "step6_cnn/top_windows"
ALL_SEQS_FASTA = "data/train_data.fa"
DIAMOND_DB_PREFIX = "Pfam-A.full.dmnd"
WINDOW_SIZES = [10, 25, 50, 100, 150, 200]
OUTPUT_DIR = "step7"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("\n[Step 2]: cleaning old results from the step7 folder ...")
old_files = glob.glob(f"{OUTPUT_DIR}/*.fa") + glob.glob(f"{OUTPUT_DIR}/*.tsv")
if old_files:
    for f in old_files:
        os.remove(f)
    print(f"{len(old_files)} old files removed.")
else:
    print("No old files to clean.")

print("\n[Step 3]: loading source sequences from FASTA ...")
if not os.path.isfile(ALL_SEQS_FASTA):
    raise FileNotFoundError(f"Source FASTA file not found: {ALL_SEQS_FASTA}")
seq_dict = SeqIO.to_dict(SeqIO.parse(ALL_SEQS_FASTA, "fasta"))
print(f"{len(seq_dict)} sequences loaded.")

print(f"\n[Step 4]: checking input directory '{TOP_WINDOWS_DIR}' ...")
if not os.path.isdir(TOP_WINDOWS_DIR) or not os.listdir(TOP_WINDOWS_DIR):
    raise FileNotFoundError(
        f"Input directory '{TOP_WINDOWS_DIR}' is empty or missing. Run step6a_cnn_windows.py first.")
print("Input directory is valid.")

print("\n[Step 5]: main loop over window sizes ...")
for W in WINDOW_SIZES:
    print("\n" + "=" * 60)
    print(f"Processing window size: W={W}")
    print("=" * 60)

    fasta_records = []
    fasta_path = os.path.join(OUTPUT_DIR, f"top_regions_W{W}.fa")
    tsv_out = os.path.join(OUTPUT_DIR, f"pfam_top_regions_W{W}.tsv")

    csv_files = glob.glob(os.path.join(TOP_WINDOWS_DIR, f"*_top_windows_W{W}.csv"))

    if not csv_files:
        print(f"No window files found for W={W}. Skipping this window size.")
        continue

    print(f"Collecting regions from {len(csv_files)} protein files ...")
    for csv_path in csv_files:
        pid = os.path.basename(csv_path).replace(f"_top_windows_W{W}.csv", "")
        if pid not in seq_dict:
            continue

        df = pd.read_csv(csv_path)
        full_seq = str(seq_dict[pid].seq)

        for _, row in df.iterrows():
            start, end = int(row["start"]), int(row["end"])
            if start < 0:
                start = 0
            if end >= len(full_seq):
                end = len(full_seq) - 1
            if start > end:
                continue

            subseq = full_seq[start: end + 1]
            header = f">{pid}_{start}_{end}"
            fasta_records.append((header, subseq))

    if not fasta_records:
        print(f"No valid regions to build a FASTA file for W={W}.")
        continue

    with open(fasta_path, "w") as fasta_out:
        for header, subseq in fasta_records:
            fasta_out.write(f"{header}\n{subseq}\n")
    print(f"FASTA file with {len(fasta_records)} regions written to:\n  {fasta_path}")

    diamond_cmd = (
        f"diamond blastp "
        f"--query {fasta_path} "
        f"--db {DIAMOND_DB_PREFIX} "
        f"--evalue 1.0 "
        f"--max-target-seqs 5 "
        f"--outfmt 6 qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue bitscore "
        f"--out {tsv_out}"
    )

    print(f"\nRunning Diamond for W={W} ...")
    result = subprocess.run(diamond_cmd, shell=True, capture_output=True, text=True)

    if result.returncode != 0:
        print("\n!!! Diamond error !!!")
        print(f"Diamond failed with return code {result.returncode}.")
        print("\n--- executed command ---")
        print(diamond_cmd)
        print("\n--- Diamond stderr ---")
        print(result.stderr)
    else:
        print(f"Diamond results written to:\n  {tsv_out}")

print("\n--- Step 7 finished ---")
