#!/usr/bin/env python3

import os
import sys
import ssl
import json
from time import sleep
from urllib import request
from urllib.error import HTTPError

BASE_URL = "https://www.ebi.ac.uk:443/interpro/api/entry/pfam/?page_size=200"
OUTPUT_TSV = "data/pfam2ipr.tsv"


def fetch_all_pfam_entries():
    context = ssl._create_unverified_context()
    next_url = BASE_URL
    results = []
    attempts = 0

    print("Downloading the Pfam entry list from the InterPro API ...")

    while next_url:
        try:
            req = request.Request(next_url, headers={"Accept": "application/json"})
            res = request.urlopen(req, context=context)
        except HTTPError as e:
            if e.code == 408 and attempts < 3:
                attempts += 1
                print(f"Timeout received ({attempts}/3), retrying after 60 seconds ...")
                sleep(60)
                continue
            else:
                sys.stderr.write(f"HTTP error: {e.code} at URL: {next_url}\n")
                raise

        payload = json.loads(res.read().decode())
        results.extend(payload.get("results", []))

        next_url = payload.get("next")
        attempts = 0

        if next_url:
            sleep(1)

    print(f"Download complete. Total entries: {len(results)}")
    return results


def extract_pfam2ipr_mappings(pfam_entries):
    mappings = []

    for item in pfam_entries:
        meta = item.get("metadata", {})
        pfam_base = meta.get("entry_ac") or meta.get("accession")
        if not pfam_base:
            continue

        xref_list = meta.get("xref_interpro") or meta.get("xref_interpro_list") or []

        for x in xref_list:
            ipr_id = x.get("id") or x.get("entry_ac") or x.get("accession")
            if ipr_id:
                mappings.append((pfam_base, ipr_id))

    return mappings


def write_tsv(mappings):
    os.makedirs(os.path.dirname(OUTPUT_TSV), exist_ok=True)
    with open(OUTPUT_TSV, "w") as out:
        for pfam_base, ipr_id in mappings:
            out.write(f"{pfam_base}\t{ipr_id}\n")
    print(f"Pfam->InterPro mapping written to:\n  {OUTPUT_TSV}")


if __name__ == "__main__":
    pfam_entries = fetch_all_pfam_entries()
    pfam2ipr_list = extract_pfam2ipr_mappings(pfam_entries)
    write_tsv(pfam2ipr_list)
