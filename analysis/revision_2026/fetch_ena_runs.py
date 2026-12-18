"""Fetch ENA run-level metadata for every BioProject in Table S1.

Output: revision/data/ena_runs_by_project.tsv (one row per run).
"""
import sys
import time
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

S1 = Path(sys.argv[1])
OUT = Path(sys.argv[2])
FIELDS = ",".join([
    "run_accession", "experiment_accession", "sample_accession", "secondary_sample_accession",
    "study_accession", "sample_alias", "run_alias", "library_layout", "library_strategy",
    "library_source", "instrument_model", "read_count", "base_count", "fastq_bytes",
])
URL = "https://www.ebi.ac.uk/ena/portal/api/filereport"

s1 = pd.read_excel(S1)
projects = sorted(set(s1["BioProject"].dropna().astype(str)))
frames = []
for p in projects:
    for attempt in range(3):
        r = requests.get(URL, params={"accession": p, "result": "read_run", "fields": FIELDS, "format": "tsv"}, timeout=120)
        if r.ok and r.text.strip():
            df = pd.read_csv(StringIO(r.text), sep="\t")
            df["query_project"] = p
            frames.append(df)
            print(f"{p}: {len(df)} runs", flush=True)
            break
        time.sleep(5)
    else:
        print(f"{p}: FAILED ({r.status_code})", flush=True)
runs = pd.concat(frames).drop_duplicates("run_accession")
runs.to_csv(OUT, sep="\t", index=False)
print("total runs:", len(runs))
