#!/usr/bin/env python3
"""Count the eligible CheXpert cohort: frontal + Findings, by split.

Counts only; never prints report text.
Usage: python count_chexpert_cohort.py /path/to/df_chexpert_plus_240401.csv
"""
import csv
import sys
from collections import Counter
from pathlib import Path

csv.field_size_limit(10_000_000)
path = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else None
if path is None or not path.is_file():
    raise SystemExit("Usage: python count_chexpert_cohort.py /path/to/df_chexpert_plus_240401.csv")

counts = Counter()
patients = {"train": set(), "valid": set()}
studies = {"train": set(), "valid": set()}

with path.open(newline="", encoding="utf-8", errors="replace") as f:
    for row in csv.DictReader(f):
        split = (row.get("split") or "").strip()
        frontal = (row.get("frontal_lateral") or "").strip() == "Frontal"
        findings = bool((row.get("section_findings") or "").strip())
        if frontal and findings and split in patients:
            counts[f"{split} frontal+findings rows"] += 1
            patients[split].add(row.get("deid_patient_id", ""))
            p = (row.get("path_to_image") or "").replace("\\", "/").split("/")
            if len(p) >= 3:
                studies[split].add("/".join(p[:3]))
            for col in ("age", "sex", "race", "ethnicity"):
                if (row.get(col) or "").strip():
                    counts[f"{split} eligible with {col}"] += 1

for split in ("train", "valid"):
    print(f"{split} frontal+findings rows:", counts[f"{split} frontal+findings rows"])
    print(f"{split} eligible unique patients:", len(patients[split]))
    print(f"{split} eligible unique studies:", len(studies[split]))
    for col in ("age", "sex", "race", "ethnicity"):
        print(f"{split} eligible with {col}:", counts[f"{split} eligible with {col}"])
