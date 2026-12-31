#!/usr/bin/env python3
"""Read-only verification of df_chexpert_plus_240401.csv.

Prints counts only; never prints report text.
Usage: python verify_chexpert_csv.py /path/to/df_chexpert_plus_240401.csv
"""
import csv
import sys
from collections import Counter
from pathlib import Path

csv.field_size_limit(10_000_000)

path = Path(sys.argv[1]).expanduser()
if not path.is_file():
    raise SystemExit(f"NOT FOUND: {path}")

rows = 0
nonempty = Counter()
split_counts = Counter()
frontal_counts = Counter()
path_prefix_counts = Counter()
patients = set()

with path.open(newline="", encoding="utf-8", errors="replace") as f:
    reader = csv.DictReader(f)
    columns = reader.fieldnames or []
    print("columns:", columns)
    split_col = next((c for c in columns if c.lower() in {"split", "partition", "dataset_split"}), None)
    frontal_col = next((c for c in columns if "frontal" in c.lower() or c.lower() in {"view", "view_position"}), None)
    patient_col = next((c for c in columns if "patient" in c.lower() and "id" in c.lower()), None)
    image_col = next((c for c in columns if "path" in c.lower() and "image" in c.lower()), None)
    print("detected split column:", split_col)
    print("detected frontal/view column:", frontal_col)
    print("detected patient column:", patient_col)
    print("detected image path column:", image_col)

    for row in reader:
        rows += 1
        for col in ("report", "section_findings", "section_impression"):
            if col in row and row[col] and row[col].strip():
                nonempty[col] += 1
        if split_col:
            split_counts[(row.get(split_col) or "").strip()] += 1
            if row.get("section_findings", "").strip():
                split_counts[f"{(row.get(split_col) or '').strip()} + findings"] += 1
        if frontal_col:
            frontal_counts[(row.get(frontal_col) or "").strip()] += 1
        if patient_col and row.get(patient_col):
            patients.add(row[patient_col].strip())
        if image_col and row.get(image_col):
            p = row[image_col].strip().replace("\\", "/")
            path_prefix_counts[p.split("/")[0]] += 1

print("rows:", rows)
for col in ("report", "section_findings", "section_impression"):
    print(f"non-empty {col}:", nonempty[col])
if split_counts:
    print("split counts:", dict(split_counts))
if frontal_counts:
    print("frontal/view counts:", dict(frontal_counts))
if patients:
    print("unique patients:", len(patients))
if path_prefix_counts:
    print("image path first-component counts:", dict(path_prefix_counts.most_common(10)))
