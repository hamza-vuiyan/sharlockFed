#!/usr/bin/env python3
"""Provenance-gate rerun: label CheXpert Plus core Findings text with frozen CheXbert.

Reads the CheXpert core cohort manifest and the CheXpert Plus metadata CSV
(read-only), extracts ``section_findings`` for the 3,199 core studies, runs the
same frozen CheXbert checkpoint/tokenizer/decision rule used for IU, and writes
harmonized labels plus agreement tables under SharlockFed only.

No report text is printed or written to any output.
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from chexbert_common import (  # noqa: E402
    ALL14_LABEL_COLUMNS,
    CONDITION_TO_LABEL_COLUMN,
    CONDITIONS,
    format_label,
    label_texts,
    load_model,
)

DATASETS_ROOT = Path("/home/amir/Desktop/Thesis/DataSets").resolve()
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORE_MANIFEST = DATASETS_ROOT / "data/manifests/chexpert_core_cohort.csv"
DEFAULT_CHEXPERT_CSV = Path("/home/amir/Desktop/Thesis/df_chexpert_plus_240401.csv")
DEFAULT_CHECKPOINT = PROJECT_ROOT / "pretrained/chexbert/chexbert.pth"
DEFAULT_TOKENIZER_DIR = PROJECT_ROOT / "pretrained/chexbert/bert-base-uncased"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports/chexbert_claim_comparison"
DEFAULT_SUPPLIED_ALL14 = (
    Path("/home/amir/Desktop/Thesis/Codes/SharlockV2/dataset/findings_fixed.json")
)
EXPECTED_CHECKPOINT_SHA256 = (
    "6550703c92d640e1e04d8105a7a185d76ece0f25fcbf033d292785bf22c0fde1"
)
EXPECTED_CORE_STUDIES = 3199
EXPECTED_SPLITS = {"train": 1919, "val": 480, "test": 800}
EXPECTED_TOTAL_MANIFEST_ROWS = 8000
EXPECTED_RESERVE_STUDIES = 4801

FIVE_FINDINGS = [
    ("Atelectasis", "label_atelectasis"),
    ("Cardiomegaly", "label_cardiomegaly"),
    ("Consolidation", "label_consolidation"),
    ("Edema", "label_edema"),
    ("Pleural Effusion", "label_pleural_effusion"),
]

LABEL_COLUMN_TO_CONDITION = {
    column: condition for condition, column in CONDITION_TO_LABEL_COLUMN.items()
}

HARMONIZED_COLUMNS = [
    "study_key",
    "patient_hash",
    "image_path",
    "cohort",
    "split",
    "findings_chars",
    *ALL14_LABEL_COLUMNS,
    "source_section",
    "extractor_name",
    "run_id",
]

STATES = ("present", "absent", "uncertain", "blank")
STATE_TO_VALUE = {
    "present": "1.0",
    "absent": "0.0",
    "uncertain": "-1.0",
    "blank": "",
}
VALUE_TO_STATE = {value: state for state, value in STATE_TO_VALUE.items()}

csv.field_size_limit(10_000_000)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_state(value) -> str:
    text = "" if value is None else str(value).strip()
    if text not in VALUE_TO_STATE:
        raise ValueError(f"Unexpected label state value: {text!r}")
    return VALUE_TO_STATE[text]


def json_state(value) -> str:
    if value is None:
        return "blank"
    return canonical_state(format_label(float(value)))


def read_core_manifest(path: Path):
    with path.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fieldnames = reader.fieldnames or []
        required = {
            "study_key",
            "patient_hash",
            "image_path",
            "cohort",
            "split",
            "findings_chars",
            *[column for _, column in FIVE_FINDINGS],
        }
        missing = sorted(required - set(fieldnames))
        if missing:
            raise ValueError(f"Core manifest missing columns: {missing}")
        rows = list(reader)
    if len(rows) != EXPECTED_TOTAL_MANIFEST_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_TOTAL_MANIFEST_ROWS} core+reserve manifest rows, "
            f"found {len(rows)}"
        )
    core_rows = [row for row in rows if (row.get("cohort") or "").strip() == "core"]
    reserve_rows = [row for row in rows if (row.get("cohort") or "").strip() == "reserve"]
    if len(core_rows) != EXPECTED_CORE_STUDIES:
        raise ValueError(
            f"Expected {EXPECTED_CORE_STUDIES} core studies, found {len(core_rows)}"
        )
    if len(reserve_rows) != EXPECTED_RESERVE_STUDIES:
        raise ValueError(
            f"Expected {EXPECTED_RESERVE_STUDIES} reserve studies, found {len(reserve_rows)}"
        )
    split_counts = collections.Counter(
        (row.get("split") or "").strip() for row in core_rows
    )
    if dict(split_counts) != EXPECTED_SPLITS:
        raise ValueError(
            f"Core split counts {dict(split_counts)} != expected {EXPECTED_SPLITS}"
        )
    study_keys = [row["study_key"] for row in core_rows]
    if len(set(study_keys)) != len(study_keys):
        raise ValueError("Duplicate study_key in core cohort rows")
    image_paths = [row["image_path"] for row in core_rows]
    if len(set(image_paths)) != len(image_paths):
        raise ValueError("Duplicate image_path in core cohort rows")
    for row in core_rows:
        for _, column in FIVE_FINDINGS:
            canonical_state(row.get(column))
    return core_rows, rows


def read_core_findings_text(csv_path: Path, core_rows):
    """Read section_findings text for core paths only; never print/store in outputs."""
    core_paths = {row["image_path"].strip() for row in core_rows}
    texts = {}
    with csv_path.open("r", newline="", encoding="utf-8", errors="replace") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        try:
            path_idx = header.index("path_to_image")
            findings_idx = header.index("section_findings")
        except ValueError as exc:
            raise ValueError("CheXpert CSV missing path_to_image/section_findings") from exc
        min_len = max(path_idx, findings_idx) + 1
        for row in reader:
            if len(row) < min_len:
                continue
            path_value = (row[path_idx] or "").strip()
            if path_value in core_paths:
                texts[path_value] = row[findings_idx] or ""
    missing = core_paths - set(texts)
    if missing:
        raise ValueError(f"Missing {len(missing)} core image paths in CheXpert CSV")
    empty = sum(1 for value in texts.values() if not value.strip())
    if empty:
        raise ValueError(f"{empty} core studies have empty section_findings text")
    return texts


def read_supplied_all14(jsonl_path: Path, core_rows):
    core_paths = {row["image_path"].strip() for row in core_rows}
    records = {}
    with jsonl_path.open("r", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            path_value = (record.get("path_to_image") or "").strip()
            if path_value in core_paths:
                records[path_value] = record
    missing = core_paths - set(records)
    if missing:
        raise ValueError(f"Missing {len(missing)} core paths in supplied all-14 JSONL")
    return records


def write_csv(path: Path, fieldnames, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def agreement_table(label_rows, supplied_values_by_key, harmonized_values_by_key,
                    findings_specs, key_field):
    rows = []
    matrix_rows = []
    for finding, label_column in findings_specs:
        supplied_counts = collections.Counter()
        harmonized_counts = collections.Counter()
        pairs = collections.Counter()
        matches = 0
        for key, supplied_record in supplied_values_by_key.items():
            supplied_state = supplied_record[label_column]
            harmonized_state = harmonized_values_by_key[key][label_column]
            supplied_counts[supplied_state] += 1
            harmonized_counts[harmonized_state] += 1
            pairs[(supplied_state, harmonized_state)] += 1
            if supplied_state == harmonized_state:
                matches += 1
        n = len(supplied_values_by_key)
        pct = 100.0 * matches / n if n else 0.0
        rows.append(
            {
                "finding": finding,
                "label_column": label_column,
                "n_studies": n,
                "supplied_present": supplied_counts["present"],
                "supplied_absent": supplied_counts["absent"],
                "supplied_uncertain": supplied_counts["uncertain"],
                "supplied_blank": supplied_counts["blank"],
                "harmonized_present": harmonized_counts["present"],
                "harmonized_absent": harmonized_counts["absent"],
                "harmonized_uncertain": harmonized_counts["uncertain"],
                "harmonized_blank": harmonized_counts["blank"],
                "exact_match": matches,
                "exact_4state_agreement_pct": f"{pct:.4f}",
            }
        )
        for supplied_state in STATES:
            for harmonized_state in STATES:
                matrix_rows.append(
                    {
                        "finding": finding,
                        "label_column": label_column,
                        "supplied_state": supplied_state,
                        "harmonized_state": harmonized_state,
                        "count": pairs[(supplied_state, harmonized_state)],
                    }
                )
    return rows, matrix_rows


def recompute_agreement_only(core_rows, output_dir: Path, supplied_all14_path: Path):
    """Recompute agreement CSVs from the saved harmonized labels (no model run)."""
    harmonized_path = output_dir / "chexpert_core_harmonized_labels.csv"
    if not harmonized_path.is_file():
        raise SystemExit(
            f"Error: harmonized labels not found: {harmonized_path}"
        )
    with harmonized_path.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fieldnames = reader.fieldnames or []
        harmonized_rows = list(reader)
    required = {"study_key", "patient_hash", "image_path", "split", "run_id", *ALL14_LABEL_COLUMNS}
    missing = sorted(required - set(fieldnames))
    if missing:
        raise ValueError(f"Harmonized labels missing columns: {missing}")
    if len(harmonized_rows) != EXPECTED_CORE_STUDIES:
        raise ValueError(
            f"Expected {EXPECTED_CORE_STUDIES} harmonized rows, found {len(harmonized_rows)}"
        )
    harm_by_key = {row["study_key"]: row for row in harmonized_rows}
    if len(harm_by_key) != len(harmonized_rows):
        raise ValueError("Duplicate study_key in harmonized labels")
    if set(harm_by_key) != {row["study_key"] for row in core_rows}:
        raise ValueError("Harmonized labels keys do not match core manifest")
    run_ids = {(row.get("run_id") or "").strip() for row in harmonized_rows}
    if len(run_ids) != 1 or "" in run_ids:
        raise ValueError("Harmonized labels need one non-empty run_id")
    harmonized_run_id = next(iter(run_ids))

    harmonized_all14_by_key = {}
    harmonized_five_by_key = {}
    for row in core_rows:
        harmonized_row = harm_by_key[row["study_key"]]
        if (harmonized_row.get("image_path") or "").strip() != (row.get("image_path") or "").strip():
            raise ValueError("Harmonized image_path differs from core manifest")
        if (harmonized_row.get("split") or "").strip() != (row.get("split") or "").strip():
            raise ValueError("Harmonized split differs from core manifest")
        states = {
            column: canonical_state(harmonized_row.get(column))
            for column in ALL14_LABEL_COLUMNS
        }
        harmonized_all14_by_key[row["study_key"]] = states
        harmonized_five_by_key[row["study_key"]] = {
            column: states[column] for _, column in FIVE_FINDINGS
        }

    supplied_five_by_key = {
        row["study_key"]: {
            column: canonical_state(row[column]) for _, column in FIVE_FINDINGS
        }
        for row in core_rows
    }
    supplied_all14_records = read_supplied_all14(supplied_all14_path, core_rows)
    supplied_all14_by_key = {}
    json_vs_manifest_mismatches = 0
    for row in core_rows:
        record = supplied_all14_records[row["image_path"].strip()]
        supplied_all14_by_key[row["study_key"]] = {
            CONDITION_TO_LABEL_COLUMN[condition]: json_state(record.get(condition))
            for condition in CONDITIONS
        }
        for condition in CONDITIONS:
            column = CONDITION_TO_LABEL_COLUMN[condition]
            supplied_state = supplied_all14_by_key[row["study_key"]][column]
            if column in {col for _, col in FIVE_FINDINGS}:
                if canonical_state(row[column]) != supplied_state:
                    json_vs_manifest_mismatches += 1
    if json_vs_manifest_mismatches:
        raise ValueError(
            "Supplied JSONL labels differ from core manifest labels in "
            f"{json_vs_manifest_mismatches} cells"
        )

    agreement_rows, matrix_rows = agreement_table(
        core_rows,
        supplied_five_by_key,
        harmonized_five_by_key,
        FIVE_FINDINGS,
        "study_key",
    )
    all14_specs = [
        (LABEL_COLUMN_TO_CONDITION[column], column) for column in ALL14_LABEL_COLUMNS
    ]
    all14_rows, _ = agreement_table(
        core_rows,
        supplied_all14_by_key,
        harmonized_all14_by_key,
        all14_specs,
        "study_key",
    )
    agreement_columns = [
        "finding",
        "label_column",
        "n_studies",
        "supplied_present",
        "supplied_absent",
        "supplied_uncertain",
        "supplied_blank",
        "harmonized_present",
        "harmonized_absent",
        "harmonized_uncertain",
        "harmonized_blank",
        "exact_match",
        "exact_4state_agreement_pct",
    ]
    agreement_path = output_dir / "chexpert_core_label_agreement.csv"
    matrix_path = output_dir / "chexpert_core_agreement_matrix.csv"
    all14_agreement_path = output_dir / "chexpert_core_label_agreement_all14.csv"
    write_csv(agreement_path, agreement_columns, agreement_rows)
    write_csv(
        matrix_path,
        ["finding", "label_column", "supplied_state", "harmonized_state", "count"],
        matrix_rows,
    )
    write_csv(all14_agreement_path, agreement_columns, all14_rows)

    metadata_path = output_dir / "harmonized_labels_metadata.json"
    metadata = {}
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["agreement_recomputed_utc"] = datetime.now(timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    metadata["agreement_5_findings"] = agreement_rows
    metadata["agreement_all14"] = all14_rows
    metadata["report_text_written"] = False
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Recomputed agreement from {harmonized_path} (run_id={harmonized_run_id})")
    print("Agreement with supplied labels (5 findings):")
    for row in agreement_rows:
        print(
            f"  {row['finding']:<18} matches={row['exact_match']}/{row['n_studies']} "
            f"agreement={row['exact_4state_agreement_pct']}%"
        )
    print("Agreement with supplied labels (all 14 heads):")
    for row in all14_rows:
        print(
            f"  {row['finding']:<28} matches={row['exact_match']}/{row['n_studies']} "
            f"agreement={row['exact_4state_agreement_pct']}%"
        )
    print(f"Wrote {agreement_path}")
    print(f"Wrote {matrix_path}")
    print(f"Wrote {all14_agreement_path}")
    print(f"Updated {metadata_path}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-manifest", default=str(DEFAULT_CORE_MANIFEST))
    parser.add_argument("--chexpert-csv", default=str(DEFAULT_CHEXPERT_CSV))
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--tokenizer-dir", default=str(DEFAULT_TOKENIZER_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--supplied-all14-json", default=str(DEFAULT_SUPPLIED_ALL14))
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--no-amp", action="store_true",
                        help="Disable mixed precision on CUDA (always off on CPU)")
    parser.add_argument("--expected-checkpoint-sha256",
                        default=EXPECTED_CHECKPOINT_SHA256)
    parser.add_argument(
        "--recompute-agreement-only",
        action="store_true",
        help="Recompute agreement CSVs from existing harmonized labels (no model run).",
    )
    args = parser.parse_args(argv)

    core_manifest_path = Path(os.path.expanduser(args.core_manifest))
    chexpert_csv_path = Path(os.path.expanduser(args.chexpert_csv))
    checkpoint_path = Path(os.path.expanduser(args.checkpoint))
    tokenizer_dir = Path(os.path.expanduser(args.tokenizer_dir))
    output_dir = Path(os.path.expanduser(args.output_dir)).resolve()
    supplied_all14_path = Path(os.path.expanduser(args.supplied_all14_json))

    # Never write into DataSets.
    if output_dir == DATASETS_ROOT or DATASETS_ROOT in output_dir.parents:
        raise SystemExit("Refusing to write output under DataSets")

    for name, path in (
        ("core manifest", core_manifest_path),
        ("CheXpert CSV", chexpert_csv_path),
        ("checkpoint", checkpoint_path),
        ("tokenizer vocab", tokenizer_dir / "vocab.txt"),
        ("tokenizer config", tokenizer_dir / "config.json"),
        ("supplied all14 JSONL", supplied_all14_path),
    ):
        if not path.is_file():
            raise SystemExit(f"Error: {name} not found: {path}")

    run_id = args.run_id or (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "_chexpert_core_chexbert_rerun"
    )

    checkpoint_sha256 = sha256_file(checkpoint_path)
    if checkpoint_sha256 != args.expected_checkpoint_sha256:
        raise SystemExit(
            "Error: checkpoint SHA-256 mismatch: "
            f"{checkpoint_sha256} != {args.expected_checkpoint_sha256}"
        )

    core_rows, all_rows = read_core_manifest(core_manifest_path)
    print(
        f"Core manifest rows: total={len(all_rows)} core={len(core_rows)} "
        f"reserve={len(all_rows) - len(core_rows)} "
        f"splits={dict(collections.Counter(r['split'] for r in core_rows))}"
    )

    if args.recompute_agreement_only:
        return recompute_agreement_only(core_rows, output_dir, supplied_all14_path)

    texts_by_path = read_core_findings_text(chexpert_csv_path, core_rows)
    texts = [texts_by_path[row["image_path"].strip()] for row in core_rows]
    print(
        "Findings text read for core studies: "
        f"{len(texts)}/{len(core_rows)} (non-empty={sum(1 for t in texts if t.strip())})"
    )

    model, tokenizer, device = load_model(checkpoint_path, tokenizer_dir)
    print(
        f"CheXbert device={device} batch_size={args.batch_size} "
        f"num_workers={args.num_workers} amp={not args.no_amp and device.type == 'cuda'}"
    )
    preds, elapsed = label_texts(
        texts,
        model,
        tokenizer,
        device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        amp=not args.no_amp,
        progress=True,
    )
    print(
        f"Labeled studies={len(preds)} total_time_sec={elapsed:.2f} "
        f"sec_per_report={(elapsed / len(preds) if preds else 0.0):.4f}"
    )

    # Determinism check on the first 20 core studies (all 14 heads).
    det_n = min(20, len(core_rows))
    det_preds, _ = label_texts(
        texts[:det_n],
        model,
        tokenizer,
        device,
        batch_size=max(1, det_n),
        num_workers=0,
        amp=not args.no_amp,
        progress=False,
    )
    det_mismatches = 0
    for pred, det_pred in zip(preds[:det_n], det_preds):
        for condition in CONDITIONS:
            if pred[condition] != det_pred[condition]:
                det_mismatches += 1
    print(
        f"Determinism re-label: n={det_n} mismatches={det_mismatches} "
        f"identical={'YES' if det_mismatches == 0 else 'NO'}"
    )
    if det_mismatches:
        raise SystemExit("Error: determinism check failed")

    harmonized_rows = []
    harmonized_by_key = {}
    for row, pred in zip(core_rows, preds):
        out = {
            "study_key": row["study_key"],
            "patient_hash": row["patient_hash"],
            "image_path": row["image_path"],
            "cohort": row["cohort"],
            "split": row["split"],
            "findings_chars": row["findings_chars"],
        }
        for condition in CONDITIONS:
            column = CONDITION_TO_LABEL_COLUMN[condition]
            out[column] = format_label(pred[condition])
        out["source_section"] = "findings"
        out["extractor_name"] = "chexbert_findings_argmax"
        out["run_id"] = run_id
        harmonized_rows.append(out)
        harmonized_by_key[row["study_key"]] = {
            column: out[column] for column in ALL14_LABEL_COLUMNS
        }

    # Supplied labels from the core cohort manifest (5 findings).
    supplied_five_by_key = {}
    for row in core_rows:
        supplied_five_by_key[row["study_key"]] = {
            column: canonical_state(row[column]) for _, column in FIVE_FINDINGS
        }
    harmonized_five_by_key = {
        key: {column: canonical_state(values[column]) for column in values}
        for key, values in harmonized_by_key.items()
    }
    harmonized_all14_by_key = {
        key: {column: canonical_state(value) for column, value in values.items()}
        for key, values in harmonized_by_key.items()
    }

    supplied_all14_records = read_supplied_all14(supplied_all14_path, core_rows)
    supplied_all14_by_key = {}
    json_vs_manifest_mismatches = 0
    for row in core_rows:
        record = supplied_all14_records[row["image_path"].strip()]
        supplied_all14_by_key[row["study_key"]] = {
            CONDITION_TO_LABEL_COLUMN[condition]: json_state(record.get(condition))
            for condition in CONDITIONS
        }
        for condition in CONDITIONS:
            column = CONDITION_TO_LABEL_COLUMN[condition]
            supplied_state = supplied_all14_by_key[row["study_key"]][column]
            if column in {col for _, col in FIVE_FINDINGS}:
                manifest_state = canonical_state(row[column])
                if manifest_state != supplied_state:
                    json_vs_manifest_mismatches += 1
            harmonized_state = harmonized_all14_by_key[row["study_key"]][column]
            if supplied_state not in STATES or harmonized_state not in STATES:
                raise ValueError("Unexpected label state")
    if json_vs_manifest_mismatches:
        raise ValueError(
            "Supplied JSONL labels differ from core manifest labels in "
            f"{json_vs_manifest_mismatches} cells"
        )

    agreement_rows, matrix_rows = agreement_table(
        core_rows,
        supplied_five_by_key,
        harmonized_five_by_key,
        FIVE_FINDINGS,
        "study_key",
    )
    all14_specs = [
        (LABEL_COLUMN_TO_CONDITION[column], column) for column in ALL14_LABEL_COLUMNS
    ]
    all14_rows, _ = agreement_table(
        core_rows,
        supplied_all14_by_key,
        harmonized_all14_by_key,
        all14_specs,
        "study_key",
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    harmonized_path = output_dir / "chexpert_core_harmonized_labels.csv"
    agreement_path = output_dir / "chexpert_core_label_agreement.csv"
    matrix_path = output_dir / "chexpert_core_agreement_matrix.csv"
    all14_agreement_path = output_dir / "chexpert_core_label_agreement_all14.csv"
    metadata_path = output_dir / "harmonized_labels_metadata.json"

    write_csv(harmonized_path, HARMONIZED_COLUMNS, harmonized_rows)
    agreement_columns = [
        "finding",
        "label_column",
        "n_studies",
        "supplied_present",
        "supplied_absent",
        "supplied_uncertain",
        "supplied_blank",
        "harmonized_present",
        "harmonized_absent",
        "harmonized_uncertain",
        "harmonized_blank",
        "exact_match",
        "exact_4state_agreement_pct",
    ]
    write_csv(agreement_path, agreement_columns, agreement_rows)
    write_csv(
        matrix_path,
        [
            "finding",
            "label_column",
            "supplied_state",
            "harmonized_state",
            "count",
        ],
        matrix_rows,
    )
    write_csv(all14_agreement_path, agreement_columns, all14_rows)

    metadata = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "purpose": "provenance-gate harmonized CheXbert rerun on CheXpert Plus core",
        "checkpoint": {
            "path": str(checkpoint_path),
            "size_bytes": checkpoint_path.stat().st_size,
            "sha256": checkpoint_sha256,
            "matches_expected_sha256": True,
        },
        "tokenizer_dir": str(tokenizer_dir),
        "core_manifest": {
            "path": str(core_manifest_path),
            "size_bytes": core_manifest_path.stat().st_size,
            "sha256": sha256_file(core_manifest_path),
            "md5": md5_file(core_manifest_path),
            "core_studies": len(core_rows),
            "splits": dict(collections.Counter(r["split"] for r in core_rows)),
        },
        "text_source": {
            "path": str(chexpert_csv_path),
            "size_bytes": chexpert_csv_path.stat().st_size,
            "sha256": sha256_file(chexpert_csv_path),
            "md5": md5_file(chexpert_csv_path),
            "section": "section_findings",
            "section_scope": "Findings only",
        },
        "supplied_all14_jsonl": {
            "path": str(supplied_all14_path),
            "size_bytes": supplied_all14_path.stat().st_size,
            "sha256": sha256_file(supplied_all14_path),
            "five_finding_cells_mismatching_core_manifest": json_vs_manifest_mismatches,
        },
        "labeler": {
            "decision_rule": "argmax over per-condition head logits",
            "class_mapping": {
                "0": "blank/null",
                "1": "1.0 positive/present",
                "2": "0.0 explicit negative/absent",
                "3": "-1.0 uncertain",
                "no_finding_0": "blank/null",
                "no_finding_1": "1.0",
            },
            "input_section": "findings",
            "extractor_name": "chexbert_findings_argmax",
        },
        "inference": {
            "device": str(device),
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "amp_requested": not args.no_amp,
            "amp_enabled": (not args.no_amp) and device.type == "cuda",
            "total_time_sec": round(elapsed, 3),
            "sec_per_report": round(elapsed / len(preds), 6) if preds else 0.0,
            "determinism_check_n": det_n,
            "determinism_mismatches": det_mismatches,
        },
        "outputs": {
            "harmonized_labels": str(harmonized_path),
            "agreement_5_findings": str(agreement_path),
            "agreement_matrix_5_findings": str(matrix_path),
            "agreement_all14": str(all14_agreement_path),
        },
        "report_text_written": False,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print("\nAgreement with supplied CheXpert labels (exact 4-state, 5 findings):")
    for row in agreement_rows:
        print(
            f"  {row['finding']:<18} n={row['n_studies']} "
            f"matches={row['exact_match']} "
            f"agreement={row['exact_4state_agreement_pct']}% "
            f"supplied(P/A/U/B)={row['supplied_present']}/{row['supplied_absent']}/"
            f"{row['supplied_uncertain']}/{row['supplied_blank']} "
            f"harmonized(P/A/U/B)={row['harmonized_present']}/{row['harmonized_absent']}/"
            f"{row['harmonized_uncertain']}/{row['harmonized_blank']}"
        )
    print("\nAgreement with supplied CheXpert labels (all 14 heads):")
    for row in all14_rows:
        print(
            f"  {row['finding']:<28} n={row['n_studies']} "
            f"matches={row['exact_match']} "
            f"agreement={row['exact_4state_agreement_pct']}%"
        )
    print(f"\nWrote harmonized labels: {harmonized_path}")
    print(f"Wrote agreement: {agreement_path}")
    print(f"Wrote agreement matrix: {matrix_path}")
    print(f"Wrote all-14 agreement: {all14_agreement_path}")
    print(f"Wrote metadata: {metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
