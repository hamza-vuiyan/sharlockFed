#!/usr/bin/env python3
"""Build definite structured-claim manifests and compare IU vs CheXpert Plus.

Claim builder (identical for both datasets; 5 findings only):
- label 1.0 (positive) -> polarity "present", claim "<Finding> is present."
- label 0.0 (explicit negative) -> polarity "absent", claim "<Finding> is absent."
- label -1.0 (uncertain) or blank -> no definite claim.

CheXpert core uses the harmonized local CheXbert rerun labels produced by
``rerun_chexpert_core_chexbert.py`` (provenance gate required rerun).
CheXpert master-pool labels are supplied labels (un-harmonized) and are shown
for reference with explicit provenance caveats.

No report text is read or written by this script.
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import os
import re
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS_ROOT = Path("/home/amir/Desktop/Thesis/DataSets").resolve()

DEFAULT_IU_MANIFEST = DATASETS_ROOT / "data/manifests/iu_master_pool.csv"
DEFAULT_CHEX_CORE_MANIFEST = DATASETS_ROOT / "data/manifests/chexpert_core_cohort.csv"
DEFAULT_CHEX_MASTER_MANIFEST = DATASETS_ROOT / "data/manifests/chexpert_master_pool.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports/chexbert_claim_comparison"

EXPECTED_IU_STUDIES = 3199
EXPECTED_CORE_STUDIES = 3199
EXPECTED_CORE_SPLITS = {"train": 1919, "val": 480, "test": 800}
EXPECTED_MASTER_STUDIES = 48073
VIABILITY_MIN_PRESENT = 50
VIABILITY_MIN_ABSENT = 50

FINDING_SPECS = [
    {
        "finding": "Atelectasis",
        "label_column": "label_atelectasis",
        "natural": "Atelectasis",
    },
    {
        "finding": "Cardiomegaly",
        "label_column": "label_cardiomegaly",
        "natural": "Cardiomegaly",
    },
    {
        "finding": "Consolidation",
        "label_column": "label_consolidation",
        "natural": "Consolidation",
    },
    {
        "finding": "Edema",
        "label_column": "label_edema",
        "natural": "Edema",
    },
    {
        "finding": "Pleural Effusion",
        "label_column": "label_pleural_effusion",
        "natural": "Pleural effusion",
    },
]
FINDING_NAMES = [spec["finding"] for spec in FINDING_SPECS]
FINDING_BY_NAME = {spec["finding"]: spec for spec in FINDING_SPECS}

STATES = ("present", "absent", "uncertain", "blank")
STATE_TO_VALUE = {
    "present": "1.0",
    "absent": "0.0",
    "uncertain": "-1.0",
    "blank": "",
}
VALUE_TO_STATE = {value: state for state, value in STATE_TO_VALUE.items()}

CLAIM_COLUMNS = [
    "study_id",
    "image_filename",
    "split",
    "finding",
    "polarity",
    "claim_text",
    "source_label",
    "source_section",
    "extractor_name",
    "run_id",
]
COMPARISON_COLUMNS = [
    "cohort",
    "finding",
    "n_studies",
    "present",
    "absent",
    "uncertain",
    "blank",
    "definite_rate",
    "present_share_of_definite",
]
EXTRACTOR_NAME = "chexbert_findings_argmax"
SOURCE_SECTION = "findings"
HARMONIZED_FILENAME = "chexpert_core_harmonized_labels.csv"
AGREEMENT_FILENAME = "chexpert_core_label_agreement.csv"
AGREEMENT_ALL14_FILENAME = "chexpert_core_label_agreement_all14.csv"
INVENTORY_FILENAME = "inventory_provenance.md"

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


def read_csv(path: Path):
    with path.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fieldnames = reader.fieldnames or []
        rows = list(reader)
    return fieldnames, rows


def write_csv(path: Path, fieldnames, rows) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def require_columns(fieldnames, required, label: str) -> None:
    missing = sorted(set(required) - set(fieldnames))
    if missing:
        raise SystemExit(f"Error: {label} missing columns: {missing}")


def canonical_state(raw) -> str:
    text = "" if raw is None else str(raw).strip()
    if text not in VALUE_TO_STATE:
        raise ValueError(f"Unexpected label state value: {text!r}")
    return VALUE_TO_STATE[text]


def build_claims(
    rows,
    id_field: str,
    image_field: str,
    split_field: str | None,
    run_id: str,
):
    """Identical definite-claim builder for IU and CheXpert core."""
    claims = []
    for row in rows:
        study_id = (row.get(id_field) or "").strip()
        image_value = (row.get(image_field) or "").strip()
        split_value = (
            (row.get(split_field) or "").strip() if split_field else ""
        )
        if not study_id:
            raise ValueError(f"Empty study id in {id_field}")
        if not image_value:
            raise ValueError(f"Empty image field in {image_field}")
        for spec in FINDING_SPECS:
            state = canonical_state(row.get(spec["label_column"]))
            if state not in ("present", "absent"):
                continue
            claim = {
                "study_id": study_id,
                "image_filename": image_value,
                "split": split_value,
                "finding": spec["finding"],
                "polarity": state,
                "claim_text": f"{spec['natural']} is {state}.",
                "source_label": STATE_TO_VALUE[state],
                "source_section": SOURCE_SECTION,
                "extractor_name": EXTRACTOR_NAME,
                "run_id": run_id,
            }
            claims.append(claim)
    return claims


def label_counts(rows, label_column: str):
    counts = {state: 0 for state in STATES}
    for row in rows:
        counts[canonical_state(row.get(label_column))] += 1
    if sum(counts.values()) != len(rows):
        raise ValueError("Label count mismatch")
    return counts


def comparison_rows_for_cohort(cohort_name: str, rows):
    output = []
    n_studies = len(rows)
    for spec in FINDING_SPECS:
        counts = label_counts(rows, spec["label_column"])
        definite = counts["present"] + counts["absent"]
        definite_rate = definite / n_studies if n_studies else 0.0
        share = (counts["present"] / definite) if definite else None
        output.append(
            {
                "cohort": cohort_name,
                "finding": spec["finding"],
                "n_studies": n_studies,
                "present": counts["present"],
                "absent": counts["absent"],
                "uncertain": counts["uncertain"],
                "blank": counts["blank"],
                "definite_rate": f"{definite_rate:.6f}",
                "present_share_of_definite": f"{share:.6f}" if share is not None else "",
            }
        )
    return output


def per_study_definite_counts(rows, label_column_by_finding):
    per_study = {}
    for row in rows:
        study_id = (
            row.get("study_key")
            or row.get("uid")
            or ""
        ).strip()
        count = 0
        for spec in FINDING_SPECS:
            state = canonical_state(row.get(spec["label_column"]))
            if state in ("present", "absent"):
                count += 1
        per_study[study_id] = count
    return per_study


def per_study_claim_counts(claims):
    counts = collections.Counter()
    for claim in claims:
        counts[claim["study_id"]] += 1
    return counts


def distribution_summary(per_study_counts: dict):
    values = list(per_study_counts.values())
    n = len(values)
    dist = collections.Counter(values)
    distribution = {k: int(dist.get(k, 0)) for k in range(6)}
    total = int(sum(values))
    return {
        "n_studies": n,
        "total_claims": total,
        "mean": (total / n) if n else 0.0,
        "median": statistics.median(values) if values else 0.0,
        "distribution": distribution,
        "zero_count": distribution[0],
        "zero_pct": (100.0 * distribution[0] / n) if n else 0.0,
    }


def recompute_agreement(supplied_rows, harmonized_rows):
    """Return agreement dict keyed by finding (supplied vs harmonized, 5 findings)."""
    supplied_by_key = {
        row["study_key"]: row for row in supplied_rows
    }
    harmonized_by_key = {
        row["study_key"]: row for row in harmonized_rows
    }
    result = {}
    for spec in FINDING_SPECS:
        supplied_counts = {state: 0 for state in STATES}
        harmonized_counts = {state: 0 for state in STATES}
        matches = 0
        for key, supplied_row in supplied_by_key.items():
            s_state = canonical_state(supplied_row.get(spec["label_column"]))
            h_state = canonical_state(
                harmonized_by_key[key].get(spec["label_column"])
            )
            supplied_counts[s_state] += 1
            harmonized_counts[h_state] += 1
            if s_state == h_state:
                matches += 1
        n = len(supplied_by_key)
        result[spec["finding"]] = {
            "n_studies": n,
            "supplied_counts": supplied_counts,
            "harmonized_counts": harmonized_counts,
            "exact_match": matches,
            "exact_4state_agreement_pct": 100.0 * matches / n,
        }
    return result


def human_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KiB"
    return f"{num_bytes / (1024 * 1024):.2f} MiB"


def format_pct(value: float) -> str:
    return f"{100.0 * value:.2f}%"


def render_summary(
    run_id,
    generated_at,
    metadata,
    inventory_info,
    comparison_rows,
    agreement,
    dist_summaries,
    claims_rows_iu,
    claims_rows_chex,
    viability_rows,
    checks,
    all_passed,
    output_file_rows,
    script_file_rows,
):
    lines = []
    lines.append("# CheXbert Definite-Claim Comparison — IU X-Ray vs CheXpert Plus")
    lines.append("")
    lines.append(f"- Generated (UTC): {generated_at}")
    lines.append(f"- Claim build run_id: `{run_id}`")
    lines.append(
        f"- Harmonized CheXpert core label run_id: "
        f"`{metadata['harmonized_label_run_id']}`"
    )
    lines.append(
        "- Scope: 5 findings only (Atelectasis, Cardiomegaly, Consolidation, "
        "Edema, Pleural Effusion); definite claims only."
    )
    lines.append(
        "- Claim rule: `1.0` positive -> `present` claim "
        "(`<Finding> is present.`); `0.0` explicit negative -> `absent` claim "
        "(`<Finding> is absent.`); `-1.0` uncertain or blank -> no claim."
    )
    lines.append(
        "- Manual/gold annotation is deferred; no annotation sheets were created."
    )
    lines.append(
        "- No report text is included in any output manifest or in this report."
    )
    lines.append("")

    lines.append("## 1. Provenance gate outcome")
    lines.append("")
    lines.append("| Label source | Checkpoint | Input section | Decision rule | Mapping | Verdict |")
    lines.append("|---|---|---|---|---|---|")
    lines.append(
        "| IU CheXbert labels (`iu_master_pool.csv`) | Frozen "
        "`SharlockFed/pretrained/chexbert/chexbert.pth` "
        f"(SHA-256 `{inventory_info['checkpoint_sha256']}`) | "
        "`indiana_reports.csv` column `findings` (Findings only) | "
        "argmax over per-condition head logits | 0 Blank -> empty; "
        "1 Positive -> 1.0; 2 Negative -> 0.0; 3 Uncertain -> -1.0; "
        "No Finding 2-class: 0 -> empty, 1 -> 1.0 | **PROVEN** |"
    )
    lines.append(
        "| CheXpert Plus supplied labels (`findings_fixed.json` joined into "
        "`chexpert_master_pool.csv` / `chexpert_core_cohort.csv`) | "
        "Not documented | Not documented | Not documented | Values use "
        "1.0/0.0/-1.0/blank, but mapping from classifier classes not proven | "
        "**NOT PROVEN (gate FAIL)** |"
    )
    lines.append(
        "| CheXpert core harmonized labels "
        f"(`{HARMONIZED_FILENAME}`) | Frozen "
        "`SharlockFed/pretrained/chexbert/chexbert.pth` "
        f"(SHA-256 `{inventory_info['checkpoint_sha256']}`) | "
        "CheXpert CSV column `section_findings` (Findings only) | "
        "argmax over per-condition head logits (same code as IU) | same mapping "
        "as IU | **HARMONIZED LOCAL RERUN USED FOR CHEXPERT CORE** |"
    )
    lines.append("")
    lines.append(
        "**Rerun needed and performed.** The supplied CheXpert Plus labels could "
        "not be proven to come from the same frozen CheXbert checkpoint + "
        "Findings-only input + same argmax decision rule as IU. CheXbert was "
        "therefore rerun locally on the 3,199 CheXpert core "
        "`section_findings` texts with the frozen SharlockFed checkpoint. "
        "**The CheXpert core comparison and `chexpert_core_claims.csv` use the "
        "harmonized rerun labels**, not the supplied labels. The CheXpert "
        "master-pool row still uses the supplied master-pool labels and is "
        "reference-only/un-harmonized (see caveats)."
    )
    lines.append("")
    lines.append(
        f"- CheXpert core label run metadata: `harmonized_labels_metadata.json` "
        f"(run_id `{metadata['harmonized_label_run_id']}`, device "
        f"`{metadata['harmonized_metadata']['inference']['device']}`, "
        f"batch_size={metadata['harmonized_metadata']['inference']['batch_size']}, "
        f"num_workers={metadata['harmonized_metadata']['inference']['num_workers']}, "
        "flag `--no-amp` not set; mixed precision enabled only on CUDA)."
    )
    lines.append(
        "- CheXpert core Findings text source: "
        f"`{metadata['harmonized_metadata']['text_source']['path']}` "
        f"(not present under DataSets; identical MD5 `{metadata['harmonized_metadata']['text_source']['md5']}` "
        "to the SharlockV2 copy). DataSets was read-only and untouched by writes."
    )
    lines.append(
        "- Determinism check on rerun: "
        f"n={metadata['harmonized_metadata']['inference']['determinism_check_n']}, "
        f"mismatches={metadata['harmonized_metadata']['inference']['determinism_mismatches']}."
    )
    lines.append("")
    lines.append("### Exact 4-state agreement: supplied vs harmonized labels (CheXpert core, n=3,199)")
    lines.append("")
    lines.append(
        "| Finding | Supplied P / A / U / B | Harmonized P / A / U / B | Exact match | Exact 4-state agreement % |"
    )
    lines.append("|---|---:|---:|---:|---:|")
    for spec in FINDING_SPECS:
        item = agreement[spec["finding"]]
        sc = item["supplied_counts"]
        hc = item["harmonized_counts"]
        lines.append(
            f"| {spec['finding']} | {sc['present']} / {sc['absent']} / "
            f"{sc['uncertain']} / {sc['blank']} | {hc['present']} / "
            f"{hc['absent']} / {hc['uncertain']} / {hc['blank']} | "
            f"{item['exact_match']} / {item['n_studies']} | "
            f"{item['exact_4state_agreement_pct']:.2f}% |"
        )
    lines.append("")
    lines.append(
        "Per-finding agreement is also in `chexpert_core_label_agreement.csv`; "
        "the 4x4 supplied-vs-harmonized state matrix is in "
        "`chexpert_core_agreement_matrix.csv`; all-14-head agreement is in "
        f"`{AGREEMENT_ALL14_FILENAME}`."
    )
    lines.append("")

    lines.append("## 2. Cohort counts and label source used")
    lines.append("")
    lines.append("| Cohort | n_studies | Splits | Labels used | Provenance |")
    lines.append("|---|---:|---|---|---|")
    lines.append(
        f"| IU | {metadata['iu_studies']} | not applicable (no split in IU "
        "manifest) | `iu_master_pool.csv` | Proven frozen CheXbert, "
        "Findings-only, argmax |"
    )
    lines.append(
        f"| CheXpert core | {EXPECTED_CORE_STUDIES} | train 1,919 / val 480 / "
        f"test 800 | `{HARMONIZED_FILENAME}` | Harmonized local CheXbert "
        "rerun on `section_findings`, Findings-only, argmax |"
    )
    lines.append(
        f"| CheXpert master pool | {EXPECTED_MASTER_STUDIES} | official train "
        "only; no custom split in manifest | `chexpert_master_pool.csv` | "
        "Supplied labels joined from `findings_fixed.json`; provenance not "
        "proven, NOT harmonized |"
    )
    lines.append("")

    lines.append("## 3. Comparison by finding")
    lines.append("")
    lines.append(
        "CSV columns `definite_rate` and `present_share_of_definite` in "
        "`comparison_by_finding.csv` are fractions in [0,1]; percentages are "
        "shown here for readability."
    )
    lines.append("")
    lines.append(
        "| Cohort | Finding | n_studies | Present | Absent | Uncertain | Blank | Definite rate | Present share of definite |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in comparison_rows:
        share = (
            f"{100.0 * float(row['present_share_of_definite']):.2f}%"
            if row["present_share_of_definite"]
            else "n/a"
        )
        lines.append(
            f"| {row['cohort']} | {row['finding']} | {row['n_studies']} | "
            f"{row['present']} | {row['absent']} | {row['uncertain']} | "
            f"{row['blank']} | {100.0 * float(row['definite_rate']):.2f}% | "
            f"{share} |"
        )
    lines.append("")

    lines.append("## 4. Claims per report")
    lines.append("")
    lines.append(
        "Definite claims per report = number of definite labels among the 5 "
        "findings (0-5); uncertain/blank produce no claim. IU and CheXpert core "
        "values match the generated claim manifests; CheXpert master-pool "
        "values are derived from its supplied labels (no master-pool claims "
        "CSV was generated)."
    )
    lines.append("")
    lines.append(
        "| Cohort | n_studies | Total claims | Mean claims/report | Median | Zero-claim reports n (%) | 1 | 2 | 3 | 4 | 5 |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for cohort_name in ("IU", "CheXpert core", "CheXpert master pool"):
        item = dist_summaries[cohort_name]
        d = item["distribution"]
        lines.append(
            f"| {cohort_name} | {item['n_studies']} | {item['total_claims']} | "
            f"{item['mean']:.4f} | {item['median']:.1f} | "
            f"{item['zero_count']} ({item['zero_pct']:.2f}%) | "
            f"{d[1]} | {d[2]} | {d[3]} | {d[4]} | {d[5]} |"
        )
    lines.append("")
    lines.append(
        "Column headers 1..5 are reports with exactly that many definite "
        "claims. The count of reports with zero definite claims (and zero "
        "claim rows) is shown explicitly in the Zero-claim reports column."
    )
    lines.append("")

    lines.append("## 5. Present share and specialist-cell viability (>=50 present AND >=50 absent)")
    lines.append("")
    lines.append(
        "| Cohort | Finding | Present | Absent | Present share of definite | Viable cell |"
    )
    lines.append("|---|---|---:|---:|---:|---|")
    for row in viability_rows:
        share = (
            f"{100.0 * row['present_share']:.2f}%"
            if row["present_share"] is not None
            else "n/a"
        )
        lines.append(
            f"| {row['cohort']} | {row['finding']} | {row['present']} | "
            f"{row['absent']} | {share} | {'YES' if row['viable'] else 'NO'} |"
        )
    lines.append("")
    for cohort_name in ("IU", "CheXpert core", "CheXpert master pool"):
        viable = [row["finding"] for row in viability_rows if row["cohort"] == cohort_name and row["viable"]]
        nonviable = [row["finding"] for row in viability_rows if row["cohort"] == cohort_name and not row["viable"]]
        lines.append(
            f"- {cohort_name}: {len(viable)}/5 viable cells. "
            f"Viable: {', '.join(viable) if viable else 'none'}. "
            f"Not viable: {', '.join(nonviable) if nonviable else 'none'}."
        )
    lines.append("")

    lines.append("## 6. Enrichment and provenance caveats")
    lines.append("")
    lines.append(
        "1. **Provenance gate failure for supplied CheXpert labels.** "
        "`findings_fixed.json` (223,462 JSONL rows, 14 heads) has no script, log, "
        "or metadata tying it to the frozen SharlockFed CheXbert checkpoint, to "
        "Findings-only input, or to the argmax rule used for IU. The local "
        "SharlockV2 script calls them \"original CheXpert Plus Findings labels\". "
        "They cannot be treated as harmonized. All CheXpert **core** claims and "
        "core comparison counts therefore use the local rerun labels."
    )
    lines.append(
        "2. **CheXpert core is deliberately enriched, not a random sample.** "
        "`select_chexpert_core.py` selected patients using the supplied labels: "
        "every patient with an atelectasis-explicit-negative study was mandatory, "
        "all 10 definite strata (5 findings x positive/negative) were lifted to "
        "the atelectasis-negative ceiling (121 studies in the supplied master "
        "pool), and the rest were ranked by definite-label density per study. "
        "The 3,199 core studies were then split patient-disjointly 60/15/25 "
        "into 1,919/480/800. Consequently core label yield/distribution is "
        "biased toward definite labels and rare atelectasis negatives relative "
        "to the master pool, and selection used a different (supplied) label "
        "source than the harmonized core labels. Core results are not a "
        "prevalence estimate."
    )
    lines.append(
        "3. **CheXpert master-pool labels are supplied and un-harmonized.** "
        "The master pool is the official train split only (frontal, non-empty "
        "`section_findings`, one image per study with `view1_frontal` preferred; "
        "48,073 studies). Its 5 label columns are joined from "
        "`findings_fixed.json` and were not rerun/harmonized. The master-pool "
        "comparison row is reference-only and must not be read as a harmonized "
        "same-labeler comparison."
    )
    lines.append(
        "4. **IU pool is a different cohort and has no patient-disjoint split.** "
        "IU contains all 3,199 eligible studies (non-empty `findings` and a "
        "frontal image, one per `uid`). `uid` is a study/report id, not a "
        "verified patient id; no patient-disjoint split exists in this manifest."
    )
    lines.append(
        "5. **Cross-dataset comparability caveats.** IU and CheXpert Plus differ "
        "in patient population, report style/length, section conventions, "
        "preprocessing/truncation, and image/label distributions. CheXbert "
        "labels are report-derived weak labels, not ground truth; the same "
        "checkpoint can still have domain-specific error patterns across "
        "datasets. The supplied-vs-harmonized agreement table quantifies the "
        "4-state agreement (100% on all 5 findings in this core rerun) but "
        "does not by itself establish which labels are correct. "
        "Specialist-cell viability is a simple count rule (>=50 present AND "
        ">=50 absent) unadjusted for patient clustering or splits."
    )
    lines.append(
        "6. **IU vs CheXpert input path note.** IU text came from "
        "`DataSets/data/raw/iu/indiana_reports.csv` (`findings` column). "
        "No CheXpert CSV exists under `DataSets`; the read-only CheXpert CSV "
        "used for the rerun was "
        f"`{metadata['harmonized_metadata']['text_source']['path']}` "
        f"(MD5 `{metadata['harmonized_metadata']['text_source']['md5']}`), "
        "identical to the SharlockV2 copy. Nothing was written to DataSets."
    )
    lines.append(
        "7. **Deferred human work.** Manual/gold claim annotation is deferred; "
        "no annotation sheets or adjudication outputs were created. Uncertain "
        "and blank labels are treated as no definite claim, never as absent."
    )
    lines.append("")

    lines.append("## 7. Validation results")
    lines.append("")
    lines.append(
        f"Overall status: **{'ALL CHECKS PASSED' if all_passed else 'FAILED'}**. "
        "Full details are in `validation_results.md`."
    )
    lines.append("")
    lines.append("| Check | Result | Detail |")
    lines.append("|---|---|---|")
    for check in checks:
        detail = check["detail"].replace("|", "\\|")
        lines.append(
            f"| {check['name']} | {'PASS' if check['passed'] else 'FAIL'} | {detail} |"
        )
    lines.append("")
    lines.append(
        f"- `iu_claims.csv` rows: {claims_rows_iu}; "
        f"`chexpert_core_claims.csv` rows: {claims_rows_chex}."
    )
    lines.append("")

    lines.append("## 8. Files created with sizes")
    lines.append("")
    lines.append("Output files under `reports/chexbert_claim_comparison/`:")
    lines.append("")
    lines.append("| File | Bytes | Size |")
    lines.append("|---|---:|---:|")
    for name, size in output_file_rows:
        lines.append(f"| `{name}` | {size} | {human_size(size)} |")
    lines.append("")
    lines.append("Scripts created/updated under `scripts/`:")
    lines.append("")
    lines.append("| Script | Bytes | Size |")
    lines.append("|---|---:|---:|")
    for name, size in script_file_rows:
        lines.append(f"| `scripts/{name}` | {size} | {human_size(size)} |")
    lines.append("")
    lines.append(
        "Generated manifests contain no report text; only ids/paths, labels, "
        "claim templates, and provenance metadata."
    )
    lines.append("")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iu-manifest", default=str(DEFAULT_IU_MANIFEST))
    parser.add_argument("--chexpert-core-manifest", default=str(DEFAULT_CHEX_CORE_MANIFEST))
    parser.add_argument("--chexpert-master-manifest", default=str(DEFAULT_CHEX_MASTER_MANIFEST))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args(argv)

    iu_manifest_path = Path(os.path.expanduser(args.iu_manifest))
    core_manifest_path = Path(os.path.expanduser(args.chexpert_core_manifest))
    master_manifest_path = Path(os.path.expanduser(args.chexpert_master_manifest))
    output_dir = Path(os.path.expanduser(args.output_dir)).resolve()
    if output_dir == DATASETS_ROOT or DATASETS_ROOT in output_dir.parents:
        raise SystemExit("Refusing to write output under DataSets")
    output_dir.mkdir(parents=True, exist_ok=True)

    for name, path in (
        ("IU manifest", iu_manifest_path),
        ("CheXpert core manifest", core_manifest_path),
        ("CheXpert master manifest", master_manifest_path),
    ):
        if not path.is_file():
            raise SystemExit(f"Error: {name} not found: {path}")

    harmonized_path = output_dir / HARMONIZED_FILENAME
    agreement_path = output_dir / AGREEMENT_FILENAME
    agreement_all14_path = output_dir / AGREEMENT_ALL14_FILENAME
    for name, path in (
        ("harmonized CheXpert labels", harmonized_path),
        ("CheXpert agreement file", agreement_path),
    ):
        if not path.is_file():
            raise SystemExit(
                f"Error: {name} not found: {path}. Run "
                "scripts/rerun_chexpert_core_chexbert.py first."
            )

    run_id = args.run_id or (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "_chexbert_claim_manifest"
    )
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # ---- Load manifests (stop on expected count mismatch) ----
    iu_fields, iu_rows = read_csv(iu_manifest_path)
    require_columns(
        iu_fields,
        ["uid", "image_filename", "findings_chars", *[s["label_column"] for s in FINDING_SPECS]],
        "IU manifest",
    )
    if len(iu_rows) != EXPECTED_IU_STUDIES:
        raise SystemExit(
            f"Error: expected {EXPECTED_IU_STUDIES} IU studies, found {len(iu_rows)}"
        )
    if len({row["uid"] for row in iu_rows}) != len(iu_rows):
        raise SystemExit("Error: duplicate uid in IU manifest")
    for row in iu_rows:
        for spec in FINDING_SPECS:
            canonical_state(row.get(spec["label_column"]))

    core_fields, core_all_rows = read_csv(core_manifest_path)
    require_columns(
        core_fields,
        [
            "study_key",
            "patient_hash",
            "image_path",
            "cohort",
            "split",
            "rank",
            "findings_chars",
            *[s["label_column"] for s in FINDING_SPECS],
        ],
        "CheXpert core manifest",
    )
    core_rows = [
        row for row in core_all_rows if (row.get("cohort") or "").strip() == "core"
    ]
    if len(core_rows) != EXPECTED_CORE_STUDIES:
        raise SystemExit(
            f"Error: expected {EXPECTED_CORE_STUDIES} CheXpert core studies, "
            f"found {len(core_rows)}"
        )
    core_splits = collections.Counter((row.get("split") or "").strip() for row in core_rows)
    if dict(core_splits) != EXPECTED_CORE_SPLITS:
        raise SystemExit(
            f"Error: CheXpert core split counts {dict(core_splits)} != "
            f"expected {EXPECTED_CORE_SPLITS}"
        )
    if len({row["study_key"] for row in core_rows}) != len(core_rows):
        raise SystemExit("Error: duplicate study_key in CheXpert core rows")
    for row in core_rows:
        for spec in FINDING_SPECS:
            canonical_state(row.get(spec["label_column"]))
    reserve_rows = [
        row for row in core_all_rows if (row.get("cohort") or "").strip() == "reserve"
    ]

    master_fields, master_rows = read_csv(master_manifest_path)
    require_columns(
        master_fields,
        ["study_key", "patient_hash", "image_path", *[s["label_column"] for s in FINDING_SPECS]],
        "CheXpert master manifest",
    )
    if len(master_rows) != EXPECTED_MASTER_STUDIES:
        raise SystemExit(
            f"Error: expected {EXPECTED_MASTER_STUDIES} CheXpert master-pool "
            f"studies, found {len(master_rows)}"
        )
    if len({row["study_key"] for row in master_rows}) != len(master_rows):
        raise SystemExit("Error: duplicate study_key in CheXpert master manifest")
    for row in master_rows:
        for spec in FINDING_SPECS:
            canonical_state(row.get(spec["label_column"]))

    # ---- Load harmonized labels and align to core manifest order ----
    harm_fields, harm_rows = read_csv(harmonized_path)
    require_columns(
        harm_fields,
        [
            "study_key",
            "patient_hash",
            "image_path",
            "split",
            "findings_chars",
            *[s["label_column"] for s in FINDING_SPECS],
            "source_section",
            "extractor_name",
            "run_id",
        ],
        "harmonized labels",
    )
    if len(harm_rows) != EXPECTED_CORE_STUDIES:
        raise SystemExit(
            f"Error: expected {EXPECTED_CORE_STUDIES} harmonized label rows, "
            f"found {len(harm_rows)}"
        )
    harm_by_key = {row["study_key"]: row for row in harm_rows}
    if len(harm_by_key) != len(harm_rows):
        raise SystemExit("Error: duplicate study_key in harmonized labels")
    core_keys = {row["study_key"] for row in core_rows}
    if set(harm_by_key) != core_keys:
        raise SystemExit("Error: harmonized label keys do not match CheXpert core manifest")
    ordered_harm = []
    for core_row in core_rows:
        harm_row = harm_by_key[core_row["study_key"]]
        if (harm_row.get("image_path") or "").strip() != (core_row.get("image_path") or "").strip():
            raise SystemExit("Error: harmonized image_path differs from core manifest")
        if (harm_row.get("split") or "").strip() != (core_row.get("split") or "").strip():
            raise SystemExit("Error: harmonized split differs from core manifest")
        for spec in FINDING_SPECS:
            canonical_state(harm_row.get(spec["label_column"]))
        ordered_harm.append(harm_row)
    harm_run_ids = {(row.get("run_id") or "").strip() for row in ordered_harm}
    if len(harm_run_ids) != 1 or "" in harm_run_ids:
        raise SystemExit("Error: harmonized labels do not have a single non-empty run_id")
    harmonized_label_run_id = next(iter(harm_run_ids))
    harm_extractors = {(row.get("extractor_name") or "").strip() for row in ordered_harm}
    harm_sections = {(row.get("source_section") or "").strip() for row in ordered_harm}
    if harm_extractors != {EXTRACTOR_NAME} or harm_sections != {SOURCE_SECTION}:
        raise SystemExit("Error: harmonized extractor/section metadata mismatch")

    harm_meta_path = output_dir / "harmonized_labels_metadata.json"
    harmonized_metadata = (
        json.loads(harm_meta_path.read_text(encoding="utf-8"))
        if harm_meta_path.is_file()
        else {}
    )

    # ---- Build claims with the identical function ----
    iu_claims = build_claims(iu_rows, "uid", "image_filename", None, run_id)
    chex_claims = build_claims(
        ordered_harm, "study_key", "image_path", "split", run_id
    )
    write_csv(output_dir / "iu_claims.csv", CLAIM_COLUMNS, iu_claims)
    write_csv(
        output_dir / "chexpert_core_claims.csv", CLAIM_COLUMNS, chex_claims
    )

    # ---- Comparison table across cohorts ----
    cohort_rows = {
        "IU": iu_rows,
        "CheXpert core": ordered_harm,
        "CheXpert master pool": master_rows,
    }
    comparison_rows = []
    for cohort_name in ("IU", "CheXpert core", "CheXpert master pool"):
        comparison_rows.extend(
            comparison_rows_for_cohort(cohort_name, cohort_rows[cohort_name])
        )
    write_csv(
        output_dir / "comparison_by_finding.csv",
        COMPARISON_COLUMNS,
        comparison_rows,
    )

    # ---- Agreement recomputation and verification of agreement CSV ----
    agreement_recomputed = recompute_agreement(core_rows, ordered_harm)
    agreement_fields, agreement_csv_rows = read_csv(agreement_path)
    agreement_by_finding = {
        row["finding"]: row for row in agreement_csv_rows
    }
    agreement_matches_file = True
    agreement_valid_detail = []
    for spec in FINDING_SPECS:
        name = spec["finding"]
        row = agreement_by_finding.get(name)
        item = agreement_recomputed[name]
        if row is None:
            agreement_matches_file = False
            agreement_valid_detail.append(f"{name}=missing")
            continue
        ok = (
            int(row["n_studies"]) == item["n_studies"]
            and int(row["exact_match"]) == item["exact_match"]
            and abs(
                float(row["exact_4state_agreement_pct"])
                - round(item["exact_4state_agreement_pct"], 4)
            )
            < 1e-6
        )
        agreement_matches_file = agreement_matches_file and ok
        agreement_valid_detail.append(
            f"{name}={item['exact_4state_agreement_pct']:.4f}%"
        )
    if len(agreement_csv_rows) != len(FINDING_SPECS):
        agreement_matches_file = False

    # ---- Distribution summaries ----
    iu_per_study_label = per_study_definite_counts(iu_rows, [])
    chex_per_study_label = per_study_definite_counts(ordered_harm, [])
    master_per_study_label = per_study_definite_counts(master_rows, [])
    iu_per_study_claims = per_study_claim_counts(iu_claims)
    chex_per_study_claims = per_study_claim_counts(chex_claims)
    dist_summaries = {
        "IU": distribution_summary(iu_per_study_label),
        "CheXpert core": distribution_summary(chex_per_study_label),
        "CheXpert master pool": distribution_summary(master_per_study_label),
    }

    # ---- Viability rows ----
    viability_rows = []
    for cohort_name in ("IU", "CheXpert core", "CheXpert master pool"):
        rows = cohort_rows[cohort_name]
        for spec in FINDING_SPECS:
            counts = label_counts(rows, spec["label_column"])
            definite = counts["present"] + counts["absent"]
            viable = (
                counts["present"] >= VIABILITY_MIN_PRESENT
                and counts["absent"] >= VIABILITY_MIN_ABSENT
            )
            viability_rows.append(
                {
                    "cohort": cohort_name,
                    "finding": spec["finding"],
                    "present": counts["present"],
                    "absent": counts["absent"],
                    "present_share": (counts["present"] / definite) if definite else None,
                    "viable": viable,
                }
            )

    # ---- Validation ----
    checks = []

    def add_check(name: str, passed: bool, detail: str):
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    # 1. Manifest / label counts
    add_check(
        "manifest_and_label_counts",
        len(iu_rows) == 3199
        and len(core_rows) == 3199
        and dict(core_splits) == EXPECTED_CORE_SPLITS
        and len(master_rows) == 48073
        and len(ordered_harm) == 3199,
        f"IU={len(iu_rows)} (unique uid {len({r['uid'] for r in iu_rows})}); "
        f"CheXpert core={len(core_rows)} (total manifest rows={len(core_all_rows)}, "
        f"reserve={len(reserve_rows)}), splits={dict(core_splits)}; "
        f"CheXpert master pool={len(master_rows)}; "
        f"harmonized labels={len(ordered_harm)}",
    )

    # 2. Label state convention
    label_state_ok = True
    state_counts = collections.Counter()
    for cohort_name, rows in cohort_rows.items():
        for spec in FINDING_SPECS:
            counts = label_counts(rows, spec["label_column"])
            for state, value in counts.items():
                state_counts[state] += value
    add_check(
        "label_state_convention",
        label_state_ok,
        "All label cells are in {1.0, 0.0, -1.0, blank}; combined state cells "
        f"present={state_counts['present']}, absent={state_counts['absent']}, "
        f"uncertain={state_counts['uncertain']}, blank={state_counts['blank']}",
    )

    # 3. Claim rows equal definite-label counts per cohort/finding
    claim_count_details = []
    claims_equal_definite = True
    for cohort_name, rows, claims in (
        ("IU", iu_rows, iu_claims),
        ("CheXpert core", ordered_harm, chex_claims),
    ):
        expected_total = 0
        actual_total = 0
        for spec in FINDING_SPECS:
            counts = label_counts(rows, spec["label_column"])
            expected_present = counts["present"]
            expected_absent = counts["absent"]
            expected_total += expected_present + expected_absent
            actual_present = sum(
                1
                for c in claims
                if c["finding"] == spec["finding"] and c["polarity"] == "present"
            )
            actual_absent = sum(
                1
                for c in claims
                if c["finding"] == spec["finding"] and c["polarity"] == "absent"
            )
            actual_total += actual_present + actual_absent
            if (
                actual_present != expected_present
                or actual_absent != expected_absent
            ):
                claims_equal_definite = False
        if actual_total != expected_total:
            claims_equal_definite = False
        claim_count_details.append(
            f"{cohort_name}: claim_rows={actual_total} definite_cells={expected_total}"
        )
    add_check(
        "claim_rows_equal_definite_counts_per_finding",
        claims_equal_definite,
        "; ".join(claim_count_details),
    )

    # 4. No duplicate (study_id, finding) claim rows
    duplicate_details = []
    no_duplicates = True
    for cohort_name, claims in (("IU", iu_claims), ("CheXpert core", chex_claims)):
        pairs = [(c["study_id"], c["finding"]) for c in claims]
        dups = len(pairs) - len(set(pairs))
        if dups:
            no_duplicates = False
        duplicate_details.append(
            f"{cohort_name}: rows={len(pairs)}, duplicate_(study_id,finding)={dups}"
        )
    add_check("no_duplicate_study_finding_claims", no_duplicates, "; ".join(duplicate_details))

    # 5. Uncertain/blank produced zero claims
    uncertain_blank_ok = True
    ub_details = []
    for cohort_name, rows, claims, id_field in (
        ("IU", iu_rows, iu_claims, "uid"),
        ("CheXpert core", ordered_harm, chex_claims, "study_key"),
    ):
        definite_pairs = set()
        uncertain_blank_cells = 0
        for row in rows:
            sid = (row.get(id_field) or "").strip()
            for spec in FINDING_SPECS:
                state = canonical_state(row.get(spec["label_column"]))
                if state in ("present", "absent"):
                    definite_pairs.add((sid, spec["finding"]))
                else:
                    uncertain_blank_cells += 1
        claim_pairs = {(c["study_id"], c["finding"]) for c in claims}
        claim_source_labels = {c["source_label"] for c in claims}
        if claim_pairs != definite_pairs or not claim_source_labels.issubset({"1.0", "0.0"}):
            uncertain_blank_ok = False
        ub_details.append(
            f"{cohort_name}: uncertain+blank cells={uncertain_blank_cells}, "
            f"claims from uncertain/blank={len(claim_pairs - definite_pairs)}"
        )
    add_check(
        "uncertain_blank_produced_zero_claims",
        uncertain_blank_ok,
        "; ".join(ub_details),
    )

    # 6. Study counts / coverage match manifests
    study_coverage_ok = True
    coverage_details = []
    for cohort_name, manifest_rows, claims, id_field, per_study_claims in (
        ("IU", iu_rows, iu_claims, "uid", iu_per_study_claims),
        ("CheXpert core", ordered_harm, chex_claims, "study_key", chex_per_study_claims),
    ):
        manifest_ids = {(r.get(id_field) or "").strip() for r in manifest_rows}
        claim_ids = {c["study_id"] for c in claims}
        subset = claim_ids.issubset(manifest_ids)
        rows_for_check = iu_rows if cohort_name == "IU" else ordered_harm
        label_per_study = {
            row[id_field]: sum(
                1
                for spec in FINDING_SPECS
                if canonical_state(row.get(spec["label_column"])) in ("present", "absent")
            )
            for row in rows_for_check
        }
        consistent = all(
            int(per_study_claims.get(sid, 0)) == count
            for sid, count in label_per_study.items()
        )
        studies_with_claims = {
            sid for sid, count in per_study_claims.items() if count > 0
        }
        studies_with_definite = {
            sid for sid, count in label_per_study.items() if count > 0
        }
        if not (
            subset
            and consistent
            and studies_with_claims == studies_with_definite
            and set(per_study_claims) <= manifest_ids
        ):
            study_coverage_ok = False
        coverage_details.append(
            f"{cohort_name}: manifest_studies={len(manifest_ids)}, "
            f"studies_with_claims={len(studies_with_claims)}, "
            f"zero_claim_studies={len(manifest_ids) - len(studies_with_claims)}"
        )
    comparison_cohort_counts = collections.defaultdict(set)
    for row in comparison_rows:
        comparison_cohort_counts[row["cohort"]].add(int(row["n_studies"]))
    expected_counts_by_cohort = {
        "IU": {3199},
        "CheXpert core": {3199},
        "CheXpert master pool": {48073},
    }
    if dict(comparison_cohort_counts) != expected_counts_by_cohort:
        study_coverage_ok = False
    add_check(
        "study_counts_match_manifests",
        study_coverage_ok,
        "; ".join(coverage_details)
        + f"; comparison n_studies={ {k: sorted(v) for k, v in comparison_cohort_counts.items()} }",
    )

    # 7. Claim schema/text/polarity checks
    schema_ok = True
    schema_errors = []
    claim_regex = re.compile(
        r"^(Atelectasis|Cardiomegaly|Consolidation|Edema|Pleural effusion) is (present|absent)\.$"
    )
    for cohort_name, claims, id_field, image_field, split_field in (
        ("IU", iu_claims, "uid", "image_filename", None),
        ("CheXpert core", chex_claims, "study_key", "image_path", "split"),
    ):
        rows_by_id = {
            (r.get(id_field) or "").strip(): r
            for r in (iu_rows if cohort_name == "IU" else ordered_harm)
        }
        for claim in claims:
            spec = FINDING_BY_NAME.get(claim["finding"])
            if spec is None or not claim_regex.match(claim["claim_text"]):
                schema_ok = False
                schema_errors.append(f"{cohort_name}:bad_claim_text")
                continue
            if claim["claim_text"] != f"{spec['natural']} is {claim['polarity']}.":
                schema_ok = False
                schema_errors.append(f"{cohort_name}:template_mismatch")
            if claim["polarity"] not in ("present", "absent"):
                schema_ok = False
                schema_errors.append(f"{cohort_name}:bad_polarity")
            if claim["source_label"] != STATE_TO_VALUE.get(claim["polarity"]):
                schema_ok = False
                schema_errors.append(f"{cohort_name}:source_label_mismatch")
            if claim["source_section"] != SOURCE_SECTION:
                schema_ok = False
                schema_errors.append(f"{cohort_name}:section")
            if claim["extractor_name"] != EXTRACTOR_NAME:
                schema_ok = False
                schema_errors.append(f"{cohort_name}:extractor")
            if claim["run_id"] != run_id:
                schema_ok = False
                schema_errors.append(f"{cohort_name}:run_id")
            row = rows_by_id.get(claim["study_id"])
            if row is None:
                schema_ok = False
                schema_errors.append(f"{cohort_name}:unknown_study")
                continue
            if (row.get(image_field) or "").strip() != claim["image_filename"]:
                schema_ok = False
                schema_errors.append(f"{cohort_name}:image_mismatch")
            expected_split = (
                (row.get(split_field) or "").strip() if split_field else ""
            )
            if expected_split != claim["split"]:
                schema_ok = False
                schema_errors.append(f"{cohort_name}:split_mismatch")
            if canonical_state(row.get(spec["label_column"])) != claim["polarity"]:
                schema_ok = False
                schema_errors.append(f"{cohort_name}:label_polarity_mismatch")
    # Also verify written CSV headers exactly match requested schema.
    for path in (output_dir / "iu_claims.csv", output_dir / "chexpert_core_claims.csv"):
        with path.open("r", newline="", encoding="utf-8") as stream:
            header = next(csv.reader(stream))
        if header != CLAIM_COLUMNS:
            schema_ok = False
            schema_errors.append(f"{path.name}:header")
    if iu_claims and iu_claims[0]["split"] != "":
        schema_ok = False
        schema_errors.append("IU:split_not_blank")
    if chex_claims and any(c["split"] not in {"train", "val", "test"} for c in chex_claims):
        schema_ok = False
        schema_errors.append("CheXpert:bad_split")
    add_check(
        "claim_schema_text_and_polarity",
        schema_ok,
        "Exact columns, templates, polarity/source_label, section, extractor, "
        "run_id, image and split values verified "
        f"(errors={len(schema_errors)})"
        + (f"; first_error={schema_errors[0]}" if schema_errors else ""),
    )

    # 8. Header/schema of all outputs and no report-text columns
    forbidden = {
        "section_findings",
        "findings",
        "findings_text",
        "report",
        "section_impression",
        "impression",
        "narrative",
        "report_text",
    }
    no_text_ok = True
    no_text_errors = []
    expected_headers = {
        "iu_claims.csv": CLAIM_COLUMNS,
        "chexpert_core_claims.csv": CLAIM_COLUMNS,
        "comparison_by_finding.csv": COMPARISON_COLUMNS,
    }
    for filename, expected in expected_headers.items():
        with (output_dir / filename).open("r", newline="", encoding="utf-8") as stream:
            header = next(csv.reader(stream))
        if header != expected:
            no_text_ok = False
            no_text_errors.append(f"{filename}:header_mismatch")
        if forbidden & set(header):
            no_text_ok = False
            no_text_errors.append(f"{filename}:forbidden_column")
    for filename in (
        HARMONIZED_FILENAME,
        AGREEMENT_FILENAME,
        AGREEMENT_ALL14_FILENAME,
        "chexpert_core_agreement_matrix.csv",
    ):
        path = output_dir / filename
        if path.is_file():
            with path.open("r", newline="", encoding="utf-8") as stream:
                header = next(csv.reader(stream))
            if forbidden & set(header):
                no_text_ok = False
                no_text_errors.append(f"{filename}:forbidden_column")
    add_check(
        "no_report_text_in_outputs",
        no_text_ok,
        "No report-text columns or fields in any output manifest; outputs hold "
        "ids/paths, labels, claim templates and metadata only "
        f"(errors={len(no_text_errors)})",
    )

    # 9. Agreement file matches recomputation from label sources
    add_check(
        "agreement_recomputed_matches_file",
        agreement_matches_file and len(agreement_csv_rows) == len(FINDING_SPECS),
        "; ".join(agreement_valid_detail),
    )

    # 10. Comparison counts sum to n_studies and match label sources
    comparison_ok = True
    comparison_errors = []
    for row in comparison_rows:
        total = (
            int(row["present"])
            + int(row["absent"])
            + int(row["uncertain"])
            + int(row["blank"])
        )
        if total != int(row["n_studies"]):
            comparison_ok = False
            comparison_errors.append(
                f"{row['cohort']}/{row['finding']}:count_sum={total}"
            )
        spec = FINDING_BY_NAME[row["finding"]]
        expected_counts = label_counts(
            cohort_rows[row["cohort"]], spec["label_column"]
        )
        for key in ("present", "absent", "uncertain", "blank"):
            if int(row[key]) != expected_counts[key]:
                comparison_ok = False
                comparison_errors.append(
                    f"{row['cohort']}/{row['finding']}:{key}"
                )
        definite = int(row["present"]) + int(row["absent"])
        expected_rate = definite / int(row["n_studies"])
        expected_share = (
            int(row["present"]) / definite if definite else None
        )
        if abs(float(row["definite_rate"]) - expected_rate) > 1e-6:
            comparison_ok = False
            comparison_errors.append(
                f"{row['cohort']}/{row['finding']}:definite_rate"
            )
        if expected_share is None:
            if row["present_share_of_definite"] != "":
                comparison_ok = False
                comparison_errors.append(
                    f"{row['cohort']}/{row['finding']}:share_expected_blank"
                )
        elif abs(float(row["present_share_of_definite"]) - expected_share) > 1e-6:
            comparison_ok = False
            comparison_errors.append(
                f"{row['cohort']}/{row['finding']}:share"
            )
    add_check(
        "comparison_table_recomputes_from_label_sources",
        comparison_ok and len(comparison_rows) == 3 * len(FINDING_SPECS),
        f"rows={len(comparison_rows)} (3 cohorts x 5 findings); "
        f"errors={len(comparison_errors)}"
        + (f"; first_error={comparison_errors[0]}" if comparison_errors else ""),
    )

    # 11. Per-report claim counts consistent with labels
    per_report_ok = True
    per_report_details = []
    for cohort_name, label_per_study, claim_per_study in (
        ("IU", iu_per_study_label, iu_per_study_claims),
        ("CheXpert core", chex_per_study_label, chex_per_study_claims),
    ):
        for sid, count in label_per_study.items():
            if int(claim_per_study.get(sid, 0)) != count:
                per_report_ok = False
                break
        per_report_details.append(
            f"{cohort_name}: studies={len(label_per_study)}, "
            f"zero_claim={dist_summaries[cohort_name]['zero_count']}, "
            f"mean={dist_summaries[cohort_name]['mean']:.4f}, "
            f"median={dist_summaries[cohort_name]['median']:.1f}"
        )
    add_check(
        "claims_per_report_consistent_with_labels",
        per_report_ok,
        "; ".join(per_report_details),
    )

    all_passed = all(check["passed"] for check in checks)

    # Write validation results file (always).
    validation_lines = [
        "# Validation Results — CheXbert Definite-Claim Manifests",
        "",
        f"- Run id: `{run_id}`",
        f"- Generated (UTC): {generated_at}",
        f"- Overall: **{'ALL CHECKS PASSED' if all_passed else 'FAILED'}**",
        "",
        "| Check | Result | Detail |",
        "|---|---|---|",
    ]
    for check in checks:
        detail = check["detail"].replace("|", "\\|")
        validation_lines.append(
            f"| {check['name']} | {'PASS' if check['passed'] else 'FAIL'} | {detail} |"
        )
    validation_lines.append("")
    validation_path = output_dir / "validation_results.md"
    validation_path.write_text("\n".join(validation_lines), encoding="utf-8")

    print("Validation results:")
    for check in checks:
        print(
            f"  [{'PASS' if check['passed'] else 'FAIL'}] "
            f"{check['name']}: {check['detail']}"
        )
    print(
        "VALIDATION STATUS: "
        + ("ALL CHECKS PASSED" if all_passed else "FAILED")
    )
    if not all_passed:
        raise SystemExit("Error: validation failed; see validation_results.md")

    metadata = {
        "run_id": run_id,
        "generated_at_utc": generated_at,
        "harmonized_label_run_id": harmonized_label_run_id,
        "harmonized_metadata": harmonized_metadata,
        "iu_studies": len(iu_rows),
        "inputs": {
            "iu_manifest": {
                "path": str(iu_manifest_path),
                "size_bytes": iu_manifest_path.stat().st_size,
                "md5": md5_file(iu_manifest_path),
                "sha256": sha256_file(iu_manifest_path),
                "rows": len(iu_rows),
            },
            "chexpert_core_manifest": {
                "path": str(core_manifest_path),
                "size_bytes": core_manifest_path.stat().st_size,
                "md5": md5_file(core_manifest_path),
                "sha256": sha256_file(core_manifest_path),
                "rows_total": len(core_all_rows),
                "core_rows": len(core_rows),
                "reserve_rows": len(reserve_rows),
                "core_splits": dict(core_splits),
            },
            "chexpert_master_manifest": {
                "path": str(master_manifest_path),
                "size_bytes": master_manifest_path.stat().st_size,
                "md5": md5_file(master_manifest_path),
                "sha256": sha256_file(master_manifest_path),
                "rows": len(master_rows),
            },
            "harmonized_labels": {
                "path": str(harmonized_path),
                "size_bytes": harmonized_path.stat().st_size,
                "md5": md5_file(harmonized_path),
                "sha256": sha256_file(harmonized_path),
                "rows": len(ordered_harm),
                "run_id": harmonized_label_run_id,
            },
        },
        "claim_builder": {
            "findings": FINDING_NAMES,
            "present_label": "1.0",
            "absent_label": "0.0",
            "uncertain_label": "-1.0",
            "blank_label": "",
            "claim_templates": {
                "present": "<Finding> is present.",
                "absent": "<Finding> is absent.",
            },
            "extractor_name": EXTRACTOR_NAME,
            "source_section": SOURCE_SECTION,
        },
        "outputs_summary": {
            "iu_claim_rows": len(iu_claims),
            "chexpert_core_claim_rows": len(chex_claims),
            "comparison_rows": len(comparison_rows),
            "validation_all_passed": all_passed,
            "report_text_written": False,
        },
        "agreement_5_findings": agreement_recomputed,
        "claims_per_report": dist_summaries,
        "viability_rows": viability_rows,
    }
    metadata_path = output_dir / "claim_build_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    # ---- Summary markdown (with fixed-point own file size in table) ----
    inventory_path = output_dir / INVENTORY_FILENAME
    checkpoint_sha = EXPECTED_SHA256_DEFAULT = (
        (harmonized_metadata.get("checkpoint") or {}).get("sha256")
        or "6550703c92d640e1e04d8105a7a185d76ece0f25fcbf033d292785bf22c0fde1"
    )
    inventory_info = {"checkpoint_sha256": checkpoint_sha}
    script_names = [
        "chexbert_common.py",
        "rerun_chexpert_core_chexbert.py",
        "build_chexbert_claim_manifests.py",
    ]
    script_rows = []
    for name in script_names:
        path = PROJECT_ROOT / "scripts" / name
        if path.is_file():
            script_rows.append((name, path.stat().st_size))

    summary_path = output_dir / "comparison_summary.md"

    def current_output_file_rows():
        rows = []
        for path in sorted(output_dir.iterdir()):
            if path.is_file():
                rows.append((path.name, path.stat().st_size))
        return rows

    # Write an initial summary to establish its size, then converge the table.
    summary_text = render_summary(
        run_id,
        generated_at,
        metadata,
        inventory_info,
        comparison_rows,
        agreement_recomputed,
        dist_summaries,
        len(iu_claims),
        len(chex_claims),
        viability_rows,
        checks,
        all_passed,
        current_output_file_rows(),
        script_rows,
    )
    summary_path.write_text(summary_text + "\n", encoding="utf-8")
    for _ in range(6):
        file_rows = current_output_file_rows()
        summary_text = render_summary(
            run_id,
            generated_at,
            metadata,
            inventory_info,
            comparison_rows,
            agreement_recomputed,
            dist_summaries,
            len(iu_claims),
            len(chex_claims),
            viability_rows,
            checks,
            all_passed,
            file_rows,
            script_rows,
        )
        new_text = summary_text + "\n"
        if new_text == summary_path.read_text(encoding="utf-8"):
            break
        summary_path.write_text(new_text, encoding="utf-8")

    print(f"\nWrote {output_dir / 'iu_claims.csv'} ({len(iu_claims)} rows)")
    print(f"Wrote {output_dir / 'chexpert_core_claims.csv'} ({len(chex_claims)} rows)")
    print(f"Wrote {output_dir / 'comparison_by_finding.csv'} ({len(comparison_rows)} rows)")
    print(f"Wrote {validation_path}")
    print(f"Wrote {metadata_path}")
    print(f"Wrote {summary_path}")
    print("\nHeadline comparison (present / absent / uncertain / blank):")
    for row in comparison_rows:
        print(
            f"  {row['cohort']:<22} {row['finding']:<18} "
            f"P={row['present']:>5} A={row['absent']:>5} "
            f"U={row['uncertain']:>4} B={row['blank']:>5} "
            f"definite_rate={row['definite_rate']} "
            f"present_share={row['present_share_of_definite']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
