#!/usr/bin/env python3
"""Build the IU X-Ray master pool, run CheXbert, and write prevalence report.

Reads data/raw/iu/ read-only. Never prints or writes radiology report text.
Uses the official Stanford ML Group CheXbert model checkpoint (chexbert.pth).
"""

import argparse
import collections
import csv
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path

SEED = 42

# Labelling code/checkpoint live in SharlockFed; datasets and data products
# remain in DataSets. All dataset paths are absolute so the script is
# independent of the current working directory.
DATASETS_ROOT = Path("/home/amir/Desktop/Thesis/DataSets")
SHARLOCKFED_ROOT = Path("/home/amir/Desktop/Thesis/Codes/SharlockFed")
IU_ROOT = DATASETS_ROOT / "data/raw/iu"
REPORTS_DEFAULT = IU_ROOT / "indiana_reports.csv"
PROJECTIONS_DEFAULT = IU_ROOT / "indiana_projections.csv"
IMAGES_DEFAULT = IU_ROOT / "images/images_normalized"
CHECKPOINT_DEFAULT = SHARLOCKFED_ROOT / "pretrained/chexbert/chexbert.pth"
TOKENIZER_DEFAULT = SHARLOCKFED_ROOT / "pretrained/chexbert/bert-base-uncased"
MANIFEST_PATH = DATASETS_ROOT / "data/manifests/iu_master_pool.csv"
MANIFEST_ALL14_PATH = DATASETS_ROOT / "data/manifests/iu_master_pool_all14.csv"
PREVALENCE_PATH = DATASETS_ROOT / "logs/iu_prevalence.md"

CONDITIONS = [
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Opacity",
    "Lung Lesion",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices",
    "No Finding",
]

CONDITION_TO_COLUMN = {
    "Enlarged Cardiomediastinum": "label_enlarged_cardiomediastinum",
    "Cardiomegaly": "label_cardiomegaly",
    "Lung Opacity": "label_lung_opacity",
    "Lung Lesion": "label_lung_lesion",
    "Edema": "label_edema",
    "Consolidation": "label_consolidation",
    "Pneumonia": "label_pneumonia",
    "Atelectasis": "label_atelectasis",
    "Pneumothorax": "label_pneumothorax",
    "Pleural Effusion": "label_pleural_effusion",
    "Pleural Other": "label_pleural_other",
    "Fracture": "label_fracture",
    "Support Devices": "label_support_devices",
    "No Finding": "label_no_finding",
}

FINDINGS = [
    ("Atelectasis", "label_atelectasis"),
    ("Cardiomegaly", "label_cardiomegaly"),
    ("Consolidation", "label_consolidation"),
    ("Edema", "label_edema"),
    ("Pleural Effusion", "label_pleural_effusion"),
]

BASE_COLUMNS = [
    "uid",
    "image_filename",
    "multi_frontal",
    "findings_chars",
]
MANIFEST_COLUMNS = BASE_COLUMNS + [col for _, col in FINDINGS]
ALL14_COLUMNS = BASE_COLUMNS + [CONDITION_TO_COLUMN[c] for c in
    ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
    + [c for c in CONDITIONS if c not in {n for n, _ in FINDINGS}]]

# Official CheXbert label convention: argmax class -> CheXpert label value.
# CLASS_MAPPING = {0: Blank, 1: Positive, 2: Negative, 3: Uncertain}
# No Finding head has 2 classes: 0 -> Blank, 1 -> Positive.
CLASS_TO_VALUE_4 = {0: None, 1: 1.0, 2: 0.0, 3: -1.0}
CLASS_TO_VALUE_2 = {0: None, 1: 1.0}


def percentile(sorted_values, p):
    if not sorted_values:
        return None
    k = (len(sorted_values) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(sorted_values[int(k)])
    return sorted_values[f] * (c - k) + sorted_values[c] * (k - f)


def format_label(value):
    return "" if value is None else f"{value:.1f}"


def preprocess_text(text):
    text = (text or "").strip()
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def sort_uid_key(uid):
    uid = str(uid)
    if uid.isdigit():
        return (0, int(uid))
    return (1, uid)


def build_eligible_pool(reports_path, projections_path):
    with reports_path.open("r", newline="", encoding="utf-8-sig", errors="replace") as stream:
        reader = csv.DictReader(stream)
        report_cols = reader.fieldnames or []
        for col in ("uid", "findings"):
            if col not in report_cols:
                raise ValueError(f"Missing required reports column: {col}")
        reports = list(reader)

    with projections_path.open("r", newline="", encoding="utf-8-sig", errors="replace") as stream:
        reader = csv.DictReader(stream)
        proj_cols = reader.fieldnames or []
        for col in ("uid", "filename", "projection"):
            if col not in proj_cols:
                raise ValueError(f"Missing required projections column: {col}")
        projections = list(reader)

    frontal_by_uid = collections.defaultdict(list)
    all_multi_uids = set()
    for row in projections:
        if (row.get("projection") or "").strip().lower() != "frontal":
            continue
        uid = (row.get("uid") or "").strip()
        filename = (row.get("filename") or "").strip()
        if uid and filename:
            frontal_by_uid[uid].append(filename)
    for uid, fns in frontal_by_uid.items():
        if len(set(fns)) > 1:
            all_multi_uids.add(uid)

    reports_count = len(reports)
    findings_nonempty = []
    for row in reports:
        if (row.get("findings") or "").strip():
            findings_nonempty.append(row)

    selected = []
    for row in findings_nonempty:
        uid = (row.get("uid") or "").strip()
        frontal = sorted(set(frontal_by_uid.get(uid, [])))
        if not frontal:
            continue
        image_filename = frontal[0]
        multi_frontal = 1 if len(frontal) > 1 else 0
        selected.append(
            {
                "uid": uid,
                "image_filename": image_filename,
                "multi_frontal": multi_frontal,
                "findings_chars": len(row.get("findings") or ""),
                "findings_text": row.get("findings") or "",
            }
        )
    selected.sort(key=lambda r: sort_uid_key(r["uid"]))
    funnel = {
        "reports": reports_count,
        "findings_nonempty": len(findings_nonempty),
        "with_frontal_image": len(selected),
        "one_per_study": len({r["uid"] for r in selected}),
        "multi_frontal_all_uids": len(all_multi_uids),
        "multi_frontal_pool_uids": sum(1 for r in selected if r["multi_frontal"]),
    }
    return selected, funnel


class BertLabelerFactory:
    """Lazy import of torch/transformers so missing packages give a clean error."""


def load_model(checkpoint_path, tokenizer_dir):
    import torch
    import torch.nn as nn
    from transformers import BertConfig, BertModel, BertTokenizer

    class BertLabeler(nn.Module):
        def __init__(self, p=0.1):
            super().__init__()
            config = BertConfig.from_pretrained(str(tokenizer_dir))
            self.bert = BertModel(config)
            self.dropout = nn.Dropout(p)
            hidden_size = config.hidden_size
            self.linear_heads = nn.ModuleList(
                [nn.Linear(hidden_size, 4, bias=True) for _ in range(13)]
            )
            self.linear_heads.append(nn.Linear(hidden_size, 2, bias=True))

        def forward(self, source_padded, attention_mask):
            final_hidden = self.bert(
                input_ids=source_padded, attention_mask=attention_mask
            )[0]
            cls_hidden = final_hidden[:, 0, :]
            cls_hidden = self.dropout(cls_hidden)
            return [head(cls_hidden) for head in self.linear_heads]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = BertConfig.from_pretrained(str(tokenizer_dir))
    model = BertLabeler()
    checkpoint = torch.load(
        str(checkpoint_path), map_location="cpu", weights_only=False
    )
    state = checkpoint.get("model_state_dict", checkpoint)
    cleaned = {}
    for k, v in state.items():
        cleaned[k[7:] if k.startswith("module.") else k] = v
    missing, unexpected = model.load_state_dict(cleaned, strict=True)
    model.to(device)
    model.eval()
    tokenizer = BertTokenizer(vocab=str(Path(tokenizer_dir) / "vocab.txt"))
    return model, tokenizer, device


def tokenize_texts(texts, tokenizer):
    encoded = []
    for text in texts:
        clean = preprocess_text(text)
        tokens = tokenizer.tokenize(clean)
        if not tokens:
            ids = [tokenizer.cls_token_id, tokenizer.sep_token_id]
        else:
            ids = tokenizer.convert_tokens_to_ids(
                [tokenizer.cls_token] + tokens + [tokenizer.sep_token]
            )
            if len(ids) > 512:
                ids = ids[:511] + [tokenizer.sep_token_id]
        encoded.append(ids)
    return encoded


def label_texts(texts, model, tokenizer, device, batch_size=16):
    import torch

    encoded = tokenize_texts(texts, tokenizer)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    all_preds = []
    total_batches = (len(encoded) + batch_size - 1) // batch_size
    started = time.monotonic()
    with torch.no_grad():
        for batch_idx in range(total_batches):
            batch = encoded[batch_idx * batch_size : (batch_idx + 1) * batch_size]
            max_len = max(len(x) for x in batch)
            input_ids = torch.full(
                (len(batch), max_len), pad_id, dtype=torch.long, device=device
            )
            attention_mask = torch.zeros(
                (len(batch), max_len), dtype=torch.long, device=device
            )
            for i, seq in enumerate(batch):
                input_ids[i, : len(seq)] = torch.tensor(
                    seq, dtype=torch.long, device=device
                )
                attention_mask[i, : len(seq)] = 1
            outputs = model(input_ids, attention_mask)
            preds = [out.argmax(dim=1).tolist() for out in outputs]
            for row_idx in range(len(batch)):
                record = {}
                for j, cond in enumerate(CONDITIONS):
                    cls_idx = preds[j][row_idx]
                    mapping = CLASS_TO_VALUE_2 if cond == "No Finding" else CLASS_TO_VALUE_4
                    record[cond] = mapping[int(cls_idx)]
                all_preds.append(record)
            if (batch_idx + 1) % 25 == 0 or batch_idx + 1 == total_batches:
                print(
                    f"Labeling batch {batch_idx + 1}/{total_batches} "
                    f"({min((batch_idx + 1) * batch_size, len(encoded))}/{len(encoded)} reports)",
                    flush=True,
                )
    elapsed = time.monotonic() - started
    return all_preds, elapsed


def write_manifest(rows, columns, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            out = {
                "uid": row["uid"],
                "image_filename": row["image_filename"],
                "multi_frontal": row["multi_frontal"],
                "findings_chars": row["findings_chars"],
            }
            for col in columns:
                if col.startswith("label_"):
                    out[col] = format_label(row.get(col))
            writer.writerow(out)


def build_report(rows, funnel, meta):
    n = len(rows)
    chars = sorted(r["findings_chars"] for r in rows)
    pct = {
        name: percentile(chars, p)
        for name, p in (("p5", 5), ("p25", 25), ("median", 50), ("p75", 75), ("p95", 95))
    }
    unique_uids = len({r["uid"] for r in rows})
    multi_frontal = sum(int(r["multi_frontal"]) for r in rows)

    lines = []
    lines.append("# IU X-Ray Master Pool — CheXbert Label Prevalence")
    lines.append("")
    lines.append(
        "> **UID note:** IU `uid` is a study/report ID, not a verified patient ID. "
        "Patient-disjoint splitting cannot be claimed from these files alone."
    )
    lines.append("")
    lines.append("## Pool summary")
    lines.append("")
    lines.append(f"- Master pool studies: {n}")
    lines.append(f"- Unique uid (study/report IDs, not verified patients): {unique_uids}")
    lines.append(f"- multi_frontal count: {multi_frontal}")
    lines.append(
        "- Funnel: "
        + f"reports={funnel['reports']} -> findings_nonempty={funnel['findings_nonempty']} "
        + f"-> with_frontal_image={funnel['with_frontal_image']} "
        + f"-> one_per_study={funnel['one_per_study']}"
    )
    lines.append(
        "- findings_chars percentiles: "
        + ", ".join(f"{k}={pct[k]:.1f}" for k in ("p5", "p25", "median", "p75", "p95"))
    )
    lines.append(
        f"- CheXbert: device={meta['device']}, batch_size={meta['batch_size']}, "
        f"studies_labeled={meta['studies_labeled']}, "
        f"total_time_sec={meta['total_time_sec']:.2f}, "
        f"sec_per_report={meta['sec_per_report']:.4f}"
    )
    lines.append(
        "- CheXbert class mapping: 0 Blank -> empty, 1 Positive -> 1.0, "
        "2 Negative -> 0.0, 3 Uncertain -> -1.0 (No Finding 2-class head: 0 -> empty, 1 -> 1.0)"
    )
    lines.append(f"- Manifest MD5: {meta['md5_main']}")
    lines.append(f"- All-14 manifest MD5: {meta['md5_all14']}")
    lines.append("")
    lines.append("## Per-finding prevalence")
    lines.append("")
    lines.append(
        "| Finding | Positive (1.0) | Explicit negative (0.0) | Uncertain (-1.0) "
        "| Blank (null) | Positive rate among definite | Flag |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---|")

    flags = []
    atelectasis_neg = 0
    for label_name, col_name in FINDINGS:
        pos = sum(1 for r in rows if r.get(col_name) == 1.0)
        neg = sum(1 for r in rows if r.get(col_name) == 0.0)
        unc = sum(1 for r in rows if r.get(col_name) == -1.0)
        blank = sum(1 for r in rows if r.get(col_name) is None)
        if label_name == "Atelectasis":
            atelectasis_neg = neg
        definite = pos + neg
        rate = (pos / definite) if definite else 0.0
        reasons = []
        if pos < 100:
            reasons.append("positives<100")
        if neg < 100:
            reasons.append("explicit_negatives<100")
        flag = "; ".join(reasons) if reasons else "—"
        if reasons:
            flags.append(f"- **{label_name}**: {', '.join(reasons)}")
        lines.append(
            f"| {label_name} | {pos} | {neg} | {unc} | {blank} | {rate * 100:.2f}% | {flag} |"
        )

    lines.append("")
    lines.append(
        f"**Atelectasis explicit negatives: {atelectasis_neg}** "
        f"(CheXpert pool comparison: 121 in 48,073 studies)."
    )
    lines.append("")
    lines.append("## Flagged findings")
    lines.append("")
    if flags:
        lines.extend(flags)
    else:
        lines.append("- None")
    lines.append("")

    at_least_one = 0
    all_five = 0
    pattern_counts = collections.Counter()
    for r in rows:
        vals = [r.get(col_name) for _, col_name in FINDINGS]
        definite_count = sum(1 for v in vals if v in (0.0, 1.0))
        if definite_count >= 1:
            at_least_one += 1
        if definite_count == 5:
            all_five += 1
        if definite_count >= 1:
            pattern = "".join(
                "1" if v == 1.0 else "0" if v == 0.0 else "." for v in vals
            )
            pattern_counts[pattern] += 1

    lines.append("## Study-level label coverage")
    lines.append("")
    lines.append(f"- Studies with at least one definite label among the 5: {at_least_one}")
    lines.append(f"- Studies with all 5 definite: {all_five}")
    lines.append("")
    lines.append("## Top 10 definite label patterns")
    lines.append("")
    lines.append(
        "Order: Atelectasis, Cardiomegaly, Consolidation, Edema, Pleural Effusion. "
        "1=positive, 0=negative, .=uncertain/blank; computed over studies with at "
        "least one definite label."
    )
    lines.append("")
    lines.append("| Pattern | Count |")
    lines.append("|---|---:|")
    for pattern, count in sorted(pattern_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:10]:
        lines.append(f"| `{pattern}` | {count} |")
    lines.append("")
    return "\n".join(lines)


def main(argv=None):
    import random
    random.seed(SEED)

    parser = argparse.ArgumentParser(description="Build IU master pool and CheXbert labels.")
    parser.add_argument("--reports", default=str(REPORTS_DEFAULT))
    parser.add_argument("--projections", default=str(PROJECTIONS_DEFAULT))
    parser.add_argument("--images-dir", default=str(IMAGES_DEFAULT))
    parser.add_argument("--checkpoint", default=str(CHECKPOINT_DEFAULT))
    parser.add_argument("--tokenizer-dir", default=str(TOKENIZER_DEFAULT))
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args(argv)

    reports_path = Path(os.path.expanduser(args.reports))
    projections_path = Path(os.path.expanduser(args.projections))
    images_dir = Path(os.path.expanduser(args.images_dir))
    checkpoint = Path(os.path.expanduser(args.checkpoint))
    tokenizer_dir = Path(os.path.expanduser(args.tokenizer_dir))

    for name, path in (
        ("reports CSV", reports_path),
        ("projections CSV", projections_path),
        ("checkpoint", checkpoint),
        ("tokenizer vocab", tokenizer_dir / "vocab.txt"),
        ("tokenizer config", tokenizer_dir / "config.json"),
    ):
        if not path.is_file():
            print(f"Error: {name} not found: {path}")
            return 2
    if not images_dir.is_dir():
        print(f"Error: images directory not found: {images_dir}")
        return 2

    try:
        selected, funnel = build_eligible_pool(reports_path, projections_path)
        print(
            "Funnel: "
            f"reports={funnel['reports']} -> findings_nonempty={funnel['findings_nonempty']} "
            f"-> with_frontal_image={funnel['with_frontal_image']} "
            f"-> one_per_study={funnel['one_per_study']}"
        )
        print(
            "multi_frontal: "
            f"pool_uids={funnel['multi_frontal_pool_uids']} "
            f"all_dataset_uids={funnel['multi_frontal_all_uids']}"
        )

        model, tokenizer, device = load_model(checkpoint, tokenizer_dir)
        print(f"CheXbert device: {device} | batch_size: {args.batch_size}")
        texts = [r["findings_text"] for r in selected]
        preds, elapsed = label_texts(
            texts, model, tokenizer, device, batch_size=args.batch_size
        )
    except Exception as exc:
        print(f"Error: {type(exc).__name__}: {exc}")
        return 1

    for row, pred in zip(selected, preds):
        for cond in CONDITIONS:
            row[CONDITION_TO_COLUMN[cond]] = pred[cond]

    # Remove report text from memory/objects before writing anything.
    for row in selected:
        row.pop("findings_text", None)

    elapsed_per = elapsed / len(selected) if selected else 0.0
    print(
        f"Labeled studies={len(selected)} total_time_sec={elapsed:.2f} "
        f"sec_per_report={elapsed_per:.4f}"
    )

    # Determinism check: re-label first 20 studies and compare all 14 labels.
    det_n = min(20, len(selected))
    det_texts = []
    with reports_path.open("r", newline="", encoding="utf-8-sig", errors="replace") as stream:
        findings_by_uid = {
            (row.get("uid") or "").strip(): row.get("findings") or ""
            for row in csv.DictReader(stream)
        }
    for row in selected[:det_n]:
        det_texts.append(findings_by_uid[row["uid"]])
    det_preds, _ = label_texts(
        det_texts, model, tokenizer, device, batch_size=max(1, det_n)
    )
    det_mismatches = 0
    for row, pred in zip(selected[:det_n], det_preds):
        for cond in CONDITIONS:
            if row[CONDITION_TO_COLUMN[cond]] != pred[cond]:
                det_mismatches += 1
    print(
        f"Determinism re-label: n={det_n} mismatches={det_mismatches} "
        f"identical={'YES' if det_mismatches == 0 else 'NO'}"
    )

    write_manifest(selected, MANIFEST_COLUMNS, MANIFEST_PATH)
    write_manifest(selected, ALL14_COLUMNS, MANIFEST_ALL14_PATH)
    md5_main = hashlib.md5(MANIFEST_PATH.read_bytes()).hexdigest()
    md5_all14 = hashlib.md5(MANIFEST_ALL14_PATH.read_bytes()).hexdigest()

    # Sanity checks
    uids = [r["uid"] for r in selected]
    duplicate_uids = len(uids) - len(set(uids))
    missing_images = sum(
        1 for r in selected if not (images_dir / r["image_filename"]).is_file()
    )
    print(f"Duplicate uid rows: {duplicate_uids}")
    print(f"Missing image files: {missing_images}")
    print(f"Manifest columns (main): {','.join(MANIFEST_COLUMNS)}")
    print(f"Manifest columns (all14): {','.join(ALL14_COLUMNS)}")
    print(f"Manifest MD5 (main): {md5_main}")
    print(f"Manifest MD5 (all14): {md5_all14}")

    meta = {
        "device": str(device),
        "batch_size": args.batch_size,
        "studies_labeled": len(selected),
        "total_time_sec": elapsed,
        "sec_per_report": elapsed_per,
        "md5_main": md5_main,
        "md5_all14": md5_all14,
    }
    report = build_report(selected, funnel, meta)
    PREVALENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    PREVALENCE_PATH.write_text(report + "\n", encoding="utf-8")
    print()
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
