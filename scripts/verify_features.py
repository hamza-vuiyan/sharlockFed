#!/usr/bin/env python3
"""Step 5 verification and reporting for IU splits + feature caches."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from sharlockfed.config import (  # noqa: E402
    CHEX_COHORT_MANIFEST,
    EXPECTED_CHEX_CLAIMS,
    EXPECTED_CHEX_CORE_STUDIES,
    EXPECTED_CLAIM_TEMPLATES,
    EXPECTED_IU_CLAIMS,
    EXPECTED_IU_SPLITS,
    EXPECTED_IU_STUDIES,
    EXTRACTION_MD,
    FAILURES_LOG,
    FEATURE_METADATA,
    FEATURES_DIR,
    FINDING_LABEL_COLUMNS,
    FINDINGS,
    IU_CLAIMS,
    IU_POOL_MANIFEST,
    IU_SPLITS_OUTPUT,
    LOGS_DIR,
    MEDCLIP_IMAGE_DIM,
    MEDCLIP_TEXT_DIM,
    SEED,
    get_device,
    md5_file,
    print_startup,
    read_json,
    resolve_data_relative,
    resolved_config,
    seed_everything,
    sha256_file,
    tensor_to_numpy,
    utc_now,
    write_json,
)
from sharlockfed.encoders import load_image_encoder, load_text_encoder  # noqa: E402
from sharlockfed.preprocess import preprocess_image  # noqa: E402

EXPECTED_TEMPLATE_STRINGS = [
    "Atelectasis is present.",
    "No atelectasis is present.",
    "Cardiomegaly is present.",
    "No cardiomegaly is present.",
    "Consolidation is present.",
    "No consolidation is present.",
    "Edema is present.",
    "No edema is present.",
    "A pleural effusion is present.",
    "No pleural effusion is present.",
]
EXPECTED_TEMPLATE_FINDINGS = [
    "Atelectasis", "Atelectasis",
    "Cardiomegaly", "Cardiomegaly",
    "Consolidation", "Consolidation",
    "Edema", "Edema",
    "Pleural Effusion", "Pleural Effusion",
]
EXPECTED_TEMPLATE_POLARITY = ["present", "absent"] * 5


def expected_order(name: str) -> tuple[list[str], list[str], list[str]]:
    if name == "iu":
        splits = pd.read_csv(IU_SPLITS_OUTPUT)
        return (
            splits["study_key"].astype(str).tolist(),
            splits["split"].astype(str).tolist(),
            splits["relative_image_path"].astype(str).tolist(),
        )
    cohort = pd.read_csv(CHEX_COHORT_MANIFEST)
    core = cohort[cohort["cohort"] == "core"]
    rels = [
        f"data/raw/chexpert_core/images/{Path(p).with_suffix('.png').as_posix()}"
        for p in core["image_path"].astype(str).tolist()
    ]
    return (
        core["study_key"].astype(str).tolist(),
        core["split"].astype(str).tolist(),
        rels,
    )


def append_report(lines: list[str]) -> None:
    EXTRACTION_MD.parent.mkdir(parents=True, exist_ok=True)
    with EXTRACTION_MD.open("a", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def main() -> int:
    print_startup("verify_features")
    seed_everything(SEED)
    device = get_device()
    torch.set_grad_enabled(False)

    reasons: list[str] = []
    cache_rows: list[dict] = []
    text_info: dict = {}

    # ---------- Step 1 manifest re-check ----------
    split_info = {"ok": False}
    if not IU_SPLITS_OUTPUT.is_file():
        reasons.append("iu_splits.csv missing")
    else:
        splits = pd.read_csv(IU_SPLITS_OUTPUT)
        counts = splits["split"].value_counts().to_dict()
        expected_cols = ["study_key", "relative_image_path", "split", *FINDING_LABEL_COLUMNS]
        md5 = md5_file(IU_SPLITS_OUTPUT)
        split_ok = (
            len(splits) == EXPECTED_IU_STUDIES
            and counts == EXPECTED_IU_SPLITS
            and list(splits.columns) == expected_cols
            and splits["study_key"].astype(str).nunique() == EXPECTED_IU_STUDIES
        )
        if not split_ok:
            reasons.append(f"iu_splits.csv validation failed rows={len(splits)} counts={counts}")
        split_info = {
            "ok": bool(split_ok),
            "rows": int(len(splits)),
            "split_counts": {k: int(v) for k, v in counts.items()},
            "md5": md5,
        }
        if not IU_POOL_MANIFEST.is_file():
            reasons.append("iu_master_pool.csv missing")
        if not IU_CLAIMS.is_file():
            reasons.append("iu_claims.csv missing")
        elif len(pd.read_csv(IU_CLAIMS)) != EXPECTED_IU_CLAIMS:
            reasons.append("iu_claims.csv row count mismatch")
        if not CHEX_COHORT_MANIFEST.is_file():
            reasons.append("chexpert_core_cohort.csv missing")
        else:
            cohort = pd.read_csv(CHEX_COHORT_MANIFEST)
            if int((cohort["cohort"] == "core").sum()) != EXPECTED_CHEX_CORE_STUDIES:
                reasons.append("CheXpert core row count mismatch")
        claim_chex = REPO_ROOT / "data/manifests/chexpert_core_claims.csv"
        if not claim_chex.is_file():
            reasons.append("chexpert_core_claims.csv missing")
        elif len(pd.read_csv(claim_chex)) != EXPECTED_CHEX_CLAIMS:
            reasons.append("chexpert_core_claims.csv row count mismatch")

    failures_df = pd.read_csv(FAILURES_LOG) if FAILURES_LOG.is_file() else pd.DataFrame()
    failures_log_count = int(len(failures_df))
    if failures_log_count != 0:
        reasons.append(f"feature_extraction_failures.csv has {failures_log_count} rows")

    metadata = read_json(FEATURE_METADATA) if FEATURE_METADATA.is_file() else {}

    # ---------- Image caches ----------
    image_model, _ = load_image_encoder(device)
    for name in ("iu", "chexpert_core"):
        entry: dict = {"dataset": name}
        try:
            npz_path = FEATURES_DIR / f"{name}_image_features.npz"
            index_path = FEATURES_DIR / f"{name}_image_features_index.csv"
            if not npz_path.is_file() or not index_path.is_file():
                raise FileNotFoundError(f"missing cache or index for {name}")
            data = np.load(npz_path, allow_pickle=False)
            features = data["features"]
            keys = [str(x) for x in data["study_keys"].tolist()]
            splits = [str(x) for x in data["splits"].tolist()]
            index = pd.read_csv(index_path, dtype={"study_key": str, "split": str})

            if features.shape != (EXPECTED_IU_STUDIES, MEDCLIP_IMAGE_DIM):
                raise AssertionError(f"shape {features.shape}")
            if features.dtype != np.float32:
                raise AssertionError(f"dtype {features.dtype}")
            if len(keys) != features.shape[0] or len(splits) != features.shape[0]:
                raise AssertionError("row/key/split length mismatch")
            if not np.isfinite(features).all():
                raise AssertionError("NaN/Inf present")
            norms = np.linalg.norm(features.astype(np.float64), axis=1)
            if float(np.abs(norms - 1.0).max()) > 1e-4:
                raise AssertionError(f"L2 norms out of range: {norms.min()}..{norms.max()}")
            if len(set(keys)) != len(keys):
                raise AssertionError("duplicate study_keys")
            if len(index) != EXPECTED_IU_STUDIES:
                raise AssertionError(f"index rows {len(index)}")
            if index["study_key"].astype(str).tolist() != keys:
                raise AssertionError("index study_key order mismatch")
            if not (index["status"].astype(str) == "ok").all():
                raise AssertionError("index has non-ok rows")
            if not (index["split"].astype(str).tolist() == splits):
                raise AssertionError("index split order mismatch")

            exp_keys, exp_splits, _ = expected_order(name)
            if keys != exp_keys:
                raise AssertionError("npz study_key order differs from expected manifest/split order")
            if splits != exp_splits:
                raise AssertionError("npz split column differs from expected order")
            split_counts = pd.Series(splits).value_counts().to_dict()
            if split_counts != EXPECTED_IU_SPLITS:
                raise AssertionError(f"split counts {split_counts}")

            # Index paths must be data-relative and exist.
            for rel in index["relative_image_path"].astype(str).tolist():
                if rel.startswith("/"):
                    raise AssertionError(f"absolute image path in index: {rel}")
                resolve_data_relative(rel)
            idx_norms = index["l2_norm"].astype(float).to_numpy()
            if float(np.abs(idx_norms - norms).max()) > 1e-5:
                raise AssertionError("index l2_norm mismatch vs npz")

            # Re-embed 5 deterministic images and compare cosine.
            rng = np.random.default_rng(SEED)
            chosen = sorted(rng.choice(len(keys), size=5, replace=False).tolist())
            pixels = torch.stack(
                [preprocess_image(resolve_data_relative(index["relative_image_path"].iloc[i])) for i in chosen]
            )
            with torch.inference_mode():
                out = image_model(pixels.to(device))
            reembedded = tensor_to_numpy(F.normalize(out.float(), dim=-1)).astype(np.float32)
            cosines = [
                float(np.dot(reembedded[j].astype(np.float64), features[i].astype(np.float64)))
                for j, i in enumerate(chosen)
            ]
            if min(cosines) < 0.999:
                raise AssertionError(f"re-embed cosine too low: {cosines}")

            meta_entry = metadata.get("datasets", {}).get(name, {})
            digest = sha256_file(npz_path)
            size_bytes = int(npz_path.stat().st_size)
            if meta_entry.get("sha256") and meta_entry["sha256"] != digest:
                raise AssertionError("SHA-256 differs from extraction metadata")
            if meta_entry.get("size_bytes") and int(meta_entry["size_bytes"]) != size_bytes:
                raise AssertionError("size differs from extraction metadata")
            if int(meta_entry.get("failures", failures_log_count)) != 0:
                raise AssertionError(f"failures={meta_entry.get('failures')}")
            duration = float(meta_entry.get("duration_seconds", float("nan")))

            entry.update(
                {
                    "ok": True,
                    "shape": list(features.shape),
                    "dtype": str(features.dtype),
                    "rows": int(features.shape[0]),
                    "nan": int(np.isnan(features).sum()),
                    "inf": int(np.isinf(features).sum()),
                    "norm_min": float(norms.min()),
                    "norm_max": float(norms.max()),
                    "norm_mean": float(norms.mean()),
                    "duplicate_study_keys": int(len(keys) - len(set(keys))),
                    "split_counts": {k: int(v) for k, v in split_counts.items()},
                    "failures": int(meta_entry.get("failures", 0)),
                    "sha256": digest,
                    "size_bytes": size_bytes,
                    "duration_seconds": duration,
                    "reembed_indices": chosen,
                    "reembed_cosines": cosines,
                    "reembed_cos_min": float(min(cosines)),
                    "reembed_cos_mean": float(np.mean(cosines)),
                }
            )
        except Exception as error:
            entry.update({"ok": False, "error": f"{type(error).__name__}: {error}"})
            reasons.append(f"{name}: {entry['error']}")
        cache_rows.append(entry)

    # ---------- Text cache ----------
    try:
        text_path = FEATURES_DIR / "claim_template_features.npz"
        if not text_path.is_file():
            raise FileNotFoundError("claim_template_features.npz missing")
        tdata = np.load(text_path, allow_pickle=False)
        tfeatures = tdata["features"]
        findings = [str(x) for x in tdata["findings"].tolist()]
        polarity = [str(x) for x in tdata["polarity"].tolist()]
        strings = [str(x) for x in tdata["strings"].tolist()]
        if tfeatures.shape != (EXPECTED_CLAIM_TEMPLATES, MEDCLIP_TEXT_DIM):
            raise AssertionError(f"shape {tfeatures.shape}")
        if tfeatures.dtype != np.float32:
            raise AssertionError(f"dtype {tfeatures.dtype}")
        if not np.isfinite(tfeatures).all():
            raise AssertionError("NaN/Inf present")
        tnorms = np.linalg.norm(tfeatures.astype(np.float64), axis=1)
        if float(np.abs(tnorms - 1.0).max()) > 1e-4:
            raise AssertionError(f"L2 norms out of range: {tnorms.min()}..{tnorms.max()}")
        if len(set(strings)) != EXPECTED_CLAIM_TEMPLATES:
            raise AssertionError("duplicate template strings")
        if strings != EXPECTED_TEMPLATE_STRINGS:
            raise AssertionError("template strings/order mismatch")
        if findings != EXPECTED_TEMPLATE_FINDINGS or polarity != EXPECTED_TEMPLATE_POLARITY:
            raise AssertionError("template findings/polarity mismatch")

        text_model, tokenizer, _ = load_text_encoder(device)
        tokens = tokenizer(strings, padding=True, truncation=True, return_tensors="pt")
        with torch.inference_mode():
            tout = text_model(tokens.input_ids.to(device), tokens.attention_mask.to(device))
        trembed = tensor_to_numpy(F.normalize(tout.float(), dim=-1)).astype(np.float32)
        tcos = [
            float(np.dot(trembed[i].astype(np.float64), tfeatures[i].astype(np.float64)))
            for i in range(EXPECTED_CLAIM_TEMPLATES)
        ]
        if min(tcos) < 0.999:
            raise AssertionError(f"text re-embed cosine too low: {tcos}")
        present_absent = {}
        for i in range(0, EXPECTED_CLAIM_TEMPLATES, 2):
            present_absent[findings[i]] = float(
                np.dot(tfeatures[i].astype(np.float64), tfeatures[i + 1].astype(np.float64))
            )
        tmeta_path = FEATURES_DIR / "claim_template_features.meta.json"
        tmeta = read_json(tmeta_path) if tmeta_path.is_file() else {}
        tdigest = sha256_file(text_path)
        if tmeta.get("sha256") and tmeta["sha256"] != tdigest:
            raise AssertionError("text cache SHA-256 differs from metadata")
        text_info = {
            "ok": True,
            "shape": list(tfeatures.shape),
            "dtype": str(tfeatures.dtype),
            "rows": int(tfeatures.shape[0]),
            "nan": int(np.isnan(tfeatures).sum()),
            "inf": int(np.isinf(tfeatures).sum()),
            "norm_min": float(tnorms.min()),
            "norm_max": float(tnorms.max()),
            "norm_mean": float(tnorms.mean()),
            "duplicate_strings": int(len(strings) - len(set(strings))),
            "sha256": tdigest,
            "size_bytes": int(text_path.stat().st_size),
            "reembed_cos_min": float(min(tcos[:5])),
            "reembed_cos_mean": float(np.mean(tcos[:5])),
            "all_reembed_cos_min": float(min(tcos)),
            "present_absent_cosines": present_absent,
        }
    except Exception as error:
        text_info = {"ok": False, "error": f"{type(error).__name__}: {error}"}
        reasons.append(f"text: {text_info['error']}")

    # ---------- Report ----------
    complete = not reasons and split_info.get("ok", False) and text_info.get("ok", False) and all(r.get("ok") for r in cache_rows)
    verdict = (
        "IU splits + feature extraction: COMPLETE"
        if complete
        else "IU splits + feature extraction: INCOMPLETE — " + "; ".join(reasons[:5])
    )

    lines = [
        "",
        f"## Verification run — {utc_now()}",
        "",
        f"- Device: `{device}`",
        f"- Python: `{resolved_config()['python'].split()[0]}`",
        f"- Torch: `{resolved_config()['versions']['packages']['torch']}`",
        f"- IU splits: rows={split_info.get('rows')} md5=`{split_info.get('md5')}` counts={split_info.get('split_counts')}",
        f"- Claim CSVs: IU={EXPECTED_IU_CLAIMS}, CheXpert core={EXPECTED_CHEX_CLAIMS}",
        "",
        "| cache | shape | dtype | rows | nan/inf | L2 norm min..max | dup study_keys | failures | duration s | size bytes | SHA-256 | re-embed 5 cos min/mean |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in cache_rows:
        if row.get("ok"):
            lines.append(
                f"| {row['dataset']} | {tuple(row['shape'])} | {row['dtype']} | {row['rows']} | "
                f"{row['nan']}/{row['inf']} | {row['norm_min']:.8f}..{row['norm_max']:.8f} | "
                f"{row['duplicate_study_keys']} | {row['failures']} | {row['duration_seconds']:.1f} | "
                f"{row['size_bytes']} | `{row['sha256']}` | {row['reembed_cos_min']:.8f}/{row['reembed_cos_mean']:.8f} |"
            )
        else:
            lines.append(f"| {row['dataset']} | FAILED: {row.get('error')} | | | | | | | | | | |")
    if text_info.get("ok"):
        lines.append(
            f"| claim_templates | {tuple(text_info['shape'])} | {text_info['dtype']} | {text_info['rows']} | "
            f"{text_info['nan']}/{text_info['inf']} | {text_info['norm_min']:.8f}..{text_info['norm_max']:.8f} | "
            f"(dup strings {text_info['duplicate_strings']}) | 0 | n/a | {text_info['size_bytes']} | "
            f"`{text_info['sha256']}` | {text_info['reembed_cos_min']:.8f}/{text_info['reembed_cos_mean']:.8f} |"
        )
        cos_parts = ", ".join(f"{k}: {v:.6f}" for k, v in text_info["present_absent_cosines"].items())
        lines.append("")
        lines.append(f"- Present/absent template cosines: {cos_parts}")
    else:
        lines.append(f"| claim_templates | FAILED: {text_info.get('error')} | | | | | | | | | | |")
    lines.extend(["", f"- Failures log rows: {failures_log_count}", f"- Verdict: `{verdict}`", ""])
    append_report(lines)

    payload = resolved_config(
        {
            "verification_timestamp_utc": utc_now(),
            "iu_splits": split_info,
            "image_caches": cache_rows,
            "text_cache": text_info,
            "failures_log_rows": failures_log_count,
            "reasons": reasons,
            "verdict": verdict,
        }
    )
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    write_json(LOGS_DIR / "feature_extraction_verification.json", payload)

    print("\nStep 5 — Verification summary:", flush=True)
    for row in cache_rows:
        if row.get("ok"):
            print(
                f"  {row['dataset']}: shape={tuple(row['shape'])} dtype={row['dtype']} rows={row['rows']} "
                f"nan={row['nan']} inf={row['inf']} norms={row['norm_min']:.8f}..{row['norm_max']:.8f} "
                f"dup_keys={row['duplicate_study_keys']} failures={row['failures']} "
                f"sha256={row['sha256']} size={row['size_bytes']} duration={row['duration_seconds']:.1f}s "
                f"reembed5_cos_min={row['reembed_cos_min']:.8f} mean={row['reembed_cos_mean']:.8f}",
                flush=True,
            )
        else:
            print(f"  {row['dataset']}: FAILED {row.get('error')}", flush=True)
    if text_info.get("ok"):
        print(
            f"  claim_template_features: shape={tuple(text_info['shape'])} dtype={text_info['dtype']} "
            f"rows={text_info['rows']} nan={text_info['nan']} inf={text_info['inf']} "
            f"norms={text_info['norm_min']:.8f}..{text_info['norm_max']:.8f} "
            f"dup_strings={text_info['duplicate_strings']} sha256={text_info['sha256']} "
            f"size={text_info['size_bytes']} reembed5_cos_min={text_info['reembed_cos_min']:.8f} "
            f"mean={text_info['reembed_cos_mean']:.8f}",
            flush=True,
        )
        for finding, cos in text_info["present_absent_cosines"].items():
            print(f"    present/absent cosine — {finding}: {cos:.8f}", flush=True)
    else:
        print(f"  claim_template_features: FAILED {text_info.get('error')}", flush=True)
    print(f"  IU splits: rows={split_info.get('rows')} md5={split_info.get('md5')} counts={split_info.get('split_counts')}", flush=True)
    print(f"  Failures log rows: {failures_log_count}", flush=True)
    if reasons:
        print("  Problems: " + "; ".join(reasons), flush=True)
    print(verdict, flush=True)
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
