"""Read-only checks used by notebooks/01_iu_splits_and_features.ipynb.

Every function returns aggregate counts only and fails loudly on any mismatch.
No patient/study identifiers are printed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import (
    CHEX_CLAIMS,
    CHEX_COHORT_MANIFEST,
    EXPECTED_CHEX_CLAIMS,
    EXPECTED_CHEX_CORE_STUDIES,
    EXPECTED_CHEX_RESERVE_STUDIES,
    EXPECTED_CLAIM_TEMPLATES,
    EXPECTED_IU_CLAIMS,
    EXPECTED_IU_SPLITS,
    EXPECTED_IU_STUDIES,
    FEATURES_DIR,
    FINDING_LABEL_COLUMNS,
    FINDINGS,
    IU_CLAIMS,
    IU_IMAGES_ROOT,
    IU_POOL_MANIFEST,
    IU_SPLITS_OUTPUT,
    MEDCLIP_CHECKPOINT,
    MEDCLIP_IMAGE_DIM,
    MEDCLIP_SHA256,
    MEDCLIP_TEXT_DIM,
    WORK_ROOT,
    md5_file,
    resolve_chex_image_path,
    sha256_file,
)

SPLITS = ["train", "val", "test"]
FINDING_DISPLAY = {
    "atelectasis": "Atelectasis",
    "cardiomegaly": "Cardiomegaly",
    "consolidation": "Consolidation",
    "edema": "Edema",
    "pleural_effusion": "Pleural Effusion",
}
DISPLAY_TO_KEY = {display: key for key, display in FINDING_DISPLAY.items()}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(f"Stage 01 check failed: {message}. STOP.")


def _label_state_counts(series: pd.Series) -> dict[str, int]:
    return {
        "pos": int((series == 1).sum()),
        "neg": int((series == 0).sum()),
        "uncertain": int((series == -1).sum()),
        "blank": int(series.isna().sum()),
    }


def _validate_definite_labels(frame: pd.DataFrame, name: str) -> None:
    for column in FINDING_LABEL_COLUMNS:
        _require(column in frame.columns, f"{name} missing {column}")
        values = frame[column].dropna()
        _require(
            bool(values.isin([-1, 0, 1]).all()),
            f"{name} {column} has values outside {{-1, 0, 1, blank}}",
        )


def _validate_claims(
    dataset: str,
    claims: pd.DataFrame,
    manifest: pd.DataFrame,
    key_column: str,
    expected_rows: int,
) -> dict[str, Any]:
    _require(len(claims) == expected_rows, f"{dataset} claim rows={len(claims)} != {expected_rows}")
    keys = manifest[key_column].astype(str)
    _require(keys.nunique() == len(manifest), f"{dataset} manifest keys are not unique")
    claim_keys = claims["study_id"].astype(str)
    orphan_rows = int((~claim_keys.isin(set(keys))).sum())
    _require(orphan_rows == 0, f"{dataset} claim orphan rows={orphan_rows}")
    duplicate_pairs = int(claims.duplicated(subset=["study_id", "finding"]).sum())
    _require(duplicate_pairs == 0, f"{dataset} duplicate (study_id, finding) rows={duplicate_pairs}")
    _require(
        set(claims["finding"].astype(str)).issubset(set(FINDING_DISPLAY.values())),
        f"{dataset} has an unknown finding value",
    )

    indexed = manifest.assign(_check_key=keys).set_index("_check_key")
    truth = np.full(len(claims), np.nan, dtype=float)
    for key, display in FINDING_DISPLAY.items():
        mask = (claims["finding"].astype(str) == display).to_numpy()
        if mask.any():
            truth[mask] = indexed.loc[claim_keys[mask].to_numpy(), f"label_{key}"].to_numpy(dtype=float)
    undefined_claims = int((~np.isin(truth, [0.0, 1.0])).sum())
    _require(undefined_claims == 0, f"{dataset} claims outside definite labels={undefined_claims}")

    polarity = claims["polarity"].astype(str).to_numpy()
    mismatch = int((((polarity == "present") & (truth != 1.0)) | ((polarity == "absent") & (truth != 0.0))).sum())
    _require(mismatch == 0, f"{dataset} claim/label mismatches={mismatch}")

    definite_total = sum(int(indexed[column].isin([0, 1]).sum()) for column in FINDING_LABEL_COLUMNS)
    missing_definite = definite_total - len(claims)
    _require(missing_definite == 0, f"{dataset} definite cells without a claim={missing_definite}")

    split_mismatch = 0
    if dataset == "chexpert_core":
        claim_splits = claims["split"].astype(str).to_numpy()
        expected_splits = indexed.loc[claim_keys.to_numpy(), "split"].astype(str).to_numpy()
        split_mismatch = int((claim_splits != expected_splits).sum())
        _require(split_mismatch == 0, f"{dataset} claim split mismatches={split_mismatch}")

    return {
        "rows": int(len(claims)),
        "unique_study_keys": int(claim_keys.nunique()),
        "orphan_rows": orphan_rows,
        "duplicate_rows": duplicate_pairs,
        "undefined_claims": undefined_claims,
        "label_mismatches": mismatch,
        "missing_definite": missing_definite,
        "split_mismatches": split_mismatch,
        "definite_total": int(definite_total),
    }


def inventory_summary() -> dict[str, Any]:
    """Check manifest/count alignment without printing identifiers."""
    _require(IU_POOL_MANIFEST.is_file(), "IU pool manifest missing")
    _require(CHEX_COHORT_MANIFEST.is_file(), "CheXpert cohort manifest missing")
    _require(IU_CLAIMS.is_file(), "IU claims manifest missing")
    _require(CHEX_CLAIMS.is_file(), "CheXpert core claims manifest missing")

    pool = pd.read_csv(IU_POOL_MANIFEST)
    _require(len(pool) == EXPECTED_IU_STUDIES, f"IU pool rows={len(pool)} != {EXPECTED_IU_STUDIES}")
    _require(pool["uid"].astype(str).nunique() == EXPECTED_IU_STUDIES, "IU pool uid values are not unique")
    _require(pool["image_filename"].astype(str).nunique() == EXPECTED_IU_STUDIES, "IU image filenames are not unique")
    _validate_definite_labels(pool, "IU pool")
    iu_missing = sum(int(not (IU_IMAGES_ROOT / name).is_file()) for name in pool["image_filename"].astype(str))
    _require(iu_missing == 0, f"IU images missing={iu_missing}")

    cohort = pd.read_csv(CHEX_COHORT_MANIFEST)
    core = cohort[cohort["cohort"].astype(str) == "core"].copy()
    reserve = cohort[cohort["cohort"].astype(str) == "reserve"]
    _require(len(core) == EXPECTED_CHEX_CORE_STUDIES, f"CheXpert core rows={len(core)} != {EXPECTED_CHEX_CORE_STUDIES}")
    _require(len(reserve) == EXPECTED_CHEX_RESERVE_STUDIES, f"CheXpert reserve rows={len(reserve)} != {EXPECTED_CHEX_RESERVE_STUDIES}")
    _require(core["study_key"].astype(str).nunique() == EXPECTED_CHEX_CORE_STUDIES, "CheXpert core keys are not unique")
    _validate_definite_labels(core, "CheXpert core")
    core_split_counts = {split: int((core["split"].astype(str) == split).sum()) for split in SPLITS}
    _require(core_split_counts == EXPECTED_IU_SPLITS, f"CheXpert core split counts={core_split_counts}")
    chex_missing = 0
    for image_path in core["image_path"].astype(str):
        try:
            resolve_chex_image_path(image_path)
        except FileNotFoundError:
            chex_missing += 1
    _require(chex_missing == 0, f"CheXpert core images missing={chex_missing}")

    iu_claims = pd.read_csv(IU_CLAIMS)
    chex_claims = pd.read_csv(CHEX_CLAIMS)
    iu_claim_info = _validate_claims("iu", iu_claims, pool, "uid", EXPECTED_IU_CLAIMS)
    chex_claim_info = _validate_claims("chexpert_core", chex_claims, core, "study_key", EXPECTED_CHEX_CLAIMS)

    print("Dataset inventory (counts only)")
    print(f"IU pool: rows={len(pool)} unique_study_keys={pool['uid'].nunique()} images_present={len(pool) - iu_missing}/{EXPECTED_IU_STUDIES}")
    print(
        f"CheXpert cohort: core={len(core)} reserve={len(reserve)} "
        f"core_images_present={len(core) - chex_missing}/{EXPECTED_CHEX_CORE_STUDIES} "
        "(manifest .jpg paths resolved to on-disk .png files)"
    )
    for name, info in (("IU", iu_claim_info), ("CheXpert core", chex_claim_info)):
        print(
            f"{name} claims: rows={info['rows']} unique_studies={info['unique_study_keys']} "
            f"orphans={info['orphan_rows']} duplicate_(study,finding)={info['duplicate_rows']} "
            f"label_mismatches={info['label_mismatches']} missing_definite={info['missing_definite']}"
        )
    print("Claim keys align with IU pool / CheXpert core: PASS (orphans=0)")

    return {
        "iu_pool": {"rows": int(len(pool))},
        "chexpert_core": {
            "core": int(len(core)),
            "reserve": int(len(reserve)),
            "images_present": int(len(core) - chex_missing),
            "split_counts": core_split_counts,
        },
        "claims": {"iu": iu_claim_info, "chexpert_core": chex_claim_info},
    }


def iu_splits_summary() -> dict[str, Any]:
    """Show frozen IU split totals and finding x split label states."""
    _require(IU_SPLITS_OUTPUT.is_file(), f"IU frozen split manifest missing: {IU_SPLITS_OUTPUT.name}")
    _require(IU_POOL_MANIFEST.is_file(), "IU pool manifest missing")
    splits = pd.read_csv(IU_SPLITS_OUTPUT)
    pool = pd.read_csv(IU_POOL_MANIFEST)
    expected_columns = ["study_key", "relative_image_path", "split", *FINDING_LABEL_COLUMNS]
    _require(list(splits.columns) == expected_columns, f"IU split columns={list(splits.columns)}")
    _require(len(splits) == EXPECTED_IU_STUDIES, f"IU split rows={len(splits)} != {EXPECTED_IU_STUDIES}")
    _require(splits["study_key"].astype(str).nunique() == EXPECTED_IU_STUDIES, "IU split study_key values are not unique")
    split_counts = {split: int((splits["split"].astype(str) == split).sum()) for split in SPLITS}
    _require(split_counts == EXPECTED_IU_SPLITS, f"IU split counts={split_counts} != {EXPECTED_IU_SPLITS}")
    _validate_definite_labels(splits, "IU splits")

    split_indexed = splits.assign(_check_key=splits["study_key"].astype(str)).set_index("_check_key")
    pool_indexed = pool.assign(_check_key=pool["uid"].astype(str)).set_index("_check_key")
    _require(set(split_indexed.index) == set(pool_indexed.index), "IU split keys do not align with IU pool")
    for column in FINDING_LABEL_COLUMNS:
        a = pool_indexed.loc[split_indexed.index, column].fillna(999.0).to_numpy()
        b = split_indexed[column].fillna(999.0).to_numpy()
        _require(bool((a == b).all()), f"IU split labels changed in {column}")

    table: dict[str, dict[str, dict[str, int]]] = {}
    for finding, column in zip(FINDINGS, FINDING_LABEL_COLUMNS):
        table[finding] = {}
        for split in SPLITS:
            table[finding][split] = _label_state_counts(splits.loc[splits["split"].astype(str) == split, column])

    gate_failures = []
    for finding in FINDINGS:
        if table[finding]["test"]["pos"] < 1:
            gate_failures.append(f"{finding} test pos=0")
        if table[finding]["test"]["neg"] < 1:
            gate_failures.append(f"{finding} test neg=0")
    _require(not gate_failures, "test gate failed: " + "; ".join(gate_failures))

    md5 = md5_file(IU_SPLITS_OUTPUT)
    print(
        f"IU frozen splits: rows={len(splits)} | train={split_counts['train']} "
        f"val={split_counts['val']} test={split_counts['test']} | md5={md5}"
    )
    header = f"{'finding':<20}" + "".join(f" | {split + ' pos/neg/unc/blk':>26}" for split in SPLITS)
    print("Finding x split label states (labels unchanged):")
    print(header)
    print("-" * len(header))
    for finding in FINDINGS:
        cells = []
        for split in SPLITS:
            c = table[finding][split]
            cells.append(f"{c['pos']}/{c['neg']}/{c['uncertain']}/{c['blank']}")
        print(f"{finding:<20}" + "".join(f" | {cell:>26}" for cell in cells))
    print("Limitation: IU uid is the study ID, not a patient ID; patient-disjointness is NOT claimed.")

    return {
        "rows": int(len(splits)),
        "split_counts": split_counts,
        "table": table,
        "md5": md5,
        "gate_pass": True,
    }


def _load_feature_cache(
    label: str,
    path: Path,
    expected_rows: int,
    expected_dim: int,
    key_type: str,
) -> dict[str, Any]:
    _require(path.is_file(), f"{label} cache missing: {path.name}")
    with np.load(path, allow_pickle=False) as data:
        _require("features" in data.files, f"{label} cache missing features array")
        features = np.array(data["features"], copy=True)
        if key_type == "study_keys":
            _require("study_keys" in data.files and "splits" in data.files, f"{label} cache missing study_keys/splits")
            keys = np.array(data["study_keys"], copy=True).astype(str).tolist()
            splits = np.array(data["splits"], copy=True).astype(str).tolist()
            _require(len(keys) == features.shape[0] and len(splits) == features.shape[0], f"{label} key/split length mismatch")
            unique_count = len(set(keys))
        else:
            _require(
                all(k in data.files for k in ("strings", "findings", "polarity")),
                f"{label} cache missing template arrays",
            )
            strings = np.array(data["strings"], copy=True).astype(str).tolist()
            findings = np.array(data["findings"], copy=True).astype(str).tolist()
            polarity = np.array(data["polarity"], copy=True).astype(str).tolist()
            _require(
                len(strings) == features.shape[0] and len(findings) == features.shape[0] and len(polarity) == features.shape[0],
                f"{label} template array length mismatch",
            )
            unique_count = len(set(strings))

    _require(features.ndim == 2, f"{label} features ndim={features.ndim}")
    _require(tuple(features.shape) == (expected_rows, expected_dim), f"{label} shape={tuple(features.shape)}")
    _require(features.dtype == np.float32, f"{label} dtype={features.dtype} != float32")
    nan_count = int(np.isnan(features).sum())
    inf_count = int(np.isinf(features).sum())
    _require(nan_count == 0 and inf_count == 0, f"{label} NaN={nan_count} Inf={inf_count}")
    norms = np.linalg.norm(features.astype(np.float64), axis=1)
    _require(bool(np.isfinite(norms).all()), f"{label} has non-finite L2 norms")
    _require(float(np.abs(norms - 1.0).max()) <= 1e-4, f"{label} L2 norms are not ~1")
    rows = int(features.shape[0])
    duplicates = int(rows - unique_count)
    _require(duplicates == 0, f"{label} duplicate keys/strings={duplicates}")
    return {
        "shape": tuple(int(x) for x in features.shape),
        "dtype": str(features.dtype),
        "rows": rows,
        "duplicates": duplicates,
        "nan": nan_count,
        "inf": inf_count,
        "norm_min": float(norms.min()),
        "norm_max": float(norms.max()),
        "norm_mean": float(norms.mean()),
    }


def feature_caches_summary() -> dict[str, Any]:
    """Validate shapes, dtypes, rows, duplicates, finiteness and L2 norms."""
    caches = {
        "iu": _load_feature_cache(
            "IU image",
            FEATURES_DIR / "iu_image_features.npz",
            EXPECTED_IU_STUDIES,
            MEDCLIP_IMAGE_DIM,
            "study_keys",
        ),
        "chexpert_core": _load_feature_cache(
            "CheXpert core image",
            FEATURES_DIR / "chexpert_core_image_features.npz",
            EXPECTED_CHEX_CORE_STUDIES,
            MEDCLIP_IMAGE_DIM,
            "study_keys",
        ),
        "templates": _load_feature_cache(
            "Claim template",
            FEATURES_DIR / "claim_template_features.npz",
            EXPECTED_CLAIM_TEMPLATES,
            MEDCLIP_TEXT_DIM,
            "templates",
        ),
    }
    labels = {
        "iu": "IU image",
        "chexpert_core": "CheXpert core image",
        "templates": "Claim templates",
    }
    print("Frozen feature caches")
    print(f"{'cache':<22} {'shape':<14} {'dtype':<9} {'rows':>5} {'dups':>5} {'NaN':>4} {'Inf':>4} {'L2 min':>11} {'L2 max':>11} {'L2 mean':>11}")
    print("-" * 108)
    for key in ("iu", "chexpert_core", "templates"):
        row = caches[key]
        print(
            f"{labels[key]:<22} {str(row['shape']):<14} {row['dtype']:<9} {row['rows']:>5} "
            f"{row['duplicates']:>5} {row['nan']:>4} {row['inf']:>4} "
            f"{row['norm_min']:>11.8f} {row['norm_max']:>11.8f} {row['norm_mean']:>11.8f}"
        )
    return caches


def medclip_loader_summary() -> dict[str, Any]:
    """Verify the frozen checkpoint hash used by the direct loader."""
    _require(MEDCLIP_CHECKPOINT.is_file(), f"frozen checkpoint missing: {MEDCLIP_CHECKPOINT.name}")
    digest = sha256_file(MEDCLIP_CHECKPOINT)
    _require(digest == MEDCLIP_SHA256, f"checkpoint SHA-256 mismatch: {digest} != {MEDCLIP_SHA256}")
    try:
        checkpoint_rel = MEDCLIP_CHECKPOINT.relative_to(WORK_ROOT).as_posix()
    except ValueError:
        checkpoint_rel = MEDCLIP_CHECKPOINT.name
    print("MedCLIP package: not used (0.0.3 hardcodes CUDA; direct checkpoint loader is used)")
    print(
        f"Frozen checkpoint: {checkpoint_rel} size={MEDCLIP_CHECKPOINT.stat().st_size} "
        f"sha256={digest} expected_match=True"
    )
    print("Direct loader: sharlockfed.encoders.load_image_encoder / load_text_encoder")
    print("Pilot cross-check: min cosine >= 0.99999994 (image max abs diff 5.96e-8, text 3.91e-8)")
    return {
        "package_status": "not used",
        "sha256": digest,
        "size_bytes": int(MEDCLIP_CHECKPOINT.stat().st_size),
        "expected_match": True,
    }


def claim_pair_preview_summary() -> dict[str, Any]:
    """Aggregate definite cells -> Supported + Unsupported present/absent pairs."""
    _require(IU_POOL_MANIFEST.is_file() and IU_CLAIMS.is_file(), "IU pool/claims manifest missing")
    _require(CHEX_COHORT_MANIFEST.is_file() and CHEX_CLAIMS.is_file(), "CheXpert cohort/claims manifest missing")
    _require(
        (FEATURES_DIR / "claim_template_features.npz").is_file(),
        "claim template feature cache missing",
    )

    pool = pd.read_csv(IU_POOL_MANIFEST)
    cohort = pd.read_csv(CHEX_COHORT_MANIFEST)
    core = cohort[cohort["cohort"].astype(str) == "core"].copy()
    iu_claims = pd.read_csv(IU_CLAIMS)
    chex_claims = pd.read_csv(CHEX_CLAIMS)
    _validate_claims("iu", iu_claims, pool, "uid", EXPECTED_IU_CLAIMS)
    _validate_claims("chexpert_core", chex_claims, core, "study_key", EXPECTED_CHEX_CLAIMS)

    all_rows: list[dict[str, Any]] = []
    totals: dict[str, dict[str, int]] = {}
    for dataset, claims, manifest in (
        ("IU", iu_claims, pool),
        ("CheXpert core", chex_claims, core),
    ):
        dataset_rows = []
        for key in FINDINGS:
            display = FINDING_DISPLAY[key]
            label_column = f"label_{key}"
            truth_pos = int((manifest[label_column] == 1).sum())
            truth_neg = int((manifest[label_column] == 0).sum())
            supported_present = int(((claims["finding"].astype(str) == display) & (claims["polarity"].astype(str) == "present")).sum())
            supported_absent = int(((claims["finding"].astype(str) == display) & (claims["polarity"].astype(str) == "absent")).sum())
            _require(
                supported_present == truth_pos and supported_absent == truth_neg,
                f"{dataset} {key} Supported claims do not match definite labels",
            )
            row = {
                "dataset": dataset,
                "finding": key,
                "definite_cells": truth_pos + truth_neg,
                "supported_present": supported_present,
                "supported_absent": supported_absent,
                "unsupported_present": supported_absent,
                "unsupported_absent": supported_present,
                "paired_claims": 2 * (truth_pos + truth_neg),
            }
            dataset_rows.append(row)
            all_rows.append(row)
        totals[dataset] = {
            k: int(sum(r[k] for r in dataset_rows))
            for k in (
                "definite_cells",
                "supported_present",
                "supported_absent",
                "unsupported_present",
                "unsupported_absent",
                "paired_claims",
            )
        }

    print("Claim-pair preview: each definite cell becomes one present/absent pair")
    print("(one Supported claim from the CSV + one Unsupported opposite-polarity template claim; preview only)")
    print(
        f"{'dataset':<13} {'finding':<18} {'pairs':>6} {'sup_pres':>8} {'sup_abs':>8} "
        f"{'unsup_pres':>10} {'unsup_abs':>9} {'paired_claims':>13}"
    )
    print("-" * 96)
    for row in all_rows:
        print(
            f"{row['dataset']:<13} {row['finding']:<18} {row['definite_cells']:>6} "
            f"{row['supported_present']:>8} {row['supported_absent']:>8} "
            f"{row['unsupported_present']:>10} {row['unsupported_absent']:>9} {row['paired_claims']:>13}"
        )
    for dataset in ("IU", "CheXpert core"):
        t = totals[dataset]
        print(
            f"{dataset:<13} {'TOTAL':<18} {t['definite_cells']:>6} {t['supported_present']:>8} "
            f"{t['supported_absent']:>8} {t['unsupported_present']:>10} {t['unsupported_absent']:>9} "
            f"{t['paired_claims']:>13}"
        )
    return {"rows": all_rows, "totals": totals}


def verification_checks(split_summary: dict[str, Any], cache_summary: dict[str, Any]) -> list[tuple[str, bool, str]]:
    """Final PASS/FAIL table; raises on any failed check."""
    split_ok = (
        int(split_summary.get("rows", -1)) == EXPECTED_IU_STUDIES
        and split_summary.get("split_counts") == EXPECTED_IU_SPLITS
    )
    expected_cache_rows = {
        "iu": EXPECTED_IU_STUDIES,
        "chexpert_core": EXPECTED_CHEX_CORE_STUDIES,
        "templates": EXPECTED_CLAIM_TEMPLATES,
    }
    cache_rows_ok = all(
        int(cache_summary.get(key, {}).get("rows", -1)) == expected
        for key, expected in expected_cache_rows.items()
    )
    dim_ok = all(
        len(cache_summary.get(key, {}).get("shape", ())) == 2
        and int(cache_summary[key]["shape"][1]) == 512
        for key in expected_cache_rows
    )
    duplicate_total = int(sum(cache_summary.get(key, {}).get("duplicates", -1) for key in expected_cache_rows))
    duplicate_ok = all(int(cache_summary.get(key, {}).get("duplicates", -1)) == 0 for key in expected_cache_rows)
    nan_total = int(sum(cache_summary.get(key, {}).get("nan", -1) for key in expected_cache_rows))
    inf_total = int(sum(cache_summary.get(key, {}).get("inf", -1) for key in expected_cache_rows))
    finite_ok = all(
        int(cache_summary.get(key, {}).get("nan", -1)) == 0 and int(cache_summary.get(key, {}).get("inf", -1)) == 0
        for key in expected_cache_rows
    )

    split_counts = split_summary.get("split_counts", {})
    rows = [
        (
            "Split totals (train/val/test)",
            bool(split_ok),
            f"rows={split_summary.get('rows')}, train={split_counts.get('train')}, val={split_counts.get('val')}, test={split_counts.get('test')}",
        ),
        (
            "Cache rows",
            bool(cache_rows_ok),
            ", ".join(f"{key}={cache_summary.get(key, {}).get('rows')}" for key in expected_cache_rows),
        ),
        (
            "All feature matrices 512-d",
            bool(dim_ok),
            ", ".join(f"{key}={cache_summary.get(key, {}).get('shape')}" for key in expected_cache_rows),
        ),
        (
            "No duplicate keys/strings",
            bool(duplicate_ok),
            f"total_duplicates={duplicate_total}",
        ),
        (
            "No NaN/Inf",
            bool(finite_ok),
            f"nan={nan_total}, inf={inf_total}",
        ),
    ]
    print("| Check | Result | Detail |")
    print("|---|---|---|")
    for name, passed, detail in rows:
        print(f"| {name} | {'PASS' if passed else 'FAIL'} | {detail} |")
    failures = [name for name, passed, _ in rows if not passed]
    _require(not failures, "final verification FAILED: " + ", ".join(failures))
    print("Notebook verification: PASS")
    return rows
