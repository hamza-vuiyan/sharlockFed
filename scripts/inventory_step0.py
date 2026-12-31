#!/usr/bin/env python3
"""Step 0 inventory and alignment gate (read-only).

Fails loudly on row-count, path, claim alignment, or encoder hash mismatch.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from sharlockfed.config import (  # noqa: E402
    BIO_CLINICALBERT_NAME,
    CHEX_CLAIMS,
    CHEX_COHORT_MANIFEST,
    EXPECTED_CHEX_CLAIMS,
    EXPECTED_CHEX_CORE_STUDIES,
    EXPECTED_CHEX_RESERVE_STUDIES,
    EXPECTED_IU_CLAIMS,
    EXPECTED_IU_STUDIES,
    FINDING_LABEL_COLUMNS,
    IMAGE_MEAN,
    IMAGE_SIZE,
    IMAGE_STD,
    IU_CLAIMS,
    IU_IMAGES_ROOT,
    IU_POOL_MANIFEST,
    MEDCLIP_CHECKPOINT,
    MEDCLIP_SHA256,
    print_startup,
    resolve_chex_image_path,
    resolve_data_relative,
    sha256_file,
    source_medclip_candidate,
)
from sharlockfed.encoders import ensure_frozen_checkpoint  # noqa: E402
from sharlockfed.preprocess import preprocess_image  # noqa: E402


def check(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(f"STEP 0 GATE FAILURE: {message}. STOP.")


def main() -> int:
    print_startup("inventory_step0")
    pool = pd.read_csv(IU_POOL_MANIFEST)
    check(len(pool) == EXPECTED_IU_STUDIES, f"iu_master_pool rows={len(pool)}")
    check(pool["uid"].nunique() == EXPECTED_IU_STUDIES, "iu_master_pool uid not unique")
    iu_image_ok = 0
    for filename in pool["image_filename"].astype(str):
        path = IU_IMAGES_ROOT / filename
        check(path.is_file(), f"missing IU image {filename}")
        iu_image_ok += 1
    print(f"IU pool: rows={len(pool)}, unique_uid={pool['uid'].nunique()}, images_present={iu_image_ok}", flush=True)

    cohort = pd.read_csv(CHEX_COHORT_MANIFEST)
    core = cohort[cohort["cohort"] == "core"]
    reserve = cohort[cohort["cohort"] == "reserve"]
    check(len(core) == EXPECTED_CHEX_CORE_STUDIES, f"CheXpert core rows={len(core)}")
    check(len(reserve) == EXPECTED_CHEX_RESERVE_STUDIES, f"CheXpert reserve rows={len(reserve)}")
    check(core["study_key"].nunique() == EXPECTED_CHEX_CORE_STUDIES, "CheXpert core study_key not unique")
    chex_image_ok = 0
    for image_path in core["image_path"].astype(str):
        _, path = resolve_chex_image_path(image_path)
        check(path.is_file(), f"missing CheXpert core image {image_path}")
        chex_image_ok += 1
    print(
        f"CheXpert cohort: core={len(core)}, reserve={len(reserve)}, "
        f"core_images_present={chex_image_ok} "
        "(manifest .jpg suffix re-based to on-disk .png per DataSets downloader line 174)",
        flush=True,
    )

    iu_claims = pd.read_csv(IU_CLAIMS)
    chex_claims = pd.read_csv(CHEX_CLAIMS)
    check(len(iu_claims) == EXPECTED_IU_CLAIMS, f"iu_claims rows={len(iu_claims)}")
    check(len(chex_claims) == EXPECTED_CHEX_CLAIMS, f"chexpert_core_claims rows={len(chex_claims)}")
    iu_orphans = int((~iu_claims["study_id"].astype(str).isin(set(pool["uid"].astype(str)))).sum())
    chex_orphans = int((~chex_claims["study_id"].astype(str).isin(set(core["study_key"].astype(str)))).sum())
    print(
        f"Claims: iu_rows={len(iu_claims)} chex_core_rows={len(chex_claims)} "
        f"iu_orphans={iu_orphans} chex_core_orphans={chex_orphans}",
        flush=True,
    )
    check(iu_orphans == 0, f"iu_claims orphans={iu_orphans}")
    check(chex_orphans == 0, f"chexpert_core_claims orphans={chex_orphans}")

    checkpoint_info = ensure_frozen_checkpoint()
    target_hash = sha256_file(MEDCLIP_CHECKPOINT)
    check(target_hash == MEDCLIP_SHA256, f"frozen checkpoint hash {target_hash}")
    candidate = source_medclip_candidate()
    source_note = ""
    if candidate is not None:
        source_hash = sha256_file(candidate)
        check(source_hash == MEDCLIP_SHA256, f"source checkpoint hash {source_hash}")
        source_note = f" source={candidate} source_size={candidate.stat().st_size}"
    print(
        f"MedCLIP checkpoint: path={MEDCLIP_CHECKPOINT} size={MEDCLIP_CHECKPOINT.stat().st_size} "
        f"sha256={target_hash} expected_match=True{source_note}",
        flush=True,
    )

    sample_iu = IU_IMAGES_ROOT / pool["image_filename"].iloc[0]
    sample_chex = resolve_chex_image_path(core["image_path"].iloc[0])[1]
    for sample in (sample_iu, sample_chex):
        tensor = preprocess_image(sample)
        check(tuple(tensor.shape) == (1, IMAGE_SIZE, IMAGE_SIZE), f"preprocess shape {tuple(tensor.shape)}")
    print(
        "Pilot preprocessing: PIL I* min-max 0-255 else grayscale L; black square pad "
        f"max(w,h,{IMAGE_SIZE}); bicubic resize/center-crop {IMAGE_SIZE}; [0,1]; "
        f"normalize mean={IMAGE_MEAN} std={IMAGE_STD} — matches pilot MedCLIPFeatureExtractor.",
        flush=True,
    )
    from transformers import AutoTokenizer, BertConfig

    try:
        BertConfig.from_pretrained(BIO_CLINICALBERT_NAME, local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(BIO_CLINICALBERT_NAME, local_files_only=True)
        tokenizer_source = "local HF cache"
    except OSError:
        BertConfig.from_pretrained(BIO_CLINICALBERT_NAME)
        tokenizer = AutoTokenizer.from_pretrained(BIO_CLINICALBERT_NAME)
        tokenizer_source = "downloaded from HF Hub"
    print(
        f"Pilot text encoder: {BIO_CLINICALBERT_NAME} tokenizer_source={tokenizer_source} "
        "pooling=average(last-4 layers 1,2,last -> mean over tokens), projection 768->512, L2-normalized",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
