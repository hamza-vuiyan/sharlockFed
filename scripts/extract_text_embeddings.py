#!/usr/bin/env python3
"""Cache frozen MedCLIP/Bio_ClinicalBERT text embeddings for the 10 claim templates."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from sharlockfed.config import (  # noqa: E402
    EXPECTED_CLAIM_TEMPLATES,
    FEATURES_DIR,
    MEDCLIP_SHA256,
    MEDCLIP_TEXT_DIM,
    SEED,
    get_device,
    metadata_json,
    print_startup,
    resolved_config,
    seed_everything,
    sha256_file,
    tensor_to_numpy,
    utc_now,
    write_json,
)
from sharlockfed.encoders import load_text_encoder  # noqa: E402

TEMPLATES = [
    ("Atelectasis", "present", "Atelectasis is present."),
    ("Atelectasis", "absent", "No atelectasis is present."),
    ("Cardiomegaly", "present", "Cardiomegaly is present."),
    ("Cardiomegaly", "absent", "No cardiomegaly is present."),
    ("Consolidation", "present", "Consolidation is present."),
    ("Consolidation", "absent", "No consolidation is present."),
    ("Edema", "present", "Edema is present."),
    ("Edema", "absent", "No edema is present."),
    ("Pleural Effusion", "present", "A pleural effusion is present."),
    ("Pleural Effusion", "absent", "No pleural effusion is present."),
]


def main() -> int:
    print_startup("extract_text_embeddings")
    seed_everything(SEED)
    device = get_device()
    torch.set_grad_enabled(False)

    if len(TEMPLATES) != EXPECTED_CLAIM_TEMPLATES:
        raise RuntimeError("Template count mismatch. STOP.")
    findings = [t[0] for t in TEMPLATES]
    polarities = [t[1] for t in TEMPLATES]
    strings = [t[2] for t in TEMPLATES]

    model, tokenizer, checkpoint_info = load_text_encoder(device)
    tokens = tokenizer(strings, padding=True, truncation=True, return_tensors="pt")
    input_ids = tokens.input_ids.to(device)
    attention_mask = tokens.attention_mask.to(device)
    with torch.inference_mode():
        vectors = model(input_ids, attention_mask)
    features = tensor_to_numpy(F.normalize(vectors.float(), dim=-1)).astype(np.float32)

    if features.shape != (EXPECTED_CLAIM_TEMPLATES, MEDCLIP_TEXT_DIM):
        raise RuntimeError(f"Text feature shape {features.shape} mismatch. STOP.")
    if not np.isfinite(features).all():
        raise RuntimeError("Text features contain NaN/Inf. STOP.")
    norms = np.linalg.norm(features.astype(np.float64), axis=1)
    if float(np.abs(norms - 1.0).max()) > 1e-4:
        raise RuntimeError(f"Text feature L2 norms deviate from 1: {norms}. STOP.")
    if len(set(strings)) != EXPECTED_CLAIM_TEMPLATES:
        raise RuntimeError("Duplicate template strings. STOP.")

    meta = resolved_config(
        {
            "dataset": "claim_templates",
            "rows": int(len(strings)),
            "shape": list(features.shape),
            "dtype": str(features.dtype),
            "templates": [
                {"finding": f, "polarity": p, "text": s}
                for f, p, s in TEMPLATES
            ],
            "checkpoint": checkpoint_info,
            "checkpoint_sha256": MEDCLIP_SHA256,
            "l2_norm_min": float(norms.min()),
            "l2_norm_max": float(norms.max()),
            "l2_norm_mean": float(norms.mean()),
            "timestamp_utc": utc_now(),
        }
    )
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    output = FEATURES_DIR / "claim_template_features.npz"
    tmp = output.with_name(output.name + ".tmp.npz")
    np.savez(
        tmp,
        features=features,
        findings=np.array(findings, dtype=np.str_),
        polarity=np.array(polarities, dtype=np.str_),
        strings=np.array(strings, dtype=np.str_),
        metadata_json=metadata_json(meta),
    )
    tmp.replace(output)

    meta["sha256"] = sha256_file(output)
    meta["size_bytes"] = int(output.stat().st_size)
    write_json(FEATURES_DIR / "claim_template_features.meta.json", meta)

    print(f"Wrote {output} shape={features.shape} dtype={features.dtype} norms=[{norms.min():.8f},{norms.max():.8f}]", flush=True)
    print(f"Token input shape: {tuple(input_ids.shape)} device={device}", flush=True)
    print("Present/absent template cosine similarity per finding:", flush=True)
    for i in range(0, len(strings), 2):
        cos = float(np.dot(features[i].astype(np.float64), features[i + 1].astype(np.float64)))
        print(f"  {findings[i]}: cosine(present, absent) = {cos:.8f}", flush=True)
    print(f"SHA-256: {meta['sha256']} size_bytes={meta['size_bytes']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
