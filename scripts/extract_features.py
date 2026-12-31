#!/usr/bin/env python3
"""Frozen MedCLIP-ResNet50 image feature extraction for IU and CheXpert core.

Usage:
  python scripts/extract_features.py --smoke
  python scripts/extract_features.py --batch-size 16 --num-workers 2

Writes:
  data/features/iu_image_features.npz              (3199, 512) float32 L2-normalized
  data/features/chexpert_core_image_features.npz   (3199, 512) float32 L2-normalized
  data/features/*_image_features_index.csv
  data/features/feature_extraction_metadata.json
  logs/feature_extraction_failures.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from sharlockfed.config import (  # noqa: E402
    CHUNK_SIZE,
    CHEX_COHORT_MANIFEST,
    DEFAULT_BATCH_SIZE,
    EXPECTED_CHEX_CORE_STUDIES,
    EXPECTED_CHEX_RESERVE_STUDIES,
    EXPECTED_IU_SPLITS,
    EXPECTED_IU_STUDIES,
    FAILURES_LOG,
    FEATURE_METADATA,
    FEATURES_DIR,
    FINDING_LABEL_COLUMNS,
    IU_POOL_MANIFEST,
    IU_SPLITS_OUTPUT,
    LOGS_DIR,
    MEDCLIP_IMAGE_DIM,
    MEDCLIP_SHA256,
    SEED,
    default_num_workers,
    get_device,
    metadata_json,
    pin_memory_enabled,
    print_startup,
    read_json,
    resolve_chex_image_path,
    resolve_data_relative,
    resolved_config,
    seed_everything,
    sha256_file,
    tensor_to_numpy,
    utc_now,
    write_json,
)
from sharlockfed.encoders import ensure_frozen_checkpoint, load_image_encoder  # noqa: E402
from sharlockfed.preprocess import preprocess_image  # noqa: E402

FINDINGS_TITLE = {
    "atelectasis": "Atelectasis",
    "cardiomegaly": "Cardiomegaly",
    "consolidation": "Consolidation",
    "edema": "Edema",
    "pleural_effusion": "Pleural Effusion",
}


def load_iu_tasks() -> list[dict]:
    if not IU_SPLITS_OUTPUT.is_file():
        raise FileNotFoundError(f"Missing IU splits manifest: {IU_SPLITS_OUTPUT}. Run assign_iu_splits.py first. STOP.")
    splits = pd.read_csv(IU_SPLITS_OUTPUT)
    if len(splits) != EXPECTED_IU_STUDIES:
        raise RuntimeError(f"iu_splits.csv rows={len(splits)}, expected {EXPECTED_IU_STUDIES}. STOP.")
    if splits["study_key"].astype(str).nunique() != EXPECTED_IU_STUDIES:
        raise RuntimeError("iu_splits.csv study_key values are not unique. STOP.")
    counts = splits["split"].value_counts().to_dict()
    if counts != EXPECTED_IU_SPLITS:
        raise RuntimeError(f"iu_splits.csv split counts {counts} != {EXPECTED_IU_SPLITS}. STOP.")
    expected_cols = ["study_key", "relative_image_path", "split", *FINDING_LABEL_COLUMNS]
    if list(splits.columns) != expected_cols:
        raise RuntimeError(f"iu_splits.csv columns {list(splits.columns)} != {expected_cols}. STOP.")

    pool = pd.read_csv(IU_POOL_MANIFEST)
    if len(pool) != EXPECTED_IU_STUDIES:
        raise RuntimeError(f"iu_master_pool.csv rows={len(pool)}, expected {EXPECTED_IU_STUDIES}. STOP.")
    if set(splits["study_key"].astype(str)) != set(pool["uid"].astype(str)):
        raise RuntimeError("iu_splits.csv study_keys do not align with iu_master_pool.csv. STOP.")
    pool_indexed = pool.set_index(pool["uid"].astype(str))
    split_indexed = splits.set_index(splits["study_key"].astype(str))
    for column in FINDING_LABEL_COLUMNS:
        a = pool_indexed.loc[split_indexed.index, column].fillna(999)
        b = split_indexed[column].fillna(999)
        if not (a.to_numpy() == b.to_numpy()).all():
            raise RuntimeError(f"iu_splits.csv label column {column} differs from pool. STOP.")

    tasks = []
    for row in splits.itertuples(index=False):
        relative = str(row.relative_image_path)
        if relative.startswith("/"):
            raise RuntimeError(f"iu_splits.csv image_path is absolute: {relative}. STOP.")
        abs_path = resolve_data_relative(relative)
        tasks.append(
            {
                "study_key": str(row.study_key),
                "split": str(row.split),
                "relative_image_path": relative,
                "abs_path": abs_path,
            }
        )
    return tasks


def load_chexpert_core_tasks() -> list[dict]:
    cohort = pd.read_csv(CHEX_COHORT_MANIFEST)
    total_core = int((cohort["cohort"] == "core").sum())
    total_reserve = int((cohort["cohort"] == "reserve").sum())
    if total_core != EXPECTED_CHEX_CORE_STUDIES:
        raise RuntimeError(f"CheXpert core rows={total_core}, expected {EXPECTED_CHEX_CORE_STUDIES}. STOP.")
    if total_reserve != EXPECTED_CHEX_RESERVE_STUDIES:
        raise RuntimeError(f"CheXpert reserve rows={total_reserve}, expected {EXPECTED_CHEX_RESERVE_STUDIES}. STOP.")
    core = cohort[cohort["cohort"] == "core"].copy()  # manifest order preserved
    if len(core) != EXPECTED_CHEX_CORE_STUDIES:
        raise RuntimeError(f"CheXpert core filtered rows={len(core)}. STOP.")
    if core["study_key"].nunique() != EXPECTED_CHEX_CORE_STUDIES:
        raise RuntimeError("CheXpert core study_key values are not unique. STOP.")
    counts = core["split"].value_counts().to_dict()
    if counts != EXPECTED_IU_SPLITS:
        raise RuntimeError(f"CheXpert core split counts {counts} != {EXPECTED_IU_SPLITS}. STOP.")

    tasks = []
    for row in core.itertuples(index=False):
        relative, abs_path = resolve_chex_image_path(str(row.image_path))
        tasks.append(
            {
                "study_key": str(row.study_key),
                "split": str(row.split),
                "relative_image_path": relative,
                "abs_path": abs_path,
            }
        )
    return tasks


class ImageDataset(Dataset):
    def __init__(self, tasks: list[dict]):
        self.tasks = tasks

    def __len__(self) -> int:
        return len(self.tasks)

    def __getitem__(self, index: int):
        task = self.tasks[index]
        try:
            return preprocess_image(task["abs_path"]), index, ""
        except Exception as error:  # logged and skipped; index still accounts for row
            return torch.zeros(1, 224, 224, dtype=torch.float32), index, f"{type(error).__name__}: {error}"


def init_failures_log() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    with FAILURES_LOG.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["timestamp_utc", "dataset", "study_key", "relative_image_path", "error"])


def append_failure(dataset: str, task: dict, error: str) -> None:
    with FAILURES_LOG.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([utc_now(), dataset, task["study_key"], task["relative_image_path"], error])


def save_partial(path: Path, tasks: list[dict], completed: dict, duration: float) -> None:
    keys, splits, feats = [], [], []
    for task in tasks:
        key = task["study_key"]
        if key in completed:
            feat, split = completed[key]
            keys.append(key)
            splits.append(split)
            feats.append(feat)
    features = np.stack(feats).astype(np.float32) if feats else np.zeros((0, MEDCLIP_IMAGE_DIM), dtype=np.float32)
    meta = {"duration_seconds": float(duration), "completed": len(keys), "updated_utc": utc_now()}
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(
        tmp,
        features=features,
        study_keys=np.array(keys, dtype=np.str_),
        splits=np.array(splits, dtype=np.str_),
        metadata_json=metadata_json(meta),
    )
    tmp.replace(path)


def load_partial(path: Path, tasks: list[dict]) -> tuple[dict, float]:
    if not path.is_file():
        return {}, 0.0
    data = np.load(path, allow_pickle=False)
    features = data["features"]
    keys = [str(k) for k in data["study_keys"].tolist()]
    splits = [str(s) for s in data["splits"].tolist()]
    if features.ndim != 2 or features.shape[1] != MEDCLIP_IMAGE_DIM or features.dtype != np.float32:
        raise RuntimeError(f"Partial cache has bad shape/dtype: {features.shape} {features.dtype}. STOP.")
    if len(keys) != len(features) or len(keys) != len(splits):
        raise RuntimeError("Partial cache array length mismatch. STOP.")
    if len(set(keys)) != len(keys):
        raise RuntimeError("Partial cache has duplicate study_keys. STOP.")
    if not np.isfinite(features).all():
        raise RuntimeError("Partial cache has NaN/Inf. STOP.")
    task_keys = {t["study_key"] for t in tasks}
    unknown = set(keys) - task_keys
    if unknown:
        raise RuntimeError(f"Partial cache has {len(unknown)} keys not in task list. STOP.")
    completed = {
        key: (features[i].astype(np.float32, copy=True), splits[i])
        for i, key in enumerate(keys)
    }
    duration = 0.0
    if "metadata_json" in data:
        try:
            duration = float(json.loads(str(data["metadata_json"]))["duration_seconds"])
        except Exception:
            duration = 0.0
    return completed, duration


def smoke_test(args, device) -> None:
    info = ensure_frozen_checkpoint()
    print(f"Encoder checkpoint: path={info['path']} sha256={info['sha256']} copied={info['copied']}", flush=True)
    try:
        import importlib.metadata as md

        medclip_version = md.version("medclip")
    except Exception:
        medclip_version = "not-installed (exact medclip 0.0.3 architecture loaded from verified state_dict)"
    print(f"medclip package: {medclip_version}", flush=True)

    iu_tasks = load_iu_tasks()
    chex_tasks = load_chexpert_core_tasks()
    selected = iu_tasks[:4] + chex_tasks[:4]
    model, _ = load_image_encoder(device)

    pixels = torch.stack([preprocess_image(t["abs_path"]) for t in selected])
    model.eval()
    start = time.perf_counter()
    with torch.inference_mode():
        feats = model(pixels.to(device))
    elapsed = time.perf_counter() - start
    feats = tensor_to_numpy(F.normalize(feats.float(), dim=-1)).astype(np.float32)
    norms = np.linalg.norm(feats.astype(np.float64), axis=1)
    if feats.shape != (8, MEDCLIP_IMAGE_DIM):
        raise RuntimeError(f"Smoke output shape {feats.shape} != (8, {MEDCLIP_IMAGE_DIM}). STOP.")
    if not np.isfinite(feats).all():
        raise RuntimeError("Smoke output contains NaN/Inf. STOP.")
    seconds_per_image = elapsed / len(selected)
    estimated_total = seconds_per_image * (EXPECTED_IU_STUDIES + EXPECTED_CHEX_CORE_STUDIES)
    print(f"Smoke images: 8 (4 IU + 4 CheXpert core)", flush=True)
    print(f"Smoke output shape: {feats.shape} (expect 512 per row)", flush=True)
    print(f"Smoke L2 norms: min={norms.min():.8f} max={norms.max():.8f} mean={norms.mean():.8f}", flush=True)
    print(f"Device: {device}", flush=True)
    print(f"Smoke elapsed: {elapsed:.3f}s; seconds/image={seconds_per_image:.4f}", flush=True)
    print(f"Estimated total for 6,398 images (label estimate): {estimated_total/60.0:.2f} min", flush=True)


def extract_dataset(name: str, tasks: list[dict], args, device, model, run_context: dict) -> dict | None:
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    partial_path = FEATURES_DIR / f"{name}_image_features.partial.npz"
    final_path = FEATURES_DIR / f"{name}_image_features.npz"
    index_path = FEATURES_DIR / f"{name}_image_features_index.csv"
    index_meta_path = FEATURES_DIR / f"{name}_image_features_index.meta.json"

    completed, base_duration = load_partial(partial_path, tasks)
    if completed:
        print(f"[{name}] resume: {len(completed)}/{len(tasks)} study_keys already completed; skipping them.", flush=True)
    else:
        print(f"[{name}] start: 0/{len(tasks)} completed.", flush=True)

    failures = []
    processed_this_run = 0
    start = time.perf_counter()
    n_batches_this_run = 0
    bytes_this_run = 0

    for chunk_start in range(0, len(tasks), args.chunk_size):
        chunk = tasks[chunk_start:chunk_start + args.chunk_size]
        pending = [t for t in chunk if t["study_key"] not in completed]
        if not pending:
            continue

        dataset = ImageDataset(pending)
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=pin_memory_enabled(device),
        )
        for batch_pixels, batch_indices, batch_errors in loader:
            good_positions = []
            good_pixels = []
            for b, error in enumerate(batch_errors):
                if str(error):
                    task = pending[int(batch_indices[b])]
                    failures.append((task["study_key"], task["relative_image_path"], str(error)))
                    append_failure(name, task, str(error))
                    print(f"[{name}] FAILURE study_key={task['study_key']} path={task['relative_image_path']} error={error}", flush=True)
                else:
                    good_positions.append(int(batch_indices[b]))
                    good_pixels.append(batch_pixels[b])

            if good_pixels:
                pixels = torch.stack(good_pixels).to(device)
                with torch.inference_mode():
                    out = model(pixels)
                vectors = tensor_to_numpy(F.normalize(out.float(), dim=-1)).astype(np.float32)
                if not np.isfinite(vectors).all():
                    raise RuntimeError(f"[{name}] model produced NaN/Inf embeddings. STOP.")
                for pos, vector in zip(good_positions, vectors):
                    task = pending[pos]
                    completed[task["study_key"]] = (vector, task["split"])
                processed_this_run += len(good_positions)
                bytes_this_run += len(good_positions)

            n_batches_this_run += 1
            elapsed_run = time.perf_counter() - start
            remaining = len(tasks) - len(completed)
            if processed_this_run > 0:
                rate = processed_this_run / max(elapsed_run, 1e-9)
                eta = remaining / max(rate, 1e-9)
                speed = f"{rate:.2f} img/s ETA {eta:.0f}s"
            else:
                speed = "ETA na"
            print(
                f"[{name}] {len(completed)}/{len(tasks)} processed "
                f"(chunk {chunk_start}-{min(chunk_start + args.chunk_size, len(tasks))}, "
                f"batch {n_batches_this_run}, {speed})",
                flush=True,
            )

        save_partial(partial_path, tasks, completed, base_duration + (time.perf_counter() - start))

    missing = [t for t in tasks if t["study_key"] not in completed]
    duration_total = float(base_duration + (time.perf_counter() - start))

    # Always build index CSV accounting for every task row.
    index_rows = []
    for i, task in enumerate(tasks):
        key = task["study_key"]
        if key in completed:
            norm = float(np.linalg.norm(completed[key][0].astype(np.float64)))
            status = "ok"
        else:
            norm = ""
            status = "failed"
        index_rows.append(
            {
                "row": i,
                "study_key": key,
                "split": task["split"],
                "relative_image_path": task["relative_image_path"],
                "status": status,
                "l2_norm": norm,
            }
        )
    index_df = pd.DataFrame(index_rows)
    index_tmp = index_path.with_name(index_path.name + ".tmp")
    index_df.to_csv(index_tmp, index=False)
    index_tmp.replace(index_path)

    if missing:
        print(f"[{name}] INCOMPLETE: {len(missing)} images missing/failed; see {FAILURES_LOG}. STOP.", flush=True)
        return {
            "dataset": name,
            "complete": False,
            "rows": len(tasks),
            "completed": len(completed),
            "missing": len(missing),
            "failures": len(failures),
            "duration_seconds": duration_total,
        }

    keys = [t["study_key"] for t in tasks]
    splits = [t["split"] for t in tasks]
    features = np.stack([completed[k][0] for k in keys]).astype(np.float32)
    norms = np.linalg.norm(features.astype(np.float64), axis=1)
    if features.shape != (len(tasks), MEDCLIP_IMAGE_DIM):
        raise RuntimeError(f"[{name}] final shape {features.shape} mismatch. STOP.")
    if features.dtype != np.float32:
        raise RuntimeError(f"[{name}] final dtype {features.dtype} != float32. STOP.")
    if not np.isfinite(features).all():
        raise RuntimeError(f"[{name}] final features contain NaN/Inf. STOP.")
    if len(set(keys)) != len(keys):
        raise RuntimeError(f"[{name}] duplicate study_keys in final cache. STOP.")
    if float(np.abs(norms - 1.0).max()) > 1e-4:
        raise RuntimeError(f"[{name}] L2 norms deviate from 1: min={norms.min()} max={norms.max()}. STOP.")

    entry = {
        "dataset": name,
        "complete": True,
        "rows": int(len(tasks)),
        "shape": list(features.shape),
        "dtype": str(features.dtype),
        "l2_norm_min": float(norms.min()),
        "l2_norm_max": float(norms.max()),
        "l2_norm_mean": float(norms.mean()),
        "duration_seconds": duration_total,
        "failures": len(failures),
        "checkpoint_sha256": MEDCLIP_SHA256,
        "timestamp_utc": utc_now(),
        "batch_size": int(args.batch_size),
        "num_workers": int(args.num_workers),
        "chunk_size": int(args.chunk_size),
    }
    full_meta = dict(run_context)
    full_meta["dataset_result"] = entry

    tmp = final_path.with_name(final_path.name + ".tmp.npz")
    np.savez(
        tmp,
        features=features,
        study_keys=np.array(keys, dtype=np.str_),
        splits=np.array(splits, dtype=np.str_),
        metadata_json=metadata_json(full_meta),
    )
    tmp.replace(final_path)
    if partial_path.exists():
        partial_path.unlink()

    entry["sha256"] = sha256_file(final_path)
    entry["size_bytes"] = int(final_path.stat().st_size)
    full_meta["dataset_result"] = entry
    write_json(index_meta_path, full_meta)
    print(
        f"[{name}] COMPLETE rows={len(tasks)} shape={features.shape} "
        f"norms=[{norms.min():.8f},{norms.max():.8f}] failures={len(failures)} "
        f"duration={duration_total:.1f}s sha256={entry['sha256']} "
        f"size={entry['size_bytes']}",
        flush=True,
    )
    return entry


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Run 8-image encoder smoke test only.")
    parser.add_argument("--dataset", choices=["all", "iu", "chexpert_core"], default="all")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    args = parser.parse_args()
    if args.num_workers is None:
        args.num_workers = default_num_workers()
    if args.batch_size < 1 or args.chunk_size < 1 or args.num_workers < 0:
        raise SystemExit("batch-size/chunk-size must be >=1 and num-workers >=0")

    print_startup("extract_features" + ("_smoke" if args.smoke else ""))
    seed_everything(SEED)
    device = get_device()
    torch.set_grad_enabled(False)

    if args.smoke:
        smoke_test(args, device)
        return 0

    init_failures_log()
    model, checkpoint_info = load_image_encoder(device)
    print(f"Encoder ready: sha256={checkpoint_info['sha256']} device={device}", flush=True)
    print(
        f"Config: batch_size={args.batch_size} num_workers={args.num_workers} "
        f"chunk_size={args.chunk_size} pin_memory={pin_memory_enabled(device)}",
        flush=True,
    )

    if not FEATURE_METADATA.is_file():
        all_meta = resolved_config({"datasets": {}})
    else:
        all_meta = read_json(FEATURE_METADATA)
        all_meta["versions"] = resolved_config()["versions"]
        all_meta["timestamp_utc"] = utc_now()
    all_meta.setdefault("datasets", {})

    requested = []
    if args.dataset in ("all", "iu"):
        requested.append(("iu", load_iu_tasks()))
    if args.dataset in ("all", "chexpert_core"):
        requested.append(("chexpert_core", load_chexpert_core_tasks()))

    results = []
    for name, tasks in requested:
        run_context = resolved_config(
            {
                "dataset": name,
                "batch_size": args.batch_size,
                "num_workers": args.num_workers,
                "chunk_size": args.chunk_size,
                "checkpoint": checkpoint_info,
                "timestamp_utc": utc_now(),
            }
        )
        entry = extract_dataset(name, tasks, args, device, model, run_context)
        if entry is not None:
            results.append(entry)
            all_meta["datasets"][name] = entry
            write_json(FEATURE_METADATA, all_meta)
        if entry is None or not entry.get("complete", False):
            print(f"[{name}] extraction incomplete. Stopping before verdict.", flush=True)
            break

    if any(not r.get("complete", False) for r in results):
        return 1
    print("Image feature extraction passed for requested datasets.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
