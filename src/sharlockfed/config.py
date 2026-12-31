"""Single source of truth for paths, device selection, seeding and metadata.

Portability contract:
- No absolute machine paths outside this module (Kaggle sentinels aside).
- Device auto-selected here; all other modules use get_device()/is_cuda().
- Roots come from SHARLOCK_DATA_ROOT / SHARLOCK_WORK_ROOT with local or
  Kaggle defaults.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

SEED = 42

REPO_ROOT = Path(__file__).resolve().parents[2]

# Kaggle platform sentinels (required by the portability contract).
_KAGGLE_INPUT = Path("/kaggle/input")
_KAGGLE_WORKING = Path("/kaggle/working")
IS_KAGGLE = _KAGGLE_INPUT.is_dir()


def _env_path(name: str) -> Path | None:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return None
    return Path(value).expanduser().resolve()


def _resolve_data_root() -> Path:
    env = _env_path("SHARLOCK_DATA_ROOT")
    if env is not None:
        return env
    if IS_KAGGLE:
        return _KAGGLE_INPUT.resolve()
    return (REPO_ROOT / "../../DataSets").resolve()


def _resolve_work_root() -> Path:
    env = _env_path("SHARLOCK_WORK_ROOT")
    if env is not None:
        return env
    if IS_KAGGLE:
        return _KAGGLE_WORKING.resolve()
    return REPO_ROOT


DATA_ROOT = _resolve_data_root()
WORK_ROOT = _resolve_work_root()

# Dataset (read-only except the new IU split manifest).
DATASETS_MANIFEST_DIR = DATA_ROOT / "data/manifests"
IU_POOL_MANIFEST = DATASETS_MANIFEST_DIR / "iu_master_pool.csv"
CHEX_COHORT_MANIFEST = DATASETS_MANIFEST_DIR / "chexpert_core_cohort.csv"
IU_SPLITS_OUTPUT = DATASETS_MANIFEST_DIR / "iu_splits.csv"
IU_IMAGES_ROOT = DATA_ROOT / "data/raw/iu/images/images_normalized"
CHEX_CORE_IMAGES_ROOT = DATA_ROOT / "data/raw/chexpert_core/images"

# Claim manifests live in the SharlockFed repository (read-only).
CLAIMS_DIR = REPO_ROOT / "data/manifests"
IU_CLAIMS = CLAIMS_DIR / "iu_claims.csv"
CHEX_CLAIMS = CLAIMS_DIR / "chexpert_core_claims.csv"

# Code/cache/log outputs (work root).
PRETRAINED_DIR = WORK_ROOT / "pretrained/medclip-resnet"
MEDCLIP_CHECKPOINT = PRETRAINED_DIR / "pytorch_model.bin"
FEATURES_DIR = WORK_ROOT / "data/features"
LOGS_DIR = WORK_ROOT / "logs"
FAILURES_LOG = LOGS_DIR / "feature_extraction_failures.csv"
EXTRACTION_MD = LOGS_DIR / "feature_extraction.md"
IU_SPLITS_META = LOGS_DIR / "iu_splits_metadata.json"
FEATURE_METADATA = FEATURES_DIR / "feature_extraction_metadata.json"

# Frozen encoder contract.
MEDCLIP_SHA256 = "57e0a26011e72954e803d0c4caef2697ff69710b0354969c55af7ba587dec9b0"
BIO_CLINICALBERT_NAME = "emilyalsentzer/Bio_ClinicalBERT"
MEDCLIP_IMAGE_DIM = 512
MEDCLIP_TEXT_DIM = 512
IMAGE_SIZE = 224
IMAGE_MEAN = 0.5862785803043838
IMAGE_STD = 0.27950088968644304

TEXT_MAX_LENGTH = 77

FINDINGS = [
    "atelectasis",
    "cardiomegaly",
    "consolidation",
    "edema",
    "pleural_effusion",
]
FINDING_LABEL_COLUMNS = [f"label_{f}" for f in FINDINGS]
LABEL_STATE_NAMES = ["neg", "pos", "uncertain", "blank"]

EXPECTED_IU_STUDIES = 3199
EXPECTED_CHEX_CORE_STUDIES = 3199
EXPECTED_CHEX_RESERVE_STUDIES = 4801
EXPECTED_IU_CLAIMS = 6454
EXPECTED_CHEX_CLAIMS = 10452
EXPECTED_IU_SPLITS = {"train": 1919, "val": 480, "test": 800}
EXPECTED_CLAIM_TEMPLATES = 10

DEFAULT_BATCH_SIZE = 16
CHUNK_SIZE = 256

_VERSION_PACKAGES = [
    "numpy",
    "pandas",
    "pillow",
    "scipy",
    "scikit-learn",
    "torch",
    "transformers",
    "tokenizers",
    "huggingface-hub",
    "safetensors",
    "tqdm",
]


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def get_device() -> torch.device:
    """The one and only device helper."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def is_cuda(device: torch.device | None = None) -> bool:
    if device is None:
        device = get_device()
    return device.type == "cuda"


def pin_memory_enabled(device: torch.device | None = None) -> bool:
    return is_cuda(device)


def tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().to(device="cpu", dtype=torch.float32).numpy()


def default_num_workers() -> int:
    if sys.platform.startswith("win") or IS_KAGGLE:
        return 0
    return 2


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if is_cuda():
        torch.cuda.manual_seed_all(seed)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def md5_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def versions() -> dict[str, Any]:
    return {
        "python": sys.version,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "packages": {p: _package_version(p) for p in _VERSION_PACKAGES},
    }


def resolved_config(extra: dict[str, Any] | None = None) -> dict[str, Any]:
    config: dict[str, Any] = {
        "seed": SEED,
        "device": str(get_device()),
        "is_kaggle": IS_KAGGLE,
        "python": sys.version,
        "executable": sys.executable,
        "versions": versions(),
        "roots": {
            "repo_root": str(REPO_ROOT),
            "data_root": str(DATA_ROOT),
            "work_root": str(WORK_ROOT),
            "datasets_manifest_dir": str(DATASETS_MANIFEST_DIR),
            "features_dir": str(FEATURES_DIR),
            "logs_dir": str(LOGS_DIR),
            "claims_dir": str(CLAIMS_DIR),
        },
        "env": {
            "SHARLOCK_DATA_ROOT": os.environ.get("SHARLOCK_DATA_ROOT"),
            "SHARLOCK_WORK_ROOT": os.environ.get("SHARLOCK_WORK_ROOT"),
        },
        "constants": {
            "seed": SEED,
            "finding_label_columns": FINDING_LABEL_COLUMNS,
            "expected_iu_splits": EXPECTED_IU_SPLITS,
            "expected_iu_studies": EXPECTED_IU_STUDIES,
            "expected_chex_core_studies": EXPECTED_CHEX_CORE_STUDIES,
            "expected_iu_claims": EXPECTED_IU_CLAIMS,
            "expected_chex_claims": EXPECTED_CHEX_CLAIMS,
            "medclip_sha256": MEDCLIP_SHA256,
            "image_size": IMAGE_SIZE,
            "image_mean": IMAGE_MEAN,
            "image_std": IMAGE_STD,
            "text_max_length": TEXT_MAX_LENGTH,
            "default_batch_size": DEFAULT_BATCH_SIZE,
            "chunk_size": CHUNK_SIZE,
        },
    }
    if extra:
        config["run_args"] = extra
    return config


def print_startup(context: str = "") -> None:
    device = get_device()
    print(f"[sharlockfed] context={context or 'run'}", flush=True)
    print(f"[sharlockfed] repo_root={REPO_ROOT}", flush=True)
    print(f"[sharlockfed] data_root={DATA_ROOT}", flush=True)
    print(f"[sharlockfed] work_root={WORK_ROOT}", flush=True)
    print(f"[sharlockfed] kaggle={IS_KAGGLE} device={device} "
          f"python={platform.python_version()} torch={torch.__version__}", flush=True)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    tmp.replace(path)


def read_json(path: Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def metadata_json(payload: dict[str, Any]) -> np.ndarray:
    """Encode metadata as a 0-d unicode array for plain npz storage."""
    return np.array(json.dumps(payload, sort_keys=True))


def iu_relative_path(image_filename: str) -> str:
    return f"data/raw/iu/images/images_normalized/{image_filename}"


def resolve_data_relative(relative_path: str) -> Path:
    path = DATA_ROOT / relative_path
    if not path.is_file():
        raise FileNotFoundError(f"Missing image for data-relative path: {relative_path}")
    return path


def resolve_chex_image_path(image_path: str) -> tuple[str, Path]:
    """CheXpert core on-disk files are PNG (see DataSets downloader line 174)."""
    relative = f"data/raw/chexpert_core/images/{Path(image_path).with_suffix('.png').as_posix()}"
    path = DATA_ROOT / relative
    if not path.is_file():
        raise FileNotFoundError(f"Missing CheXpert core image: {relative}")
    return relative, path


def source_medclip_candidate() -> Path | None:
    env = _env_path("SHARLOCK_MEDCLIP_SRC")
    if env is not None:
        return env
    candidates = [
        REPO_ROOT.parent / "SharlockV2/pretrained/medclip-resnet/pytorch_model.bin",
        DATA_ROOT / "pretrained/medclip-resnet/pytorch_model.bin",
        DATA_ROOT / "medclip-resnet/pytorch_model.bin",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None
