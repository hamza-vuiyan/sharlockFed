"""Shared Stage 02/03 helpers: stage-01 data loading, pair building, model, loss and metrics.

Extracted from notebooks/02_federated_training_first_run.ipynb so later baselines
reuse the exact same validated pairs, model, loss and evaluation code.
All functions return aggregate values only and fail loudly on mismatch.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn

from . import config
from .stage01 import FINDING_DISPLAY, FINDINGS, SPLITS

INSTITUTIONS = ["IU", "CheXpert Plus core"]
DISPLAY_TO_KEY = {display: key for key, display in FINDING_DISPLAY.items()}
EXPECTED_SPLIT_PAIRS = {"train": 10111, "val": 2550, "test": 4245}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(f"Stage 02/03 check failed: {message}. STOP.")


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        numeric = float(value)
        return numeric if np.isfinite(numeric) else None
    if value is None or isinstance(value, str):
        return value
    return str(value)


def _load_image_cache(path: Path, expected_rows: int) -> dict[str, np.ndarray]:
    require(path.is_file(), f"missing feature cache {path.name}")
    with np.load(path, allow_pickle=False) as data:
        require({"features", "study_keys", "splits"} <= set(data.files), f"{path.name} is missing arrays")
        features = np.array(data["features"], copy=True)
        keys = np.array(data["study_keys"], copy=True).astype(str)
        splits = np.array(data["splits"], copy=True).astype(str)
    require(tuple(features.shape) == (expected_rows, config.MEDCLIP_IMAGE_DIM), f"{path.name} shape={features.shape}")
    require(features.dtype == np.float32, f"{path.name} dtype={features.dtype}")
    require(len(keys) == expected_rows and len(splits) == expected_rows, f"{path.name} key/split length mismatch")
    require(len(set(keys)) == expected_rows, f"{path.name} duplicate study keys")
    require(bool(np.isfinite(features).all()), f"{path.name} contains NaN/Inf")
    return {"features": features, "study_keys": keys, "splits": splits}


def _validate_claim_join(
    dataset_name: str,
    frame: pd.DataFrame,
    claims: pd.DataFrame,
    feature_keys: np.ndarray,
) -> dict[str, int]:
    keys = frame["study_key"].astype(str)
    require(bool(keys.is_unique), f"{dataset_name} manifest keys are not unique")
    indexed = frame.assign(_check_key=keys).set_index("_check_key")
    claim_keys = claims["study_id"].astype(str)
    orphan_split = int((~claim_keys.isin(set(keys))).sum())
    orphan_feature = int((~claim_keys.isin(set(feature_keys))).sum())
    require(orphan_split == 0 and orphan_feature == 0, f"{dataset_name} claim orphans split={orphan_split} feature={orphan_feature}")
    duplicate_rows = int(claims.duplicated(subset=["study_id", "finding"]).sum())
    require(duplicate_rows == 0, f"{dataset_name} duplicate claim (study_id, finding) rows={duplicate_rows}")
    finding_keys = claims["finding"].astype(str).map(DISPLAY_TO_KEY)
    require(bool(finding_keys.notna().all()), f"{dataset_name} has an unknown claim finding")
    truth = np.full(len(claims), np.nan, dtype=float)
    for finding in FINDINGS:
        mask = (finding_keys == finding).to_numpy()
        if mask.any():
            truth[mask] = indexed.loc[claim_keys[mask].to_numpy(), f"label_{finding}"].to_numpy(dtype=float)
    require(bool(np.isin(truth, [0.0, 1.0]).all()), f"{dataset_name} claims outside definite labels")
    polarity = claims["polarity"].astype(str).to_numpy()
    mismatch = int((((polarity == "present") & (truth != 1.0)) | ((polarity == "absent") & (truth != 0.0))).sum())
    require(mismatch == 0, f"{dataset_name} claim/label mismatches={mismatch}")
    definite_cells = sum(int(indexed[f"label_{finding}"].isin([0, 1]).sum()) for finding in FINDINGS)
    require(len(claims) == definite_cells, f"{dataset_name} claims={len(claims)} definite_cells={definite_cells}")
    if dataset_name.startswith("CheXpert"):
        expected_splits = indexed.loc[claim_keys.to_numpy(), "split"].astype(str).to_numpy()
        require(bool((claims["split"].astype(str).to_numpy() == expected_splits).all()), f"{dataset_name} claim split mismatch")
    return {"rows": int(len(claims)), "orphans": orphan_split + orphan_feature, "duplicates": duplicate_rows, "mismatches": mismatch}


def _make_dataset(name: str, frame: pd.DataFrame, cache: dict[str, np.ndarray]) -> dict[str, Any]:
    labels = frame[config.FINDING_LABEL_COLUMNS].to_numpy(dtype=np.float32)
    return {
        "name": name,
        "features": np.array(cache["features"], dtype=np.float32, copy=True),
        "keys": np.array(frame["study_key"].astype(str), dtype=str),
        "splits": np.array(frame["split"].astype(str), dtype=str),
        "labels": labels,
    }


def load_pairs_and_features() -> dict[str, Any]:
    """Load stage-01 artifacts, validate schemas/joins, and build one pair per definite cell."""
    for path in (
        config.IU_SPLITS_OUTPUT,
        config.CHEX_COHORT_MANIFEST,
        config.IU_CLAIMS,
        config.CHEX_CLAIMS,
        config.FEATURES_DIR / "iu_image_features.npz",
        config.FEATURES_DIR / "chexpert_core_image_features.npz",
        config.FEATURES_DIR / "claim_template_features.npz",
    ):
        require(path.is_file(), f"missing input {path.name}")

    iu_splits = pd.read_csv(config.IU_SPLITS_OUTPUT)
    chex_cohort = pd.read_csv(config.CHEX_COHORT_MANIFEST)
    chex_core = chex_cohort[chex_cohort["cohort"].astype(str) == "core"].copy()
    iu_claims = pd.read_csv(config.IU_CLAIMS)
    chex_claims = pd.read_csv(config.CHEX_CLAIMS)

    require(len(iu_splits) == config.EXPECTED_IU_STUDIES, f"IU splits rows={len(iu_splits)}")
    require(len(chex_core) == config.EXPECTED_CHEX_CORE_STUDIES, f"CheXpert core rows={len(chex_core)}")
    iu_split_counts = {s: int((iu_splits["split"].astype(str) == s).sum()) for s in SPLITS}
    chex_split_counts = {s: int((chex_core["split"].astype(str) == s).sum()) for s in SPLITS}
    require(iu_split_counts == config.EXPECTED_IU_SPLITS, f"IU split counts={iu_split_counts}")
    require(chex_split_counts == config.EXPECTED_IU_SPLITS, f"CheXpert core split counts={chex_split_counts}")
    require(list(iu_splits.columns) == ["study_key", "relative_image_path", "split", *config.FINDING_LABEL_COLUMNS], "IU split schema mismatch")
    require({"study_key", "split", *config.FINDING_LABEL_COLUMNS} <= set(chex_core.columns), "CheXpert core schema missing required columns")
    require({"study_id", "finding", "polarity", "split"} <= set(iu_claims.columns), "IU claim schema missing required columns")
    require({"study_id", "finding", "polarity", "split"} <= set(chex_claims.columns), "CheXpert claim schema missing required columns")
    require(len(iu_claims) == config.EXPECTED_IU_CLAIMS, f"IU claim rows={len(iu_claims)}")
    require(len(chex_claims) == config.EXPECTED_CHEX_CLAIMS, f"CheXpert claim rows={len(chex_claims)}")

    iu_cache = _load_image_cache(config.FEATURES_DIR / "iu_image_features.npz", config.EXPECTED_IU_STUDIES)
    chex_cache = _load_image_cache(config.FEATURES_DIR / "chexpert_core_image_features.npz", config.EXPECTED_CHEX_CORE_STUDIES)
    template_path = config.FEATURES_DIR / "claim_template_features.npz"
    with np.load(template_path, allow_pickle=False) as data:
        require({"features", "findings", "polarity", "strings"} <= set(data.files), "template cache missing arrays")
        template_features = np.array(data["features"], copy=True)
        template_findings = np.array(data["findings"], copy=True).astype(str)
        template_polarity = np.array(data["polarity"], copy=True).astype(str)
        template_strings = np.array(data["strings"], copy=True).astype(str)
    require(tuple(template_features.shape) == (config.EXPECTED_CLAIM_TEMPLATES, config.MEDCLIP_TEXT_DIM), f"template shape={template_features.shape}")
    require(template_features.dtype == np.float32, f"template dtype={template_features.dtype}")
    require(bool(np.isfinite(template_features).all()), "template cache contains NaN/Inf")
    require(len(set(template_strings.tolist())) == config.EXPECTED_CLAIM_TEMPLATES, "duplicate template strings")
    require(set(template_findings.tolist()) == set(FINDING_DISPLAY.values()), "template findings mismatch")
    for finding in FINDINGS:
        display = FINDING_DISPLAY[finding]
        require(
            {(display, "present"), (display, "absent")} <= set(zip(template_findings.tolist(), template_polarity.tolist())),
            f"template polarity missing for {finding}",
        )

    require(np.array_equal(iu_cache["study_keys"], iu_splits["study_key"].astype(str).to_numpy()), "IU cache/split key order mismatch")
    require(np.array_equal(iu_cache["splits"], iu_splits["split"].astype(str).to_numpy()), "IU cache/split split mismatch")
    require(np.array_equal(chex_cache["study_keys"], chex_core["study_key"].astype(str).to_numpy()), "CheXpert cache/core key order mismatch")
    require(np.array_equal(chex_cache["splits"], chex_core["split"].astype(str).to_numpy()), "CheXpert cache/core split mismatch")

    iu_join = _validate_claim_join("IU", iu_splits, iu_claims, iu_cache["study_keys"])
    chex_join = _validate_claim_join("CheXpert Plus core", chex_core, chex_claims, chex_cache["study_keys"])

    datasets = {
        "IU": _make_dataset("IU", iu_splits, iu_cache),
        "CheXpert Plus core": _make_dataset("CheXpert Plus core", chex_core, chex_cache),
    }
    templates = np.array(template_features, dtype=np.float32, copy=True)
    template_index = {
        (str(finding), str(polarity)): idx
        for idx, (finding, polarity) in enumerate(zip(template_findings.tolist(), template_polarity.tolist()))
    }
    require(len(template_index) == config.EXPECTED_CLAIM_TEMPLATES, "template index size mismatch")
    for name, ds in datasets.items():
        require(tuple(ds["features"].shape) == (config.EXPECTED_IU_STUDIES, config.MEDCLIP_IMAGE_DIM), f"{name} feature shape mismatch")
        require(tuple(ds["labels"].shape) == (config.EXPECTED_IU_STUDIES, len(FINDINGS)), f"{name} label shape mismatch")

    claim_counts: dict[tuple[str, str, str], int] = {}
    for inst, claims in (("IU", iu_claims), ("CheXpert Plus core", chex_claims)):
        ds = datasets[inst]
        split_map = dict(zip(ds["keys"].tolist(), ds["splits"].tolist()))
        claim_split = claims["study_id"].astype(str).map(split_map)
        require(bool(claim_split.notna().all()), f"{inst} claim split join failed")
        grouped = claims.assign(
            finding_key=claims["finding"].astype(str).map(DISPLAY_TO_KEY),
            split_key=claim_split,
        ).groupby(["finding_key", "split_key"]).size()
        for (finding, split), count in grouped.items():
            claim_counts[(inst, finding, split)] = int(count)

    pairs: dict[tuple[str, str, str], dict[str, np.ndarray]] = {}
    pair_count_rows = []
    for inst in INSTITUTIONS:
        ds = datasets[inst]
        for fid, finding in enumerate(FINDINGS):
            labels = ds["labels"][:, fid]
            definite_idx = np.flatnonzero(np.isin(labels, [0.0, 1.0]))
            definite_labels = labels[definite_idx]
            present_idx = template_index[(FINDING_DISPLAY[finding], "present")]
            absent_idx = template_index[(FINDING_DISPLAY[finding], "absent")]
            sup_idx = np.where(definite_labels == 1.0, present_idx, absent_idx).astype(np.int64)
            unsup_idx = np.where(definite_labels == 1.0, absent_idx, present_idx).astype(np.int64)
            row = {"institution": inst, "finding": finding}
            for split in SPLITS:
                mask = ds["splits"][definite_idx] == split
                img_idx = definite_idx[mask].astype(np.int64)
                split_sup = sup_idx[mask]
                split_unsup = unsup_idx[mask]
                pairs[(inst, finding, split)] = {"img": img_idx, "sup": split_sup, "unsup": split_unsup}
                n_pairs = int(len(img_idx))
                require(n_pairs == claim_counts.get((inst, finding, split), 0), f"{inst} {finding} {split} pair/claim count mismatch")
                require(bool((split_sup != split_unsup).all()), f"{inst} {finding} {split} pair must contain two different templates")
                require(
                    {present_idx, absent_idx} == set(split_sup.tolist()) | set(split_unsup.tolist()),
                    f"{inst} {finding} {split} templates must be present+absent for the finding",
                )
                row[split] = n_pairs
            row["total"] = int(sum(row[s] for s in SPLITS))
            row["claim_rows"] = row["total"]
            pair_count_rows.append(row)

    pair_counts_df = pd.DataFrame(pair_count_rows)
    total_pairs = int(pair_counts_df["total"].sum())
    total_rows = 2 * total_pairs
    supported_rows = int(sum(len(pairs[key]["sup"]) for key in pairs))
    unsupported_rows = int(sum(len(pairs[key]["unsup"]) for key in pairs))
    total_claim_rows = int(len(iu_claims) + len(chex_claims))
    require(total_rows == supported_rows + unsupported_rows, f"pair row total mismatch rows={total_rows}")
    require(supported_rows == total_pairs and unsupported_rows == total_pairs, "supported/unsupported rows must each equal pairs")
    require(total_pairs == total_claim_rows, f"total pairs={total_pairs} claims={total_claim_rows}")
    expected_definite = int(
        sum(int((ds["labels"][:, fid].astype(np.float32) == v).sum())
            for ds in datasets.values()
            for fid in range(len(FINDINGS))
            for v in (0, 1))
    )
    require(total_pairs == expected_definite, f"pair total differs from definite cells: {total_pairs} vs {expected_definite}")
    split_totals = {split: int(pair_counts_df[split].sum()) for split in SPLITS}

    return {
        "datasets": datasets,
        "templates": templates,
        "template_findings": template_findings,
        "template_polarity": template_polarity,
        "template_index": template_index,
        "pairs": pairs,
        "pair_counts_df": pair_counts_df,
        "split_totals": split_totals,
        "total_pairs": total_pairs,
        "total_rows": total_rows,
        "claim_counts": {"IU": int(len(iu_claims)), "CheXpert Plus core": int(len(chex_claims))},
        "joins": {"IU": iu_join, "CheXpert Plus core": chex_join},
    }


def build_pooled_arrays(datasets: dict[str, Any], pairs: dict[tuple[str, str, str], dict[str, np.ndarray]], split: str) -> dict[str, Any]:
    """Pool all institution x finding pairs of one split into contiguous arrays."""
    require(split in SPLITS, f"unknown split={split}")
    total = int(sum(len(pairs[(inst, finding, split)]["img"]) for inst in INSTITUTIONS for finding in FINDINGS))
    image_features = np.empty((total, config.MEDCLIP_IMAGE_DIM), dtype=np.float32)
    finding_ids = np.empty(total, dtype=np.int64)
    sup_idx = np.empty(total, dtype=np.int64)
    unsup_idx = np.empty(total, dtype=np.int64)
    institution_ids = np.empty(total, dtype=np.int64)
    slice_ids = np.empty(total, dtype=np.int64)
    offset = 0
    for inst_idx, inst in enumerate(INSTITUTIONS):
        ds = datasets[inst]
        for fid, finding in enumerate(FINDINGS):
            p = pairs[(inst, finding, split)]
            n = int(len(p["img"]))
            end = offset + n
            image_features[offset:end] = ds["features"][p["img"]]
            finding_ids[offset:end] = fid
            sup_idx[offset:end] = p["sup"]
            unsup_idx[offset:end] = p["unsup"]
            institution_ids[offset:end] = inst_idx
            slice_ids[offset:end] = inst_idx * len(FINDINGS) + fid
            offset = end
    require(offset == total, f"pooled build offset={offset} total={total}")
    require(bool(np.isfinite(image_features).all()), f"pooled {split} features contain NaN/Inf")
    return {
        "split": split,
        "n_pairs": total,
        "image_features": image_features,
        "finding_ids": finding_ids,
        "sup_idx": sup_idx,
        "unsup_idx": unsup_idx,
        "institution_ids": institution_ids,
        "slice_ids": slice_ids,
    }


class FederatedClaimModel(nn.Module):
    def __init__(self, input_dim: int = 2048, hidden_dim: int = 128, n_findings: int = 5, dropout: float = 0.1):
        super().__init__()
        self.input_dim = input_dim
        self.trunk = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.heads = nn.ModuleList([nn.Linear(hidden_dim, 2) for _ in range(n_findings)])

    def forward(self, image_features: torch.Tensor, text_features: torch.Tensor, finding_idx: torch.Tensor) -> torch.Tensor:
        fused = torch.cat(
            [
                image_features,
                text_features,
                image_features * text_features,
                torch.abs(image_features - text_features),
            ],
            dim=1,
        )
        hidden = self.trunk(fused)
        all_logits = torch.stack([head(hidden) for head in self.heads], dim=1)
        gather_idx = finding_idx.view(-1, 1, 1).expand(-1, 1, 2)
        return torch.gather(all_logits, 1, gather_idx).squeeze(1)


def model_parameter_counts(model: nn.Module) -> tuple[int, list[int], int]:
    trunk_params = sum(p.numel() for p in model.trunk.parameters())
    expert_params = [sum(p.numel() for p in head.parameters()) for head in model.heads]
    total_params = sum(p.numel() for p in model.parameters())
    return int(trunk_params), [int(x) for x in expert_params], int(total_params)


def pair_loss(logits: torch.Tensor, labels: torch.Tensor, rank_weight: float = 0.5) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    require(logits.ndim == 2 and logits.shape[1] == 2, f"logits shape={tuple(logits.shape)}")
    require(logits.shape[0] % 2 == 0, "pair batch must contain whole pairs")
    labels = labels.long()
    require(bool(torch.equal(labels[0::2], torch.ones_like(labels[0::2]))), "supported row missing in pair batch")
    require(bool(torch.equal(labels[1::2], torch.zeros_like(labels[1::2]))), "unsupported row missing in pair batch")
    ce = F.cross_entropy(logits, labels)
    s = logits[:, 1] - logits[:, 0]
    margin = F.softplus(s[1::2] - s[0::2]).mean()
    loss = ce + float(rank_weight) * margin
    return loss, ce.detach(), margin.detach()


def make_claim_batch(
    v_np: np.ndarray,
    templates: np.ndarray,
    sup_idx: np.ndarray,
    unsup_idx: np.ndarray,
    finding_ids: np.ndarray,
    device: torch.device,
    pin_memory: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    v_np = np.ascontiguousarray(v_np, dtype=np.float32)
    n_pairs = int(v_np.shape[0])
    require(n_pairs > 0, "empty pair batch")
    require(len(sup_idx) == n_pairs and len(unsup_idx) == n_pairs and len(finding_ids) == n_pairs, "pair batch length mismatch")
    v = torch.from_numpy(v_np).to(device, non_blocking=pin_memory)
    t_sup = torch.from_numpy(np.ascontiguousarray(templates[np.asarray(sup_idx, dtype=int)], dtype=np.float32)).to(device, non_blocking=pin_memory)
    t_unsup = torch.from_numpy(np.ascontiguousarray(templates[np.asarray(unsup_idx, dtype=int)], dtype=np.float32)).to(device, non_blocking=pin_memory)
    v_rows = torch.repeat_interleave(v, 2, dim=0)
    t_rows = torch.empty((2 * n_pairs, templates.shape[1]), dtype=torch.float32, device=device)
    t_rows[0::2] = t_sup
    t_rows[1::2] = t_unsup
    find_rows = torch.from_numpy(np.repeat(np.asarray(finding_ids, dtype=np.int64), 2)).to(device, non_blocking=pin_memory)
    labels = torch.zeros(2 * n_pairs, dtype=torch.long, device=device)
    labels[0::2] = 1
    return v_rows, t_rows, find_rows, labels


@torch.no_grad()
def predict_split(
    model: nn.Module,
    split: str,
    datasets: dict[str, Any],
    pairs: dict[tuple[str, str, str], dict[str, np.ndarray]],
    templates: np.ndarray,
    device: torch.device,
    pin_memory: bool = False,
    min_stable_pairs: int = 50,
    batch_pairs: int = 128,
) -> dict[tuple[str, str], dict[str, Any]]:
    require(split in ("val", "test"), f"unsupported evaluation split={split}")
    model.eval()
    predictions: dict[tuple[str, str], dict[str, Any]] = {}
    for inst in INSTITUTIONS:
        ds = datasets[inst]
        for fid, finding in enumerate(FINDINGS):
            p = pairs[(inst, finding, split)]
            n_pairs = int(len(p["img"]))
            probs_sup = np.empty(n_pairs, dtype=np.float64)
            probs_unsup = np.empty(n_pairs, dtype=np.float64)
            for start in range(0, n_pairs, batch_pairs):
                stop = min(start + batch_pairs, n_pairs)
                idx = np.arange(start, stop, dtype=np.int64)
                v_np = ds["features"][p["img"][idx]]
                finding_ids = np.full(len(idx), fid, dtype=np.int64)
                v_rows, t_rows, find_rows, _labels = make_claim_batch(
                    v_np, templates, p["sup"][idx], p["unsup"][idx], finding_ids, device, pin_memory
                )
                logits = model(v_rows, t_rows, find_rows)
                probs = torch.softmax(logits.float(), dim=1)[:, 1].detach().cpu().numpy().astype(np.float64)
                probs_sup[start:stop] = probs[0::2]
                probs_unsup[start:stop] = probs[1::2]
            labels = np.empty(2 * n_pairs, dtype=np.int64)
            labels[0::2] = 1
            labels[1::2] = 0
            probs = np.empty(2 * n_pairs, dtype=np.float64)
            probs[0::2] = probs_sup
            probs[1::2] = probs_unsup
            pair_correct = (probs_sup >= 0.5) & (probs_unsup < 0.5)
            predictions[(inst, finding)] = {
                "labels": labels,
                "probs": probs,
                "pair_correct": pair_correct.astype(np.float64),
                "n_pairs": n_pairs,
            }
    return predictions


def _metrics_block(labels: np.ndarray, probs: np.ndarray, pair_correct: np.ndarray, min_stable_pairs: int) -> dict[str, Any]:
    labels = np.asarray(labels, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    pair_correct = np.asarray(pair_correct, dtype=np.float64)
    n_rows = int(len(labels))
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    n_pairs = int(len(pair_correct))
    require(n_rows == 2 * n_pairs, "metrics rows must be 2 x pairs")
    if n_rows == 0 or n_pairs == 0:
        return {
            "n_pairs": 0, "n_rows": 0, "n_pos": 0, "n_neg": 0,
            "roc_auc": float("nan"), "auprc": float("nan"), "log_loss": float("nan"),
            "brier": float("nan"), "accuracy": float("nan"), "both_claims_correct_rate": float("nan"),
            "stable": False, "note": "empty slice",
        }
    both_classes = n_pos > 0 and n_neg > 0
    roc_auc = float(roc_auc_score(labels, probs)) if both_classes else float("nan")
    auprc = float(average_precision_score(labels, probs)) if both_classes else float("nan")
    p_clip = np.clip(probs, 1e-12, 1.0 - 1e-12)
    log_loss_value = float(-np.mean(labels * np.log(p_clip) + (1 - labels) * np.log(1 - p_clip)))
    brier = float(np.mean((probs - labels) ** 2))
    predicted = (probs >= 0.5).astype(np.int64)
    accuracy = float(np.mean(predicted == labels))
    both_correct = float(np.mean(pair_correct))
    stable = bool(n_pairs >= min_stable_pairs and both_classes)
    if not both_classes:
        note = "unstable: one class present"
    elif n_pairs < min_stable_pairs:
        note = f"unstable: small-n (n_pairs={n_pairs} < {min_stable_pairs})"
    else:
        note = "ok"
    return {
        "n_pairs": n_pairs, "n_rows": n_rows, "n_pos": n_pos, "n_neg": n_neg,
        "roc_auc": roc_auc, "auprc": auprc, "log_loss": log_loss_value,
        "brier": brier, "accuracy": accuracy, "both_claims_correct_rate": both_correct,
        "stable": stable, "note": note,
    }


def evaluate_split(
    model: nn.Module,
    split: str,
    datasets: dict[str, Any],
    pairs: dict[tuple[str, str, str], dict[str, np.ndarray]],
    templates: np.ndarray,
    device: torch.device,
    pin_memory: bool = False,
    min_stable_pairs: int = 50,
    batch_pairs: int = 128,
) -> tuple[dict[str, Any], pd.DataFrame]:
    predictions = predict_split(
        model, split, datasets, pairs, templates, device, pin_memory, min_stable_pairs, batch_pairs
    )
    all_labels = []
    all_probs = []
    all_pair_correct = []
    slice_rows = []
    for inst in INSTITUTIONS:
        for finding in FINDINGS:
            pred = predictions[(inst, finding)]
            block = _metrics_block(pred["labels"], pred["probs"], pred["pair_correct"], min_stable_pairs)
            slice_rows.append({"split": split, "institution": inst, "finding": finding, **block})
            all_labels.append(pred["labels"])
            all_probs.append(pred["probs"])
            all_pair_correct.append(pred["pair_correct"])
    overall = _metrics_block(
        np.concatenate(all_labels), np.concatenate(all_probs), np.concatenate(all_pair_correct), min_stable_pairs
    )
    overall["n_slices"] = len(slice_rows)
    overall["n_unstable_slices"] = int(sum(not row["stable"] for row in slice_rows))
    auc_values = [row["roc_auc"] for row in slice_rows if np.isfinite(row["roc_auc"])]
    overall["macro_roc_auc"] = float(np.mean(auc_values)) if auc_values else float("nan")
    overall["n_auc_slices"] = int(len(auc_values))
    slice_df = pd.DataFrame(slice_rows)
    cols = [
        "split", "institution", "finding", "n_pairs", "n_rows", "n_pos", "n_neg",
        "roc_auc", "auprc", "log_loss", "brier", "accuracy", "both_claims_correct_rate", "stable", "note",
    ]
    return overall, slice_df[cols]


def load_federated_reference(run_dir: Path) -> dict[str, Any]:
    """Load saved federated reference metrics without rerunning anything."""
    run_dir = Path(run_dir)
    require(run_dir.is_dir(), f"federated reference run missing: {run_dir.name}")
    summary = config.read_json(run_dir / "run_summary.json")
    val_overall = pd.read_csv(run_dir / "validation_overall_metrics.csv").iloc[0].to_dict()
    test_overall = pd.read_csv(run_dir / "test_overall_metrics.csv").iloc[0].to_dict()
    val_slices = pd.read_csv(run_dir / "validation_slice_metrics.csv")
    test_slices = pd.read_csv(run_dir / "test_slice_metrics.csv")
    require(int(summary["seed"]) == config.SEED, "federated reference seed mismatch")
    require(int(val_overall["n_pairs"]) == EXPECTED_SPLIT_PAIRS["val"], "federated reference validation pair count mismatch")
    require(int(test_overall["n_pairs"]) == EXPECTED_SPLIT_PAIRS["test"], "federated reference test pair count mismatch")
    require(len(val_slices) == 10 and len(test_slices) == 10, "federated reference slice table row count mismatch")
    require(int(val_overall["n_slices"]) == 10 and int(test_overall["n_slices"]) == 10, "federated reference slice count mismatch")
    return {
        "run_dir": run_dir,
        "summary": summary,
        "validation_overall": val_overall,
        "test_overall": test_overall,
        "validation_slices": val_slices,
        "test_slices": test_slices,
    }
