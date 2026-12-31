#!/usr/bin/env python3
"""Assign frozen IU train/val/test splits (1,919 / 480 / 800, seed 42).

Multi-label stratification uses an exact integer program over the 118 unique
5-finding label-state patterns (pos/neg/uncertain/blank), with hard constraints:
- exact split sizes,
- >=1 atelectasis-negative study per split,
- >=1 definite positive and >=1 definite negative per finding in test.

IU uid is a study identifier, not a patient identifier; these splits are NOT
claimed to be patient-disjoint.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from sharlockfed.config import (  # noqa: E402
    EXPECTED_IU_SPLITS,
    EXPECTED_IU_STUDIES,
    FINDING_LABEL_COLUMNS,
    FINDINGS,
    IU_POOL_MANIFEST,
    IU_SPLITS_META,
    IU_SPLITS_OUTPUT,
    LABEL_STATE_NAMES,
    SEED,
    iu_relative_path,
    md5_file,
    print_startup,
    resolved_config,
    seed_everything,
    utc_now,
    write_json,
)

SPLITS = ["train", "val", "test"]
SPLIT_SIZES = [EXPECTED_IU_SPLITS[s] for s in SPLITS]


def label_state(value) -> int:
    if pd.isna(value):
        return 3
    value = float(value)
    if value > 0:
        return 1
    if value == 0:
        return 0
    return 2


def build_assignment(states: np.ndarray) -> tuple[np.ndarray, dict]:
    keys = ["".join(str(int(x)) for x in row) for row in states]
    unique_patterns, inverse, pattern_counts = np.unique(keys, return_inverse=True, return_counts=True)
    n_patterns = len(unique_patterns)
    n_studies = len(states)
    n_classes = len(FINDINGS) * 4

    pattern_class = np.zeros((n_patterns, n_classes), dtype=np.int16)
    for p, key in enumerate(unique_patterns):
        for f in range(len(FINDINGS)):
            pattern_class[p, f * 4 + int(key[f])] = 1
    global_counts = pattern_class.T @ pattern_counts
    fractions = np.array(SPLIT_SIZES, dtype=float) / n_studies

    targets = {s: np.zeros(n_classes, dtype=int) for s in SPLITS}
    for c in range(n_classes):
        raw = global_counts[c] * fractions
        base = np.floor(raw).astype(int)
        remainder = raw - base
        need = int(global_counts[c] - base.sum())
        order = np.argsort(-remainder, kind="stable")
        base[order[:need]] += 1
        for si, split in enumerate(SPLITS):
            targets[split][c] = base[si]

    n_dev = 2 * len(SPLITS) * n_classes
    n_vars = n_patterns * 3 + n_dev
    rows: list[tuple[int, int, float]] = []
    lower: list[float] = []
    upper: list[float] = []

    def add(row: int, col: int, value: float) -> None:
        rows.append((row, col, value))

    r = 0
    for p in range(n_patterns):
        for si in range(3):
            add(r, p * 3 + si, 1)
        lower.append(float(pattern_counts[p]))
        upper.append(float(pattern_counts[p]))
        r += 1

    for si, split in enumerate(SPLITS):
        for p in range(n_patterns):
            add(r, p * 3 + si, 1)
        lower.append(float(SPLIT_SIZES[si]))
        upper.append(float(SPLIT_SIZES[si]))
        r += 1

    dev_row = 0
    for si, split in enumerate(SPLITS):
        for c in range(n_classes):
            for p in range(n_patterns):
                if pattern_class[p, c]:
                    add(r, p * 3 + si, float(pattern_class[p, c]))
            add(r, n_patterns * 3 + dev_row, -1)
            add(r, n_patterns * 3 + dev_row + 1, 1)
            lower.append(float(targets[split][c]))
            upper.append(float(targets[split][c]))
            r += 1
            dev_row += 2

    # Hard: at least one atelectasis-negative study in every split.
    for si in range(3):
        for p in range(n_patterns):
            if pattern_class[p, 0 * 4 + 0]:
                add(r, p * 3 + si, 1)
        lower.append(1.0)
        upper.append(np.inf)
        r += 1

    # Hard: test has >=1 definite positive and >=1 definite negative per finding.
    for state_code in (0, 1):
        for f in range(len(FINDINGS)):
            for p in range(n_patterns):
                if pattern_class[p, f * 4 + state_code]:
                    add(r, p * 3 + 2, 1)
            lower.append(1.0)
            upper.append(np.inf)
            r += 1

    matrix = lil_matrix((r, n_vars), dtype=float)
    for i, j, value in rows:
        matrix[i, j] = value

    objective = np.zeros(n_vars)
    objective[n_patterns * 3:] = 1.0
    rng_objective = np.random.default_rng(SEED)
    objective[:n_patterns * 3] = rng_objective.random(n_patterns * 3) * 1e-2
    integrality = np.zeros(n_vars)
    integrality[:n_patterns * 3] = 1
    bounds = Bounds(
        np.zeros(n_vars),
        np.r_[np.repeat(pattern_counts, 3), np.full(n_dev, np.inf)],
    )

    result = milp(
        objective,
        integrality=integrality,
        bounds=bounds,
        constraints=LinearConstraint(matrix.tocsr(), lower, upper),
        options={"time_limit": 120},
    )
    if result.status != 0 or result.x is None:
        raise RuntimeError(f"IU split MILP failed: status={result.status} message={result.message}. STOP.")

    pattern_split = np.rint(result.x[: n_patterns * 3]).astype(int).reshape(n_patterns, 3)
    if not (pattern_split.sum(axis=1) == pattern_counts).all():
        raise RuntimeError("IU split MILP pattern totals do not match pattern counts. STOP.")
    if not (pattern_split.sum(axis=0) == np.array(SPLIT_SIZES)).all():
        raise RuntimeError("IU split MILP split sizes do not match required sizes. STOP.")

    # Deterministically choose individual studies inside each identical-pattern group.
    assignment = np.empty(n_studies, dtype=object)
    rng_assign = np.random.default_rng(SEED + 1)
    for p, key in enumerate(unique_patterns):
        members = np.flatnonzero(inverse == p)
        shuffled = members[rng_assign.permutation(len(members))]
        cursor = 0
        for si, split in enumerate(SPLITS):
            count = int(pattern_split[p, si])
            assignment[shuffled[cursor:cursor + count]] = split
            cursor += count

    got_classes = pattern_class.T @ pattern_split
    deviations = {
        split: int(np.abs(got_classes[:, si] - targets[split]).sum())
        for si, split in enumerate(SPLITS)
    }
    info = {
        "solver_status": int(result.status),
        "solver_message": str(result.message),
        "n_unique_patterns": int(n_patterns),
        "objective": float(result.fun),
        "class_deviation_l1": deviations,
    }
    return assignment.astype(str), info


def counts_table(frame: pd.DataFrame) -> dict:
    table: dict[str, dict[str, dict[str, int]]] = {}
    for finding, column in zip(FINDINGS, FINDING_LABEL_COLUMNS):
        table[finding] = {}
        for split in SPLITS:
            values = frame.loc[frame["split"] == split, column]
            table[finding][split] = {
                "pos": int((values == 1).sum()),
                "neg": int((values == 0).sum()),
                "uncertain": int((values == -1).sum()),
                "blank": int(values.isna().sum()),
            }
    return table


def print_table(table: dict) -> None:
    print("\nStep 1 — IU finding x split (label values unchanged):", flush=True)
    header = f"{'finding':<20}" + "".join(
        f" | {split + ' pos/neg/unc/blk':>26}" for split in SPLITS
    )
    print(header)
    print("-" * len(header))
    for finding in FINDINGS:
        cells = []
        for split in SPLITS:
            c = table[finding][split]
            cells.append(f"{c['pos']}/{c['neg']}/{c['uncertain']}/{c['blank']}")
        print(f"{finding:<20}" + "".join(f" | {cell:>26}" for cell in cells))

    print("\nScarce-label allocations:", flush=True)
    for finding in FINDINGS:
        total_pos = sum(table[finding][s]["pos"] for s in SPLITS)
        total_neg = sum(table[finding][s]["neg"] for s in SPLITS)
        if total_pos <= 100 or total_neg <= 100:
            pos_parts = {s: table[finding][s]["pos"] for s in SPLITS}
            neg_parts = {s: table[finding][s]["neg"] for s in SPLITS}
            print(f"  {finding}: total pos={total_pos} {pos_parts}; total neg={total_neg} {neg_parts}")
    atelectasis_neg = {s: table["atelectasis"][s]["neg"] for s in SPLITS}
    if all(atelectasis_neg[s] >= 1 for s in SPLITS):
        print(f"  atelectasis-negative check: PASS {atelectasis_neg} (>=1 per split)")
    else:
        print(f"  atelectasis-negative check: FAIL {atelectasis_neg}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=IU_SPLITS_OUTPUT)
    args = parser.parse_args()

    print_startup("assign_iu_splits")
    seed_everything(SEED)

    if not IU_POOL_MANIFEST.is_file():
        raise FileNotFoundError(f"Missing IU pool manifest: {IU_POOL_MANIFEST}. STOP.")
    pool = pd.read_csv(IU_POOL_MANIFEST)
    if len(pool) != EXPECTED_IU_STUDIES:
        raise RuntimeError(f"IU pool rows={len(pool)}, expected {EXPECTED_IU_STUDIES}. STOP.")
    if pool["uid"].nunique() != EXPECTED_IU_STUDIES:
        raise RuntimeError("IU pool uid values are not unique. STOP.")
    if pool["image_filename"].nunique() != EXPECTED_IU_STUDIES:
        raise RuntimeError("IU pool image_filename values are not unique. STOP.")
    missing_columns = [c for c in FINDING_LABEL_COLUMNS if c not in pool.columns]
    if missing_columns:
        raise RuntimeError(f"IU pool missing label columns: {missing_columns}. STOP.")

    states = np.array(
        [[label_state(v) for v in row] for row in pool[FINDING_LABEL_COLUMNS].itertuples(index=False, name=None)],
        dtype=np.int8,
    )
    assignment, solver_info = build_assignment(states)

    out = pd.DataFrame(
        {
            "study_key": pool["uid"].astype(str),
            "relative_image_path": pool["image_filename"].map(iu_relative_path),
            "split": assignment,
        }
    )
    for column in FINDING_LABEL_COLUMNS:
        out[column] = pool[column]
    out = out[["study_key", "relative_image_path", "split", *FINDING_LABEL_COLUMNS]]

    # Validate before writing.
    split_counts = out["split"].value_counts().to_dict()
    if split_counts != EXPECTED_IU_SPLITS:
        raise RuntimeError(f"Split sizes mismatch: {split_counts} != {EXPECTED_IU_SPLITS}. STOP.")
    if len(out) != EXPECTED_IU_STUDIES or out["study_key"].nunique() != EXPECTED_IU_STUDIES:
        raise RuntimeError("IU split output row/key count mismatch. STOP.")
    if not (out[FINDING_LABEL_COLUMNS].fillna(999) == pool[FINDING_LABEL_COLUMNS].fillna(999)).all().all():
        raise RuntimeError("IU labels changed during split assignment. STOP.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_name(args.output.name + ".tmp")
    out.to_csv(tmp, index=False, na_rep="")
    tmp.replace(args.output)

    digest = md5_file(args.output)
    table = counts_table(out)

    # Gate: report loudly if test has 0 definite positive or 0 definite negative.
    gate_failures = []
    for finding in FINDINGS:
        test = table[finding]["test"]
        if test["pos"] == 0:
            gate_failures.append(f"{finding}: 0 definite positives in test")
        if test["neg"] == 0:
            gate_failures.append(f"{finding}: 0 definite negatives in test")

    print_table(table)
    print("\nLimitation: IU uid is the study ID, not a patient ID. "
          "These splits are NOT claimed to be patient-disjoint.", flush=True)
    print(f"\nWrote {args.output} rows={len(out)} md5={digest}", flush=True)
    print(f"Solver: {json.dumps(solver_info)}", flush=True)
    if gate_failures:
        print("GATE FAILURE — 0 definite pos/neg in test: " + "; ".join(gate_failures), flush=True)
    else:
        print("Gate: PASS — every finding has >=1 definite positive and >=1 definite negative in test.", flush=True)

    meta = resolved_config(
        {
            "output": str(args.output),
            "md5": digest,
            "rows": int(len(out)),
            "split_counts": dict(split_counts),
            "solver": solver_info,
            "table": table,
            "limitation": "IU uid is study ID, not patient ID; splits are not patient-disjoint.",
            "gate_failures": gate_failures,
            "timestamp_utc": utc_now(),
        }
    )
    write_json(IU_SPLITS_META, meta)
    print(f"Metadata: {IU_SPLITS_META}", flush=True)
    return 1 if gate_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
