"""Generate random, system-holdout, or component-holdout cross-validation splits."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import pandas as pd

from Data.dataset import component_graph_specs


def _component_entities(components_payload: str) -> set[str]:
    """Identify canonical molecular entities present in a mixture."""
    entities: set[str] = set()
    for component in json.loads(components_payload):
        ctype = str(component.get("component_type") or "neutral").strip() or "neutral"
        specs = component_graph_specs(component)
        if not specs:
            continue
        by_role: dict[str, list[str]] = {}
        for spec in specs:
            by_role.setdefault(spec["role"], []).append(spec["smiles"])
        if ctype == "ionic_liquid":
            cat = ".".join(sorted(by_role.get("cation", [])))
            ani = ".".join(sorted(by_role.get("anion", [])))
            entities.add(f"ionic_liquid:{cat}|{ani}")
        elif ctype == "deep_eutectic_solvent":
            hba = ".".join(sorted(by_role.get("hba", [])))
            hbd = ".".join(sorted(by_role.get("hbd", [])))
            entities.add(f"des:{hba}|{hbd}")
        else:
            for smiles in by_role.get("neutral", []):
                entities.add(f"neutral:{smiles}")
    return entities


def _partition_list(items: list, n_folds: int, seed: int) -> list[list]:
    shuffled = list(items)
    random.Random(seed).shuffle(shuffled)
    return [shuffled[i::n_folds] for i in range(n_folds)]


def _assignment_frame(sample_ids: list[str], labels: list[str]) -> pd.DataFrame:
    positions = {}
    rows = []
    for sample_id, split in zip(sample_ids, labels):
        pos = positions.get(split, 0)
        positions[split] = pos + 1
        rows.append({"sample_id": sample_id, "split": split, "position": pos})
    return pd.DataFrame(rows)


def _split_random(tables: dict[str, pd.DataFrame], n_folds: int, val_fraction: float, test_fraction: float, seed: int):
    fold_outputs = [{} for _ in range(n_folds)]
    for offset, (task, frame) in enumerate(tables.items()):
        ids = frame["sample_id"].astype(str).tolist()
        if n_folds == 1:
            order = list(range(len(ids)))
            random.Random(seed + offset).shuffle(order)
            n_test = max(1, round(len(ids) * test_fraction)) if test_fraction > 0 else 0
            n_val = max(1, round(len(ids) * val_fraction))
            if n_test + n_val >= len(ids):
                raise ValueError(f"{task} has too few rows ({len(ids)}) for the requested split fractions")
            test_set = set(order[:n_test])
            val_set = set(order[n_test : n_test + n_val])
            labels = ["test" if i in test_set else ("val" if i in val_set else "train") for i in range(len(ids))]
            fold_outputs[0][task] = _assignment_frame(ids, labels)
            continue

        buckets = _partition_list(list(range(len(ids))), n_folds, seed + offset)
        for fold in range(n_folds):
            test_set = set(buckets[fold])
            remaining = [i for i in range(len(ids)) if i not in test_set]
            rng = random.Random(seed + 1009 * fold + offset)
            n_val = max(1, round(len(remaining) * val_fraction))
            if n_val >= len(remaining):
                raise ValueError(f"{task} has too few training rows in fold {fold} for val_fraction={val_fraction}")
            val_set = set(rng.sample(remaining, n_val))
            labels = ["test" if i in test_set else ("val" if i in val_set else "train") for i in range(len(ids))]
            fold_outputs[fold][task] = _assignment_frame(ids, labels)
    return fold_outputs


def _split_grouped(
    tables: dict[str, pd.DataFrame],
    group_sets: dict[str, list[set[str]]],
    n_folds: int,
    val_fraction: float,
    test_fraction: float,
    seed: int,
):
    task_groups = {task: {g for s in sets for g in s} for task, sets in group_sets.items()}
    all_groups = sorted({g for groups in task_groups.values() for g in groups})
    strata: dict[tuple[str, ...], list[str]] = {}
    for g in all_groups:
        sig = tuple(task for task in sorted(task_groups) if g in task_groups[task])
        strata.setdefault(sig, []).append(g)

    rng = random.Random(seed)
    ordered_strata = []
    for sig in sorted(strata):
        items = list(strata[sig])
        rng.shuffle(items)
        ordered_strata.append(items)

    if n_folds == 1:
        test_groups: set[str] = set()
        val_groups: set[str] = set()
        for items in ordered_strata:
            m = len(items)
            if m < 2:
                continue
            n_test = max(1, round(m * test_fraction)) if (test_fraction > 0 and m >= 3) else 0
            n_val = max(1, round(m * val_fraction)) if (val_fraction > 0 and m - n_test >= 2) else 0
            if n_test + n_val >= m:
                raise ValueError(f"Too few unique groups ({m}) for the requested split fractions")
            test_groups.update(items[:n_test])
            val_groups.update(items[n_test : n_test + n_val])
        if not val_groups:
            shuffled = list(all_groups)
            random.Random(seed).shuffle(shuffled)
            n_test = max(1, round(len(shuffled) * test_fraction)) if test_fraction > 0 else 0
            n_val = max(1, round(len(shuffled) * val_fraction))
            if n_test + n_val >= len(shuffled):
                raise ValueError(f"Too few unique groups ({len(shuffled)}) for the requested split fractions")
            test_groups = set(shuffled[:n_test])
            val_groups = set(shuffled[n_test : n_test + n_val])
        folds = [(test_groups, val_groups)]
    else:
        if len(all_groups) < max(3, n_folds):
            raise ValueError(f"Need at least {max(3, n_folds)} unique groups for {n_folds}-fold holdout, got {len(all_groups)}")
        ordered = [g for items in ordered_strata for g in items]
        buckets = [set(ordered[i::n_folds]) for i in range(n_folds)]
        folds = []
        for fold in range(n_folds):
            test_groups = buckets[fold]
            if n_folds >= 3:
                val_groups = buckets[(fold + 1) % n_folds]
            else:
                val_groups = set()
                fold_rng = random.Random(seed + 1009 * fold)
                for items in ordered_strata:
                    rem = [g for g in items if g not in test_groups]
                    if len(rem) >= 2:
                        n_val = min(len(rem) - 1, max(1, round(len(rem) * val_fraction)))
                        val_groups.update(fold_rng.sample(rem, n_val))
            folds.append((test_groups, val_groups))

    fold_outputs = [{} for _ in range(n_folds)]
    for fold, (test_groups, val_groups) in enumerate(folds):
        for task, frame in tables.items():
            ids = frame["sample_id"].astype(str).tolist()
            labels = []
            for row_groups in group_sets[task]:
                if row_groups & test_groups:
                    labels.append("test")
                elif row_groups & val_groups:
                    labels.append("val")
                else:
                    labels.append("train")
            counts = {k: labels.count(k) for k in ("train", "val", "test")}
            if counts["train"] == 0 or counts["val"] == 0:
                raise ValueError(
                    f"Fold {fold:02d} ({task}) produced an empty train or val partition ({counts}). "
                    "Try fewer folds or a larger dataset."
                )
            fold_outputs[fold][task] = _assignment_frame(ids, labels)
    return fold_outputs


def generate_splits(
    data_dir: Path,
    out_dir: Path,
    *,
    protocol: str = "system_cold",
    n_folds: int = 10,
    val_fraction: float = 0.1,
    test_fraction: float = 0.1,
    seed: int = 42,
) -> list[Path]:
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    tables = {task: pd.read_parquet(data_dir / f"{task}.parquet")
              for task in ("activity", "tieline") if (data_dir / f"{task}.parquet").is_file()}
    if not tables:
        raise FileNotFoundError(f"Expected activity.parquet or tieline.parquet in {data_dir}")
    if n_folds < 1:
        raise ValueError("n_folds must be at least 1")

    if protocol == "random":
        folds = _split_random(tables, n_folds, val_fraction, test_fraction, seed)
    elif protocol == "system_cold":
        groups = {task: [{str(k)} for k in frame["system_key"]] for task, frame in tables.items()}
        folds = _split_grouped(tables, groups, n_folds, val_fraction, test_fraction, seed)
    elif protocol == "component_cold":
        groups = {
            task: [_component_entities(p) for p in frame["components_json"]]
            for task, frame in tables.items()
        }
        folds = _split_grouped(tables, groups, n_folds, val_fraction, test_fraction, seed)
    else:
        raise ValueError(f"Unknown protocol: {protocol}")

    written = []
    for index, task_frames in enumerate(folds):
        fold_dir = out_dir / f"fold_{index:02d}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        for task, assignment in task_frames.items():
            assignment.to_parquet(fold_dir / f"{task}.parquet", index=False)
        written.append(fold_dir)
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Dataset directory containing Parquet tables")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for fold_XX split tables")
    parser.add_argument("--protocol", choices=["random", "system_cold", "component_cold"], default="system_cold")
    parser.add_argument("--n-folds", type=int, default=10, help="Number of folds (use 1 for a single train/val/test split)")
    parser.add_argument("--val-fraction", type=float, default=0.1, help="Validation fraction for random splits or n-folds=1")
    parser.add_argument("--test-fraction", type=float, default=0.1, help="Test fraction when n-folds=1")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    folds = generate_splits(
        args.data,
        args.out,
        protocol=args.protocol,
        n_folds=args.n_folds,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        seed=args.seed,
    )
    print(f"Wrote {len(folds)} {args.protocol} fold(s) to {args.out}")


if __name__ == "__main__":
    main()
