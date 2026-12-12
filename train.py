"""Train an AdaptGNN-NRTL model on one fixed fold."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from Data.dataset import ActivityCoefficientDataset, TielineDataset, component_graph_specs, nrtl_collate_fn
from Data.graphs import GraphReader
from Data.sampling import TemperedSystemBatchSampler, allocate_task_steps
from Data.scaling import RobustMaskedScaler
from Data.xtb import XTB_NODE_FEATURE_NAMES, XTB_EDGE_FEATURE_NAMES, XTB_GLOBAL_FEATURE_NAMES
from Model.nrtl import NRTLActivityModel, set_diagnostics_enabled
from Model.training import (
    EarlyStopping, apply_finetune_lr_warmup, build_lr_scheduler,
    evaluate, train_epoch,
)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def resolve_config_path(explicit, config_path, relative_name):
    if explicit is not None:
        return Path(explicit)
    local = Path(config_path).parent / relative_name
    if local.is_file():
        return local
    bundled = Path(__file__).resolve().parent / "configs" / relative_name
    if bundled.is_file():
        return bundled
    raise FileNotFoundError(f"Could not locate {relative_name} beside {config_path} or under configs/")


def load_fold_frames(dataset, split, task):
    table = pd.read_parquet(dataset / f"{task}.parquet")
    table["sample_id"] = table["sample_id"].astype(str)
    table = table.set_index("sample_id", drop=False)
    assignments = pd.read_parquet(split / f"{task}.parquet")
    frames = {}
    for name in ("train", "val"):
        subset = assignments.loc[assignments.split.eq(name)]
        if "position" in subset:
            subset = subset.sort_values("position")
        frame = table.loc[subset.sample_id.astype(str)].reset_index(drop=True)
        if task == "activity" and "observation_type" in frame:
            frame = frame.loc[frame.observation_type.eq("idac")].reset_index(drop=True)
        if frame.empty:
            raise ValueError(f"No {task} observations in the {name} split.")
        frames[name] = frame
    return frames


def fit_scalers(training_rows, graphs, architecture):
    keys = set()
    for payload in training_rows.components_json.unique():
        for component in json.loads(payload):
            keys.update(spec["graph_key"] for spec in component_graph_specs(component))
    groups = {}
    if architecture["use_xtb_features"]:
        groups.update(xtb_node=XTB_NODE_FEATURE_NAMES, xtb_edge=XTB_EDGE_FEATURE_NAMES,
                      xtb_global=XTB_GLOBAL_FEATURE_NAMES)
    if architecture.get("use_gasteiger_features"):
        groups["gasteiger"] = ("heavy_charge", "attached_h_charge")
    payload = {"feature_names": {name: list(names) for name, names in groups.items()}}
    for name, names in groups.items():
        scaler = RobustMaskedScaler.fit(
            ((getattr(graphs[key], name + "_attr"), getattr(graphs[key], name + "_mask"))
             for key in sorted(keys)), len(names))
        payload[name] = dict(center=scaler.center.tolist(), scale=scaler.scale.tolist(), clip=scaler.clip)
    return payload


def make_loaders(frames, reader, args):
    classes = {"activity_idac": ActivityCoefficientDataset, "tieline": TielineDataset}
    train_sets = {task: classes[task](parts["train"], reader) for task, parts in frames.items()}
    val = {
        task: DataLoader(classes[task](parts["val"], reader), batch_size=args.batch_size,
                         shuffle=False, collate_fn=nrtl_collate_fn)
        for task, parts in frames.items()
    }
    full_steps = {task: math.ceil(len(ds) / args.batch_size) for task, ds in train_sets.items()}
    fractions = {"activity_idac": args.activity_idac_batch_fraction}
    if "tieline" in frames:
        fractions["tieline"] = args.tieline_batch_fraction
    if args.steps_per_epoch:
        total = args.steps_per_epoch
    elif args.epoch_reference_task == "tieline":
        total = math.ceil(full_steps["tieline"] / fractions["tieline"])
    else:
        total = sum(full_steps.values())
    caps = None
    if args.max_task_oversample_factor:
        caps = {task: math.ceil(n * args.max_task_oversample_factor) for task, n in full_steps.items()}
    counts = allocate_task_steps(total, fractions, task_step_caps=caps)
    train = {}
    for offset, (task, steps) in enumerate(counts.items()):
        ds = train_sets[task]
        sampler = TemperedSystemBatchSampler(ds.df.system_key.tolist(), args.batch_size,
            args.points_per_system, args.system_weight_power, args.system_count_cap,
            steps, True, args.seed + 10007 * offset)
        train[task] = DataLoader(ds, batch_sampler=sampler, collate_fn=nrtl_collate_fn)
    return train, val


def run(options):
    cfg = read_json(options.config)
    for name in ("epochs", "steps_per_epoch", "lr", "weight_decay", "batch_size"):
        if getattr(options, name) is not None:
            cfg[name] = getattr(options, name)
    args = argparse.Namespace(**cfg)
    default_seed = cfg.get("seed_by_protocol", {}).get(options.protocol, cfg.get("seed", 0))
    args.seed = options.seed if options.seed is not None else default_seed + options.fold
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(options.threads)
    device = torch.device(options.device)
    set_diagnostics_enabled(False)
    arch = read_json(resolve_config_path(options.model_config, options.config, cfg["model_config"]))
    solver = read_json(resolve_config_path(options.solver_config, options.config, cfg["solver_config"]))
    root = options.output
    fold = Path(options.protocol) / f"fold_{options.fold:02d}"
    directory = root / cfg["stage"] / fold
    initial = options.init
    if cfg["stage"] == "joint" and initial is None:
        initial = root / "IDAC" / fold / "best_model.pt"
    for name, settings in (("model_config.json", arch), ("solver.json", solver)):
        if (root / name).exists() and read_json(root / name) != settings:
            raise ValueError(f"Use a separate output root for a different {name}.")
    frames = {"activity_idac": load_fold_frames(options.dataset, options.split, "activity")}
    if cfg["stage"] == "joint":
        frames["tieline"] = load_fold_frames(options.dataset, options.split, "tieline")
    payload = torch.load(options.dataset / "graphs.pt", map_location="cpu", weights_only=False)
    graphs = payload["graphs"]
    if initial is not None:
        scaler_path = initial.parent / "xtb_scaler_activity.json"
    else:
        scaler_path = options.split / "xtb_scaler_activity.json"
    if scaler_path.is_file():
        scalers = read_json(scaler_path)
    elif initial is not None and (arch["use_xtb_features"] or arch.get("use_gasteiger_features")):
        raise FileNotFoundError(scaler_path)
    else:
        scalers = fit_scalers(frames["activity_idac"]["train"], graphs, arch)
    reader = GraphReader(graphs, scalers, arch)
    training, validation = make_loaders(frames, reader, args)
    model = NRTLActivityModel(**arch).to(device)
    if initial is not None:
        model.load_state_dict(torch.load(initial, map_location=device, weights_only=True))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = build_lr_scheduler(optimizer, args)
    stop = EarlyStopping(args.early_stopping_patience, args.early_stopping_min_delta)
    directory.mkdir(parents=True, exist_ok=True)
    write_json(root / "model_config.json", arch)
    write_json(root / "solver.json", solver)
    if reader.scalers:
        write_json(directory / "xtb_scaler_activity.json", scalers)
    for epoch in range(1, args.epochs + 1):
        warmup = initial is not None and epoch <= getattr(args, "finetune_warmup_epochs", 0)
        if warmup:
            apply_finetune_lr_warmup(optimizer, args.lr, epoch, args.finetune_warmup_epochs,
                                     args.finetune_warmup_start_factor)
        train_epoch(model, training, optimizer, device, args, epoch)
        value = evaluate(model, validation, device, args)
        if not math.isfinite(value):
            raise ValueError(f"Nonfinite validation score at epoch {epoch}: {value}")
        state = stop.step(value, epoch)
        if scheduler is not None and not warmup:
            scheduler.step(value)
        if state["improved"]:
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, directory / "best_model.pt")
        print(json.dumps(dict(epoch=epoch, monitor=args.validation_monitor, value=value,
                              best_epoch=stop.best_epoch, best_score=stop.best_score)), flush=True)
        if state["should_stop"]:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Model root containing the shared architecture and fold directories.")
    parser.add_argument("--protocol", default="system_cold")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--model-config", type=Path, help="Architecture JSON for a custom AdaptGNN model.")
    parser.add_argument("--solver-config", type=Path, help="Phase-solver JSON for tie-line evaluation.")
    parser.add_argument("--init", type=Path, help="Initialize from the pure state dictionary of a fitted model.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--steps-per-epoch", type=int, help="Override the training batch budget for small datasets.")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--seed", type=int)
    run(parser.parse_args())


if __name__ == "__main__":
    main()

