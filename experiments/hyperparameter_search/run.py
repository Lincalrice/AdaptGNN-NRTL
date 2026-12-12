"""Fit and rank hyperparameter candidates on a validation fold."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

import pandas as pd

from experiments.baselines.common import read_json, save_json

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "configs" / "hyperparameter_search" / "development.json"


def fit_adapt(domain, stage, params, directory, dataset, split, protocol, fold, parent, device):
    config = ROOT / "configs" / f"{domain.lower()}_{stage}.json"
    command = [sys.executable, str(ROOT / "train.py"), "--config", str(config),
               "--dataset", str(dataset), "--split", str(split), "--output", str(directory),
               "--protocol", protocol, "--fold", str(fold), "--device", device,
               "--lr", str(params["lr"]), "--weight-decay", str(params["weight_decay"])]
    if parent:
        command += ["--init", str(parent / "best_model.pt")]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
    last = None
    for line in process.stdout:
        print(line, end="", flush=True)
        if line.startswith('{"epoch":'):
            last = json.loads(line)
    if process.wait():
        raise subprocess.CalledProcessError(process.returncode, command)
    from predict import predict_fold
    checkpoint = directory / ("IDAC" if stage == "idac" else "joint") / protocol / f"fold_{fold:02d}"
    predictions, _ = predict_fold(checkpoint, dataset, "activity", split_dir=split, split="val", device=device)
    mae = math.fsum(abs(predictions.pred_ln_gamma - predictions.target_ln_gamma)) / len(predictions)
    return {"best_epoch": last["best_epoch"], "score": mae if stage == "idac" else last["best_score"],
            "validation_idac_mae": mae}, checkpoint


def rank(records):
    ranking = sorted(records, key=lambda r: (r["score"], r["candidate"]))
    return [{**record, "rank": i, "selected": i == 1} for i, record in enumerate(ranking, 1)]


def main():
    plan = read_json(PLAN)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=sorted(plan["experiments"]))
    parser.add_argument("stage", choices=["idac", "joint"])
    parser.add_argument("--datasets", type=Path, default=ROOT / "datasets")
    parser.add_argument("--dataset", type=Path, help="Override dataset directory directly")
    parser.add_argument("--split", type=Path, help="Override split fold directory directly")
    parser.add_argument("--protocol", default=plan["protocol"])
    parser.add_argument("--fold", type=int, default=plan["fold"])
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "hyperparameter_search")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--list", action="store_true", help="Show the search fold and candidate configurations")
    args = parser.parse_args()
    stages = plan["experiments"][args.experiment]
    if args.stage not in stages:
        parser.error(f"{args.experiment} has no {args.stage} stage")
    spec = stages[args.stage]
    if args.list:
        print(json.dumps({"protocol": args.protocol, "fold": args.fold, **spec}, indent=2))
        return
    import torch
    torch.set_num_threads(1)
    domain_name, model = args.experiment.split("_")
    domain = domain_name.upper()
    dataset = args.dataset or (args.datasets / domain)
    split = args.split or (args.datasets / "splits" / domain / args.protocol / f"fold_{args.fold:02d}")
    root = args.out / args.experiment
    stage_dir = root / args.stage
    stage_dir.mkdir(parents=True, exist_ok=True)
    parent = None
    if args.stage == "joint":
        parent = root / "idac" / read_json(root / "idac" / "selected.json")["checkpoint"]
    records = []
    for candidate, params in spec["candidates"].items():
        directory = stage_dir / candidate
        if model == "adaptgnn":
            record, checkpoint = fit_adapt(domain, args.stage, params, directory, dataset, split,
                                           args.protocol, args.fold, parent, args.device)
        else:
            from experiments.baselines.train import fit, settings
            config = {**settings(model, args.stage, args.protocol, args.fold), **params}
            record = fit(model, dataset, split, directory, args.device, config, stage=args.stage, init=parent,
                         features=dataset / "deepfm_features.pt", embeddings=dataset / "hanna_embeddings.npz",
                         scalers=None)
            checkpoint = directory
        path = checkpoint.relative_to(stage_dir).as_posix()
        records.append(dict(record, candidate=candidate, metric=spec["metric"], configuration=params, checkpoint=path))
    ranked = rank(records)
    save_json(stage_dir / "selected.json", ranked[0])
    pd.DataFrame([{**r, "configuration": json.dumps(r["configuration"])} for r in ranked]).to_csv(
        stage_dir / "ranking.csv", index=False)


if __name__ == "__main__":
    main()
