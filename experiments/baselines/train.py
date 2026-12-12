"""Train one baseline on explicit training and validation partitions."""
import argparse
import json
from pathlib import Path

from .common import CONFIGS, read_json, read_partition
import torch


def fit(model, dataset, split, out, device, config, *, stage="idac", init=None, features=None,
        embeddings=None, encoder=None, scalers=None):
    frames = {partition: read_partition(dataset / "activity.parquet", split / "activity.parquet", partition)
              for partition in ("train", "val")}
    if model == "deepfm":
        from .deepfm import fit as train_deepfm
        return train_deepfm(frames, config, out, device, features or dataset / "deepfm_features.pt")
    if model == "rittig":
        from .rittig import fit as train_rittig
        return train_rittig(frames, config, out, device)
    from .hanna_train import fit as train_hanna
    partitions = {p: [frame] for p, frame in frames.items()}
    if stage == "joint":
        for p in partitions:
            partitions[p].append(read_partition(dataset / "tieline.parquet", split / "tieline.parquet", p))
    fold_scaler = split / "hanna_scalers.json"
    if scalers is None and fold_scaler.is_file():
        scalers = fold_scaler
    scale_frames = []
    if init is None and scalers is None:
        scale_frames = [frames["train"]]
        if (dataset / "tieline.parquet").is_file():
            scale_frames.append(read_partition(dataset / "tieline.parquet", split / "tieline.parquet", "train"))
    return train_hanna(partitions, config, out, device, init, embeddings, encoder, scalers, scale_frames)


def settings(model, stage, protocol="system_cold", fold=0):
    config = read_json(CONFIGS / f"{model}.json")
    base_seed = config["seed_by_protocol"].get(protocol, config["seed_by_protocol"]["system_cold"])
    if model == "hanna":
        return {**config["fixed"], **config["idac"], **config[stage], "seed": base_seed + fold}
    if stage != "idac":
        raise ValueError(f"{model} supports IDAC training only")
    return {**config, "seed": base_seed + fold}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["deepfm", "rittig", "hanna"])
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fold", type=int, help="Fold index for the random seed (defaults to fold_XX in the split path)")
    parser.add_argument("--protocol", choices=["system_cold", "component_cold", "random"],
                        help="Seed protocol; defaults to the split's parent directory when recognized")
    parser.add_argument("--stage", choices=["idac", "joint"], default="idac")
    parser.add_argument("--init", type=Path, help="Selected HANNA IDAC fold directory")
    parser.add_argument("--features", type=Path)
    parser.add_argument("--embeddings", type=Path)
    parser.add_argument("--encoder", type=Path)
    parser.add_argument("--scalers", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--config", type=Path, help="JSON overrides for this training run")
    args = parser.parse_args()
    if (args.stage == "joint") != (args.init is not None):
        parser.error("A joint run requires its selected IDAC initialization")
    fold = args.fold
    if fold is None:
        suffix = args.split.name[5:] if args.split.name.startswith("fold_") else ""
        fold = int(suffix) if suffix.isdigit() else 0
    protocol = args.protocol or args.split.parent.name
    if protocol not in {"system_cold", "component_cold", "random"}:
        protocol = "system_cold"
    config = settings(args.model, args.stage, protocol, fold)
    if args.config:
        config.update(read_json(args.config))
    torch.set_num_threads(1)
    record = fit(args.model, args.dataset, args.split, args.out, args.device, config,
                 stage=args.stage, init=args.init, features=args.features,
                 embeddings=args.embeddings, encoder=args.encoder, scalers=args.scalers)
    print(json.dumps(record))


if __name__ == "__main__":
    main()
