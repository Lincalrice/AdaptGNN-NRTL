"""Predict IDACs or HANNA tie-lines with a saved baseline fold."""
import argparse
from pathlib import Path

from .common import read_partition
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["deepfm", "rittig", "hanna"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--partition", default="test", choices=["train", "val", "test"])
    parser.add_argument("--checkpoint", type=Path, required=True, help="Directory containing best_model.pt")
    parser.add_argument("--features", type=Path, help="DeepFM descriptor tensor file")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--encoder", type=Path, help="ChemBERTa directory with canonical_smiles.json")
    source.add_argument("--embeddings", type=Path, help="HANNA molecular embeddings (.npz)")
    parser.add_argument("--hanna-evaluation", choices=["equilibrium", "grid"],
                        help="Tie-line solver ('equilibrium': Gibbs hull + Newton; 'grid': differentiable grid, default for val)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    frame = read_partition(args.data, args.split, args.partition)
    if args.model == "deepfm":
        from .deepfm import predict
        result = predict(frame, args.checkpoint, args.features, args.device)
    elif args.model == "rittig":
        from .rittig import predict
        result = predict(frame, args.checkpoint, args.device)
    else:
        from .hanna import predict
        evaluation = args.hanna_evaluation or ("grid" if args.partition == "val" else "equilibrium")
        result = predict(frame, args.checkpoint, args.embeddings, args.encoder, args.device, evaluation)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)
    print(f"Wrote {len(result)} predictions to {args.out}")


if __name__ == "__main__":
    main()
