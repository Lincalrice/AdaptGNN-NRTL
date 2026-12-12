"""Solve the liquid-liquid equilibrium of a ternary feed with an AdaptGNN-NRTL fold."""
import argparse
import json
from pathlib import Path

from predict import predict_fold
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = Path(__file__).resolve().parent / "data"
    predictions, _ = predict_fold(args.checkpoint, data, "tieline", split_dir=data / "splits")
    row = predictions.iloc[0]
    print(f"sample_id = {row.sample_id}")
    print(f"status = {row.polished_status}")
    if row.polished_phase_split_supported:
        for phase in (1, 2):
            values = json.loads(row[f"polished_phase{phase}_composition"])
            print(f"phase{phase}_x = [{', '.join(f'{x:.5f}' for x in values)}]")
        print(f"phase1_fraction = {row.polished_phase1_fraction:.5f}")


if __name__ == "__main__":
    main()
