"""Predict the infinite-dilution activity coefficient of an alcohol in an ionic liquid."""
import argparse
from pathlib import Path

from predict import predict_fold
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = Path(__file__).resolve().parent / "data"
    predictions, _ = predict_fold(args.checkpoint, data, "activity", split_dir=data / "splits")
    row = predictions.iloc[0]
    print(f"sample_id = {row.sample_id}")
    print(f"temperature_K = {row.temperature_K:.2f}")
    print(f"pred_ln_gamma = {row.pred_ln_gamma:.5f}")


if __name__ == "__main__":
    main()
