"""Train an Adapt architecture ablation on a fixed cross-validation fold."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=["IL", "DES"])
    parser.add_argument("variant", choices=["no_projection", "with_projection"],
                        help="Remove or retain the graph output projection")
    parser.add_argument("--protocol", choices=["random", "system_cold", "component_cold"], default="system_cold")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--datasets", type=Path, default=ROOT / "datasets")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    domain = args.domain.lower()
    split = args.datasets / "splits" / args.domain / args.protocol / f"fold_{args.fold:02d}"
    for stage in ("idac", "joint"):
        subprocess.run([sys.executable, str(ROOT / "train.py"),
                        "--config", str(ROOT / "configs" / f"{domain}_{stage}.json"),
                        "--model-config", str(ROOT / "configs" / "ablations" / f"{domain}_{args.variant}.json"),
                        "--dataset", str(args.datasets / args.domain), "--split", str(split),
                        "--protocol", args.protocol, "--fold", str(args.fold), "--device", args.device,
                        "--output", str(args.output)], check=True)


if __name__ == "__main__":
    main()
