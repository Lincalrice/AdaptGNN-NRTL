"""Validate observation tables, convert CSV to Parquet if needed, and build molecular graphs."""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from Data.dataset import component_graph_specs
from Data.graphs import build_molecular_graph
from Data.xtb import XTBRawRecord


def _canonical_system_key(components_payload):
    parts = []
    for component in json.loads(components_payload):
        specs = component_graph_specs(component)
        if not specs:
            raise ValueError(f"Component has no valid SMILES: {component!r}")
        parts.append(".".join(sorted(spec["smiles"] for spec in specs)))
    return "||".join(sorted(parts))


def _load_and_normalize_table(data_dir, task):
    parquet_path = data_dir / f"{task}.parquet"
    csv_path = data_dir / f"{task}.csv"
    if parquet_path.is_file():
        frame = pd.read_parquet(parquet_path)
        modified = False
    elif csv_path.is_file():
        frame = pd.read_csv(csv_path)
        modified = True
    else:
        return None

    required = ["sample_id", "temperature_K", "components_json"]
    if task == "activity":
        required += ["x_json", "target_component_index"]
    missing = [col for col in required if col not in frame.columns]
    if missing:
        raise ValueError(f"{task} table in {data_dir} is missing required columns: {', '.join(missing)}")
    if task == "tieline":
        has_feed = "feed_x_json" in frame.columns
        has_phases = "phase1_x_json" in frame.columns and "phase2_x_json" in frame.columns
        if not (has_feed or has_phases):
            raise ValueError(
                f"tieline table in {data_dir} requires either feed_x_json or both phase1_x_json and phase2_x_json"
            )
    if not pd.api.types.is_string_dtype(frame["sample_id"]):
        frame["sample_id"] = frame["sample_id"].astype(str)
        modified = True
    if not frame["sample_id"].is_unique:
        raise ValueError(f"{task} table in {data_dir} contains duplicate sample_id values")

    if "n_components" not in frame.columns:
        frame["n_components"] = [len(json.loads(p)) for p in frame["components_json"]]
        modified = True
    if "system_key" not in frame.columns:
        frame["system_key"] = [_canonical_system_key(p) for p in frame["components_json"]]
        modified = True
    if task == "activity" and "observation_type" not in frame.columns:
        frame["observation_type"] = "idac"
        modified = True

    if modified:
        frame.to_parquet(parquet_path, index=False)
    return frame


def build_dataset_graphs(data_dir, reuse_graphs=(), xtb_cache=None):
    data_dir = Path(data_dir)
    tables = {task: frame for task in ("activity", "tieline")
              if (frame := _load_and_normalize_table(data_dir, task)) is not None}
    if not tables:
        raise FileNotFoundError(
            f"Expected activity.parquet/.csv or tieline.parquet/.csv in {data_dir}"
        )

    specs = {}
    for frame in tables.values():
        for payload in frame["components_json"].unique():
            for component in json.loads(payload):
                for spec in component_graph_specs(component):
                    specs[spec["graph_key"]] = spec

    graphs = {}
    for path in reuse_graphs:
        saved = torch.load(path, weights_only=False, map_location="cpu")["graphs"]
        graphs.update({key: saved[key] for key in specs.keys() & saved.keys()})

    records = {}
    if xtb_cache is not None:
        entries = json.loads(Path(xtb_cache).read_text(encoding="utf-8-sig"))["entries"]
        smiles = {specs[key]["smiles"] for key in specs.keys() - graphs.keys()}
        records = {s: XTBRawRecord.from_cache_entry(entries[s]) for s in smiles & entries.keys()}
    for key, spec in specs.items():
        if key not in graphs:
            graphs[key] = build_molecular_graph(spec["smiles"], key, spec["role"], records)
    torch.save({"graphs": graphs}, data_dir / "graphs.pt")
    count = sum(bool(graph.xtb_global_mask.any() or graph.xtb_node_mask.any()) for graph in graphs.values())
    print(f"Saved {len(graphs)} graphs to {data_dir / 'graphs.pt'} ({count} with xTB features)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True,
                        help="Dataset directory containing activity/tieline Parquet or CSV tables")
    parser.add_argument("--reuse-graphs", type=Path, nargs="+", default=[],
                        help="Copy matching molecule and role entries from existing graphs.pt files")
    parser.add_argument("--xtb-cache", type=Path, help="Precomputed xTB raw-record JSON")
    args = parser.parse_args()
    build_dataset_graphs(args.data, args.reuse_graphs, args.xtb_cache)


if __name__ == "__main__":
    main()
