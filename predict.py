"""Run an AdaptGNN-NRTL checkpoint on IDAC observations or tie-line feeds."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from Data.dataset import ActivityCoefficientDataset, TielineDataset, nrtl_collate_fn
from Data.graphs import GraphReader
from Model.nrtl import NRTLActivityModel, compute_nrtl_ln_gamma, set_diagnostics_enabled
from Model.training import move_batch_to_device
from Utils.phase import solve_frame


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def encode(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":"))


def resolve_checkpoint_file(fold_dir, filename, explicit=None):
    if explicit is not None:
        return Path(explicit)
    candidates = [fold_dir / filename]
    for depth in (1, 2):
        if len(fold_dir.parents) > depth:
            candidates.append(fold_dir.parents[depth] / filename)
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"Could not find {filename} in {fold_dir} or its model root")


def predict_fold(fold_dir, data_dir, task, *, split_dir=None, split="test",
                 device="cpu", batch_size=32, xtb_off=False,
                 model_config=None, solver_config=None):
    """Return one prediction table and one table of NRTL parameters, keyed by sample ID."""
    fold_dir, data_dir = Path(fold_dir), Path(data_dir)
    architecture = read_json(resolve_checkpoint_file(fold_dir, "model_config.json", model_config))
    set_diagnostics_enabled(False)
    model = NRTLActivityModel(**architecture).to(device)
    model.load_state_dict(torch.load(fold_dir / "best_model.pt", map_location="cpu", weights_only=True))
    model.eval()
    if xtb_off:
        from experiments.ablations.xtb import disable_xtb
        disable_xtb(model)
    use_scalers = model.model_config["use_xtb_features"] or model.model_config.get("use_gasteiger_features")
    scalers = read_json(fold_dir / "xtb_scaler_activity.json") if use_scalers else {}
    graphs = torch.load(data_dir / "graphs.pt", map_location="cpu", weights_only=False)["graphs"]
    frame = pd.read_parquet(data_dir / f"{task}.parquet")
    if split_dir is not None:
        allocation = pd.read_parquet(Path(split_dir) / f"{task}.parquet")
        selected = allocation.loc[allocation.split.eq(split)]
        if "position" in selected:
            selected = selected.sort_values("position")
        frame["sample_id"] = frame["sample_id"].astype(str)
        ids = selected.sample_id.astype(str)
        frame = frame.set_index("sample_id").loc[ids].reset_index()
    if task == "activity" and "observation_type" in frame:
        frame = frame.loc[frame.observation_type.eq("idac")]
    frame = frame.reset_index(drop=True)
    if frame.empty:
        raise ValueError(f"No {task} records in the requested selection")
    dataset_class = {"activity": ActivityCoefficientDataset, "tieline": TielineDataset}[task]
    dataset = dataset_class(frame, GraphReader(graphs, scalers, model.model_config))
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=nrtl_collate_fn)
    params, predictions = [], []
    with torch.no_grad():
        for batch in loader:
            output = model(move_batch_to_device(batch, torch.device(device)))
            nrtl = output["nrtl_parameters"]
            a, b, alpha = [nrtl[key].detach().cpu().double() for key in ("aspen_A", "aspen_B", "alpha_C")]
            temperatures = batch["temperature_K"].cpu().double()
            tau = a + b / temperatures[:, None, None]
            if task == "activity":
                log_gamma = compute_nrtl_ln_gamma(batch["composition_x"].double(), tau, alpha,
                                                  batch["component_mask"].bool())
            for i, sid in enumerate(batch["sample_id"]):
                n = int(batch["component_mask"][i].sum())
                record = dict(sample_id=sid, system_key=batch["system_key"][i],
                              n_components=n, temperature_K=float(temperatures[i]))
                matrices = {key + "_json": encode(matrix[i, :n, :n].tolist())
                            for key, matrix in (("aspen_A", a), ("aspen_B", b), ("alpha_C", alpha), ("tau", tau))}
                if task == "activity":
                    target = int(batch["target_component_index"][i])
                    params.append(dict(**record, **matrices, observation_type="idac",
                                       components_json=encode(batch["component_identity_names"][i]),
                                       composition_x_json=encode(batch["composition_x"][i, :n].tolist()),
                                       target_component_index=target))
                    pred_row = dict(sample_id=sid, system_key=record["system_key"],
                                    temperature_K=record["temperature_K"], observation_type="idac",
                                    pred_ln_gamma=float(log_gamma[i, target]))
                    target_val = float(batch["target_ln_gamma"][i])
                    if np.isfinite(target_val):
                        pred_row["target_ln_gamma"] = target_val
                    predictions.append(pred_row)
                else:
                    metadata = frame.iloc[len(predictions)]
                    components = json.loads(metadata.components_json)
                    identities = batch["component_identity_names"][i]
                    params.append(dict(**record, **matrices,
                                       components_json=encode(identities),
                                       component_names_json=encode([c.get("name") or identity
                                                                    for c, identity in zip(components, identities)])))
                    feed = np.asarray(batch["feed_x"][i, :n].tolist(), dtype=float)
                    feed /= feed.sum()
                    extra = {field: metadata[field] for field in
                             ("endpoint_observation_basis", "phase1_native_json", "phase2_native_json",
                              "endpoint_molar_masses_json")
                             if field in frame and pd.notna(metadata[field])}
                    p1 = batch["phase1_x"][i, :n].tolist()
                    p2 = batch["phase2_x"][i, :n].tolist()
                    if np.isfinite(p1).all() and np.isfinite(p2).all():
                        extra["true_phase1_x_json"] = encode(p1)
                        extra["true_phase2_x_json"] = encode(p2)
                    predictions.append(dict(**record, **extra,
                                            dataset_position=len(predictions), feed_x_json=encode(feed.tolist()),
                                            feed_source=batch["feed_source"][i],
                                            **{k: v for k, v in matrices.items() if k != "tau_json"}))
    predictions = pd.DataFrame(predictions)
    if task == "activity" and "target_ln_gamma" in predictions:
        cols = ["sample_id", "system_key", "temperature_K", "observation_type", "target_ln_gamma", "pred_ln_gamma"]
        predictions = predictions[cols]
    if task == "tieline":
        settings = read_json(resolve_checkpoint_file(fold_dir, "solver.json", solver_config))
        solved = solve_frame(predictions, settings["solver"], settings.get("multicomponent_solver"))
        fields = ["sample_id", "system_key", "n_components", "temperature_K",
                  "feed_x_json", "feed_source",
                  "true_phase1_x_json", "true_phase2_x_json", "endpoint_observation_basis", "phase1_native_json",
                  "phase2_native_json", "endpoint_molar_masses_json", "raw_status", "polished_attempted",
                  "polished_root_converged", "polished_status", "polished_phase_split_supported",
                  "polished_valid", "polished_gibbs_supported", "polished_global_grid_supported",
                  "polished_phase1_composition", "polished_phase2_composition", "polished_phase1_fraction",
                  "polished_aligned_phase1_x_json", "polished_aligned_phase2_x_json",
                  "polished_equilibrium_log_activity_max", "polished_material_balance_max_abs_error",
                  "polished_endpoint_mae", "polished_endpoint_rmsd_percent", "native_endpoint_rmsd_percent"]
        predictions = solved[[field for field in fields if field in solved and not solved[field].isna().all()]]
    return predictions, pd.DataFrame(params)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path, help="Checkpoint directory containing best_model.pt")
    parser.add_argument("--data", required=True, type=Path, help="Dataset directory")
    parser.add_argument("--split-dir", type=Path, help="Fold assignments; omit to predict all input records")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--task", choices=["activity", "tieline"], required=True)
    parser.add_argument("--model-config", type=Path, help="Override model_config.json path")
    parser.add_argument("--solver-config", type=Path, help="Override solver.json path")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", default=64, type=int)
    parser.add_argument("--xtb-off", action="store_true", help="Disable xTB inputs with the trained weights held fixed")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    predictions, parameters = predict_fold(args.checkpoint, args.data, args.task,
                                          split_dir=args.split_dir, split=args.split,
                                          device=args.device, batch_size=args.batch_size, xtb_off=args.xtb_off,
                                          model_config=args.model_config, solver_config=args.solver_config)
    args.out.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.out / f"{args.task}_predictions.csv", index=False)
    parameters.to_csv(args.out / f"{args.task}_parameters.csv", index=False)
    print(f"{len(predictions)} {args.task} predictions written to {args.out}")


if __name__ == "__main__":
    main()
