"""Convex-hull initialization and Newton refinement on a fitted HANNA Gibbs surface."""
from __future__ import annotations
import json
import math
from typing import Any
from collections import defaultdict
import numpy as np
import pandas as pd
import torch

from Utils import gibbs

class FrozenScaler:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.mean_ = np.asarray(payload["mean"], dtype=np.float64)
        self.scale_ = np.asarray(payload["scale"], dtype=np.float64)

    def transform(self, values: Any) -> np.ndarray:
        matrix = np.asarray(values, dtype=np.float64)
        return (matrix - self.mean_) / self.scale_

def align_and_metrics(
    predicted1: np.ndarray,
    predicted2: np.ndarray,
    true1: np.ndarray,
    true2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    direct = float(np.square(predicted1 - true1).sum() + np.square(predicted2 - true2).sum())
    swapped_value = float(np.square(predicted2 - true1).sum() + np.square(predicted1 - true2).sum())
    swapped = swapped_value < direct
    aligned1, aligned2 = (predicted2, predicted1) if swapped else (predicted1, predicted2)
    residual = np.concatenate((aligned1 - true1, aligned2 - true2))
    true_vector = true2 - true1
    predicted_vector = aligned2 - aligned1
    true_length = float(np.linalg.norm(true_vector))
    predicted_length = float(np.linalg.norm(predicted_vector))
    cosine = float(
        np.clip(
            np.dot(true_vector, predicted_vector) / max(true_length * predicted_length, 1e-15),
            -1.0,
            1.0,
        )
    )
    metrics = {
        "phase_order_swapped": bool(swapped),
        "endpoint_mae": float(np.abs(residual).mean()),
        "endpoint_rmsd": float(np.sqrt(np.square(residual).mean())),
        "endpoint_rmsd_percent": 100.0 * float(np.sqrt(np.square(residual).mean())),
        "endpoint_max_abs_error": float(np.abs(residual).max(initial=0.0)),
        "tieline_true_length": true_length,
        "tieline_predicted_length": predicted_length,
        "tieline_length_relative_error": abs(predicted_length - true_length) / max(true_length, 1e-12),
        "tieline_angle_deg": math.degrees(math.acos(cosine)),
        "aligned_phase1_x_json": json_array(aligned1),
        "aligned_phase2_x_json": json_array(aligned2),
    }
    return aligned1, aligned2, metrics

class HannaEnergyEngine:
    """Dimensionless excess Gibbs energy and composition derivatives for one HANNA fold."""

    def __init__(
        self,
        model: torch.nn.Module,
        embedding_cache: dict[str, np.ndarray],
        temperature_scaler: FrozenScaler,
        *,
        device: torch.device,
        batch_size: int,
    ) -> None:
        self.model = model.to(device=device, dtype=torch.float64).eval()
        self.model.requires_grad_(False)
        self.embedding_cache = embedding_cache
        self.temperature_scaler = temperature_scaler
        self.device = device
        self.dtype = torch.float64
        self.batch_size = int(batch_size)
        self._system_cache: dict[tuple[str, ...], tuple[torch.Tensor, torch.Tensor]] = {}

    def _system_context(
        self, smiles: tuple[str, ...]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cached = self._system_cache.get(smiles)
        if cached is not None:
            return cached
        embedding = torch.stack(
            [
                torch.as_tensor(
                    self.embedding_cache[value], device=self.device, dtype=self.dtype
                )
                for value in smiles
            ],
            dim=0,
        )
        with torch.no_grad():
            theta = self.model.theta(embedding.unsqueeze(0)).squeeze(0)
            delta = theta[:, None, :] - theta[None, :, :]
            rbf = torch.exp(-float(self.model.gamma) * torch.square(delta).sum(dim=-1))
        result = (theta.detach(), rbf.detach())
        self._system_cache[smiles] = result
        return result

    def _scaled_temperature(self, temperature_k: float) -> float:
        value = self.temperature_scaler.transform(
            np.asarray([[temperature_k]], dtype=float)
        )
        return float(np.asarray(value).reshape(-1)[0])

    def g_excess_tensor(
        self,
        complete_x: torch.Tensor,
        smiles: tuple[str, ...],
        temperature_k: float,
    ) -> torch.Tensor:
        theta, rbf = self._system_context(smiles)
        component_count = int(complete_x.shape[1])
        pair_i, pair_j = torch.triu_indices(
            component_count, component_count, offset=1, device=self.device
        )
        adjusted = torch.einsum("bj,ij->bi", complete_x, rbf)
        xi = 0.5 * (1.0 + adjusted[:, pair_i] - adjusted[:, pair_j])
        xj = 1.0 - xi
        batch = int(complete_x.shape[0])
        pair_count = int(pair_i.numel())
        temperature = torch.full(
            (batch, pair_count, 1),
            self._scaled_temperature(temperature_k),
            device=self.device,
            dtype=self.dtype,
        )
        theta_i = theta[pair_i].unsqueeze(0).expand(batch, -1, -1)
        theta_j = theta[pair_j].unsqueeze(0).expand(batch, -1, -1)
        ci = torch.cat((theta_i, xi.unsqueeze(-1), temperature), dim=-1)
        cj = torch.cat((theta_j, xj.unsqueeze(-1), temperature), dim=-1)
        pair_g_e = self.model.phi(
            self.model.alpha(ci) + self.model.alpha(cj)
        ).squeeze(-1)
        correction = (
            complete_x[:, pair_i]
            * complete_x[:, pair_j]
            * (1.0 - rbf[pair_i, pair_j]).unsqueeze(0)
        )
        return (pair_g_e * correction).sum(dim=-1)

    def total_gibbs_tensor(
        self,
        complete_x: torch.Tensor,
        smiles: tuple[str, ...],
        temperature_k: float,
    ) -> torch.Tensor:
        ideal = torch.where(
            complete_x > 0,
            complete_x
            * torch.log(complete_x.clamp_min(torch.finfo(complete_x.dtype).tiny)),
            torch.zeros_like(complete_x),
        ).sum(dim=-1)
        return ideal + self.g_excess_tensor(complete_x, smiles, temperature_k)

    def total_gibbs_numpy(
        self,
        compositions: np.ndarray,
        smiles: tuple[str, ...],
        temperature_k: float,
    ) -> np.ndarray:
        values: list[np.ndarray] = []
        for start in range(0, len(compositions), self.batch_size):
            tensor = torch.as_tensor(
                compositions[start : start + self.batch_size],
                device=self.device,
                dtype=self.dtype,
            )
            with torch.no_grad():
                prediction = self.total_gibbs_tensor(tensor, smiles, temperature_k)
            values.append(prediction.detach().cpu().numpy())
        return np.concatenate(values).astype(float, copy=False)

    def log_gamma_tensor(
        self,
        compositions: torch.Tensor,
        smiles: tuple[str, ...],
        temperature_k: float,
        *,
        create_graph: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        independent = compositions[:, :-1]
        complete = torch.cat(
            (independent, 1.0 - independent.sum(dim=-1, keepdim=True)), dim=-1
        )
        g_e = self.g_excess_tensor(complete, smiles, temperature_k)
        derivative = torch.autograd.grad(
            g_e.sum(), independent, create_graph=create_graph, retain_graph=True
        )[0]
        weighted = (independent * derivative).sum(dim=-1, keepdim=True)
        first = g_e[:, None] + derivative - weighted
        last = g_e - weighted.squeeze(-1)
        return torch.cat((first, last[:, None]), dim=-1), g_e

def composition(row: pd.Series, prefix: str) -> np.ndarray:
    count = int(row["n_components"])
    return np.asarray(
        [row[f"{prefix}_component_{index}_x"] for index in range(1, count + 1)],
        dtype=float,
    )

def build_groups(frame: pd.DataFrame) -> list[tuple[tuple[str, ...], float, list[int]]]:
    grouped: dict[tuple[tuple[str, ...], float], list[int]] = defaultdict(list)
    for position, row in frame.iterrows():
        count = int(row["n_components"])
        if count not in (2, 3):
            raise ValueError(f"HANNA tie-line evaluation expects two or three components: {row['sample_id']} has {count}")
        smiles = tuple(str(row[f"component_{index}_smiles"]) for index in range(1, count + 1))
        grouped[(smiles, float(row["temperature_K"]))].append(int(position))
    return [
        (key[0], key[1], positions)
        for key, positions in sorted(grouped.items(), key=lambda item: (len(item[0][0]), item[0][0], item[0][1]))
    ]

def json_array(values: np.ndarray) -> str:
    return json.dumps(np.asarray(values, dtype=float).tolist(), ensure_ascii=False)

def evaluate_group(
    frame: pd.DataFrame,
    smiles: tuple[str, ...],
    temperature_k: float,
    positions: list[int],
    engine: HannaEnergyEngine,
    *,
    binary_grid_points: int,
    ternary_subdivisions: int,
    max_iterations: int,
    tolerance: float,
) -> list[dict[str, Any]]:
    count = len(smiles)
    grid = (
        gibbs.binary_grid(binary_grid_points)
        if count == 2
        else gibbs.ternary_grid(ternary_subdivisions)
    )
    grid_energies = engine.total_gibbs_numpy(grid, smiles, temperature_k)
    lower_facets = gibbs.ternary_lower_facets(grid, grid_energies) if count == 3 else None
    rows = frame.iloc[positions]
    true1 = np.stack([composition(row, "phase1") for _, row in rows.iterrows()])
    true2 = np.stack([composition(row, "phase2") for _, row in rows.iterrows()])
    feeds = 0.5 * (true1 + true2)
    feeds /= feeds.sum(axis=1, keepdims=True)
    feed_gibbs = engine.total_gibbs_numpy(feeds, smiles, temperature_k)
    seeds: list[dict[str, Any]] = []
    for local, feed in enumerate(feeds):
        seed = (
            gibbs.binary_seed(grid, grid_energies, feed, float(feed_gibbs[local]))
            if count == 2
            else gibbs.ternary_seed(
                grid,
                grid_energies,
                lower_facets,
                feed,
                float(feed_gibbs[local]),
                ternary_subdivisions,
            )
        )
        seeds.append(seed)

    eligible = [index for index, seed in enumerate(seeds) if seed["raw_status"] == "two_phase"]
    solved: dict[str, np.ndarray] | None = None
    phase_gibbs: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    if eligible:
        solved = gibbs.polish_batch(
            engine,
            smiles,
            temperature_k,
            feeds[eligible],
            np.stack([seeds[index]["raw_phase1"] for index in eligible]),
            np.stack([seeds[index]["raw_phase2"] for index in eligible]),
            np.asarray([seeds[index]["raw_fraction"] for index in eligible]),
            max_iterations=max_iterations,
            tolerance=tolerance,
        )
        combined = np.concatenate((feeds[eligible], solved["phase1"], solved["phase2"]), axis=0)
        values = engine.total_gibbs_numpy(combined, smiles, temperature_k)
        phase_gibbs = tuple(np.split(values, [len(eligible), 2 * len(eligible)]))
    eligible_lookup = {source: local for local, source in enumerate(eligible)}

    records: list[dict[str, Any]] = []
    for local, (source_position, row) in enumerate(rows.iterrows()):
        seed = seeds[local]
        record: dict[str, Any] = {
            "dataset_position": int(source_position),
            "sample_id": str(row["sample_id"]),
            "system_key": str(row["system_key"]),
            "temperature_K": float(row["temperature_K"]),
            "n_components": count,
            "component_smiles_json": json.dumps(smiles, ensure_ascii=False),
            "feed_source": "constructed_tieline_midpoint",
            "feed_x_json": json_array(feeds[local]),
            "true_phase1_x_json": json_array(true1[local]),
            "true_phase2_x_json": json_array(true2[local]),
            "raw_status": seed["raw_status"],
            "raw_fraction": float(seed["raw_fraction"]),
            "raw_split_gibbs": float(seed["raw_split_gibbs"]),
            "raw_gibbs_driving_force": float(seed["raw_gibbs_driving_force"]),
            "raw_grid_phase_distance": float(seed["raw_grid_phase_distance"]),
            "coarse_grid_size": int(len(grid)),
            "polished_attempted": False,
            "polished_root_converged": False,
            "polished_valid": False,
            "polished_gibbs_supported": False,
            "polished_global_grid_supported": False,
            "polished_phase_split_supported": False,
            "polished_status": "not_applicable",
        }
        if local not in eligible_lookup:
            records.append(record)
            continue

        if solved is None or phase_gibbs is None:
            raise RuntimeError("Missing polished phase-split solution")
        solved_index = eligible_lookup[local]
        phase1 = solved["phase1"][solved_index]
        phase2 = solved["phase2"][solved_index]
        beta = float(solved["fraction"][solved_index])
        residual = solved["residual"][solved_index]
        equilibrium = residual[:count]
        material = residual[count:]
        equilibrium_max = float(np.abs(equilibrium).max(initial=0.0))
        material_max = float(np.abs(material).max(initial=0.0))
        phase_distance = float(np.linalg.norm(phase1 - phase2))
        minimum_fraction = min(beta, 1.0 - beta)
        feed_g, phase1_g, phase2_g = phase_gibbs
        split_gibbs = float(
            beta * phase1_g[solved_index] + (1.0 - beta) * phase2_g[solved_index]
        )
        driving_force = float(feed_g[solved_index] - split_gibbs)
        local_valid = bool(
            np.isfinite(residual).all()
            and equilibrium_max <= tolerance
            and material_max <= tolerance
            and phase_distance >= 1e-4
            and minimum_fraction >= 1e-8
        )
        gibbs_supported = bool(driving_force >= -1e-9)
        global_supported = bool(
            split_gibbs
            <= float(seed["raw_split_gibbs"]) + max(1e-8, 10.0 * tolerance)
        )
        supported = bool(local_valid and gibbs_supported and global_supported)
        record.update(
            {
                "polished_attempted": True,
                "polished_root_converged": equilibrium_max <= tolerance
                and material_max <= tolerance,
                "polished_valid": local_valid,
                "polished_gibbs_supported": gibbs_supported,
                "polished_global_grid_supported": global_supported,
                "polished_phase_split_supported": supported,
                "polished_status": (
                    "root_or_local_gate_failed"
                    if not local_valid
                    else "gibbs_unsupported_local_root"
                    if not gibbs_supported
                    else "worse_than_global_grid_seed"
                    if not global_supported
                    else "valid_supported_split"
                ),
                "polished_equilibrium_log_activity_mae": float(np.abs(equilibrium).mean()),
                "polished_equilibrium_log_activity_max": equilibrium_max,
                "polished_material_balance_max_abs_error": material_max,
                "polished_phase_distance": phase_distance,
                "polished_phase1_fraction": beta,
                "polished_minimum_phase_fraction": minimum_fraction,
                "polished_jacobian_condition": float(solved["condition"][solved_index]),
                "polished_iterations": int(solved["iterations"][solved_index]),
                "polished_model_evaluations": int(solved["evaluations"][solved_index]),
                "polished_split_gibbs": split_gibbs,
                "polished_split_gibbs_driving_force": driving_force,
                "polished_phase1_composition": json_array(phase1),
                "polished_phase2_composition": json_array(phase2),
            }
        )
        if supported:
            _, _, metrics = align_and_metrics(
                phase1, phase2, true1[local], true2[local]
            )
            record.update({f"polished_{key}": value for key, value in metrics.items()})
        records.append(record)
    return records

def predict_tielines(model, frame, raw_embeddings, scales, device):
    """Solve binary and ternary midpoint equilibrium tie lines in input row order."""
    frame = frame.reset_index(drop=True)
    groups = build_groups(frame)
    embedding_scaler = FrozenScaler(scales["embedding_scaler"])
    embeddings = {
        smiles: embedding_scaler.transform(raw_embeddings[smiles]).astype(np.float32)
        for smiles in {species for components, _, _ in groups for species in components}
    }
    engine = HannaEnergyEngine(model, embeddings, FrozenScaler(scales["temperature_scaler"]),
                               device=torch.device(device), batch_size=8192)
    records = []
    with torch.enable_grad():
        for components, temperature, positions in groups:
            records.extend(evaluate_group(frame, components, temperature, positions, engine,
                                          binary_grid_points=1001, ternary_subdivisions=40,
                                          max_iterations=12, tolerance=1e-7))
    result = pd.DataFrame(records).sort_values("dataset_position").reset_index(drop=True)
    if "polished_endpoint_rmsd_percent" not in result:
        result["polished_endpoint_rmsd_percent"] = np.nan
    return result
