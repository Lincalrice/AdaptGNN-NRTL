"""NRTL phase equilibrium from component matrices, feed mole fractions and temperature."""
from __future__ import annotations

import json
import math
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd
import torch

from Utils import gibbs as hull
from Utils.composition import mole_to_mass


class NrtlEnergyEngine:
    """Evaluate NRTL Gibbs energies and log activity coefficients."""

    def __init__(
        self,
        matrix_a: np.ndarray,
        matrix_b: np.ndarray,
        matrix_alpha: np.ndarray,
        active_indices: tuple[int, ...],
        device: torch.device,
    ) -> None:
        indices = np.asarray(active_indices, dtype=int)
        self.a = torch.as_tensor(
            np.asarray(matrix_a, dtype=float)[np.ix_(indices, indices)],
            device=device,
            dtype=torch.float64,
        )
        self.b = torch.as_tensor(
            np.asarray(matrix_b, dtype=float)[np.ix_(indices, indices)],
            device=device,
            dtype=torch.float64,
        )
        self.alpha = torch.as_tensor(
            np.asarray(matrix_alpha, dtype=float)[np.ix_(indices, indices)],
            device=device,
            dtype=torch.float64,
        )
        self.device = device
        self.dtype = torch.float64

    def _torch_terms(
        self, compositions: torch.Tensor, temperature_k: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = compositions.clamp_min(1e-30)
        x = x / x.sum(dim=1, keepdim=True)
        tau = self.a + self.b / float(temperature_k)
        interaction = torch.exp(torch.clamp(-self.alpha * tau, -80.0, 80.0))
        denominator = (x[:, :, None] * interaction[None, :, :]).sum(dim=1)
        first = (
            x[:, :, None] * tau[None, :, :] * interaction[None, :, :]
        ).sum(dim=1) / denominator
        second = (
            x[:, None, :]
            * interaction[None, :, :]
            / denominator[:, None, :]
            * (tau[None, :, :] - first[:, None, :])
        ).sum(dim=2)
        return first + second, (x * first).sum(dim=1)

    def log_gamma_tensor(
        self,
        compositions: torch.Tensor,
        _unused_key: tuple[Any, ...],
        temperature_k: float,
        *,
        create_graph: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del create_graph
        return self._torch_terms(compositions, temperature_k)

    def total_gibbs_numpy(
        self,
        compositions: np.ndarray,
        _unused_key: tuple[Any, ...],
        temperature_k: float,
    ) -> np.ndarray:
        values = torch.as_tensor(
            np.asarray(compositions, dtype=float), device=self.device, dtype=self.dtype
        )
        with torch.no_grad():
            _, excess = self._torch_terms(values, temperature_k)
            normalized = values.clamp_min(1e-30)
            normalized = normalized / normalized.sum(dim=1, keepdim=True)
            total = (normalized * torch.log(normalized)).sum(dim=1) + excess
        return total.cpu().numpy()


def json_array(values: np.ndarray) -> str:
    return json.dumps(np.asarray(values, dtype=float).tolist(), ensure_ascii=False)


def parameter_key(
    row: pd.Series, feed_presence_tolerance: float
) -> tuple[Any, ...]:
    feed = np.asarray(json.loads(str(row["feed_x_json"])), dtype=float)
    active_indices = tuple(int(value) for value in np.flatnonzero(feed > feed_presence_tolerance))
    if not 2 <= len(active_indices) <= 7:
        raise ValueError(f"{row['sample_id']} has active feed component count {len(active_indices)}")
    return (
        active_indices,
        float(row["temperature_K"]),
        str(row["aspen_A_json"]),
        str(row["aspen_B_json"]),
        str(row["alpha_C_json"]),
    )


def grouped_positions(
    frame: pd.DataFrame, feed_presence_tolerance: float
) -> list[tuple[tuple[Any, ...], list[int]]]:
    grouped: dict[tuple[Any, ...], list[int]] = defaultdict(list)
    for position, row in frame.iterrows():
        grouped[parameter_key(row, feed_presence_tolerance)].append(int(position))
    return sorted(grouped.items(), key=lambda item: (len(item[0][0]), item[0][1], item[1][0]))


def expand(values: np.ndarray, active_indices: tuple[int, ...], total: int) -> np.ndarray:
    output = np.zeros(total, dtype=float)
    output[np.asarray(active_indices, dtype=int)] = values
    return output


def align_endpoints(
    predicted1: np.ndarray,
    predicted2: np.ndarray,
    true1: np.ndarray,
    true2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    direct = float(np.square(predicted1 - true1).sum() + np.square(predicted2 - true2).sum())
    swapped = float(np.square(predicted2 - true1).sum() + np.square(predicted1 - true2).sum())
    return (predicted2, predicted1) if swapped < direct else (predicted1, predicted2)


def endpoint_metrics(
    predicted1: np.ndarray,
    predicted2: np.ndarray,
    true1: np.ndarray,
    true2: np.ndarray,
) -> dict[str, Any]:
    aligned1, aligned2 = align_endpoints(predicted1, predicted2, true1, true2)
    residual = np.concatenate((aligned1 - true1, aligned2 - true2))
    true_vector = true2 - true1
    predicted_vector = aligned2 - aligned1
    true_length = float(np.linalg.norm(true_vector))
    predicted_length = float(np.linalg.norm(predicted_vector))
    cosine = float(
        np.clip(
            abs(np.dot(true_vector, predicted_vector))
            / max(true_length * predicted_length, 1e-15),
            -1.0,
            1.0,
        )
    )
    rmsd = float(np.sqrt(np.square(residual).mean()))
    return {
        "aligned_phase1_x_json": json_array(aligned1),
        "aligned_phase2_x_json": json_array(aligned2),
        "endpoint_mae": float(np.abs(residual).mean()),
        "endpoint_rmsd_percent": 100.0 * rmsd,
        "tieline_true_length": true_length,
        "tieline_predicted_length": predicted_length,
        "tieline_length_relative_error": abs(predicted_length - true_length)
        / max(true_length, 1e-12),
        "tieline_angle_deg": math.degrees(math.acos(cosine)),
    }


def evaluate_group(
    frame: pd.DataFrame,
    positions: list[int],
    key: tuple[Any, ...],
    *,
    binary_grid_points: int,
    ternary_subdivisions: int,
    max_iterations: int,
    tolerance: float,
    device: torch.device,
    engine: Any | None = None,
    initial_seeds: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    active_indices, temperature_k, a_json, b_json, alpha_json = key
    active_indices = tuple(active_indices)
    if engine is None:
        engine = NrtlEnergyEngine(
            np.asarray(json.loads(a_json), dtype=float),
            np.asarray(json.loads(b_json), dtype=float),
            np.asarray(json.loads(alpha_json), dtype=float),
            active_indices,
            device,
        )
    active_count = len(active_indices)
    if initial_seeds is None and active_count not in (2, 3):
        raise ValueError("Systems with 4-7 active components require initial_seeds from DISCOMAX")
    grid = None if initial_seeds is not None else (
        hull.binary_grid(binary_grid_points)
        if active_count == 2
        else hull.ternary_grid(ternary_subdivisions)
    )
    gibbs = None if grid is None else engine.total_gibbs_numpy(grid, (), temperature_k)
    lower_facets = hull.ternary_lower_facets(grid, gibbs) if grid is not None and active_count == 3 else None
    rows = frame.iloc[positions]
    feeds_full = [np.asarray(json.loads(str(value)), dtype=float) for value in rows["feed_x_json"]]
    feeds = np.stack([value[list(active_indices)] for value in feeds_full])
    feeds /= feeds.sum(axis=1, keepdims=True)
    feed_gibbs = engine.total_gibbs_numpy(feeds, (), temperature_k)
    seeds: list[dict[str, Any]] = []
    if initial_seeds is not None and len(initial_seeds) != len(feeds):
        raise ValueError("Expected one initial seed per feed")
    for position, feed in enumerate(feeds):
        if initial_seeds is not None:
            seed = initial_seeds[position]
            for phase in ['raw_phase1', 'raw_phase2']:
                values = np.asarray(seed[phase], dtype=float)
                if values.shape != (active_count,) or not np.isfinite(values).all():
                    raise ValueError('Initial seed has an invalid phase composition')
                if values.min() < -1e-8 or abs(values.sum() - 1) > 1e-6:
                    raise ValueError('Initial seed lies outside the composition simplex')
            beta = float(seed['raw_fraction'])
            if not 0 <= beta <= 1 or not np.allclose(beta*seed['raw_phase1'] + (1-beta)*seed['raw_phase2'], feed, atol=1e-6, rtol=0):
                raise ValueError('Initial seed violates the feed material balance')
        elif active_count == 2:
            seed = hull.binary_seed(grid, gibbs, feed, float(feed_gibbs[position]))
        else:
            seed = hull.ternary_seed(
                grid,
                gibbs,
                lower_facets,
                feed,
                float(feed_gibbs[position]),
                ternary_subdivisions,
            )
        seeds.append(seed)

    eligible = [index for index, seed in enumerate(seeds) if seed["raw_status"] == "two_phase"]
    solved: dict[str, np.ndarray] | None = None
    feed_phase_gibbs: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    if eligible:
        solved = hull.polish_batch(
            engine,
            (),
            temperature_k,
            feeds[eligible],
            np.stack([seeds[index]["raw_phase1"] for index in eligible]),
            np.stack([seeds[index]["raw_phase2"] for index in eligible]),
            np.asarray([seeds[index]["raw_fraction"] for index in eligible], dtype=float),
            max_iterations=max_iterations,
            tolerance=tolerance,
        )
        combined = np.concatenate((feeds[eligible], solved["phase1"], solved["phase2"]), axis=0)
        values = engine.total_gibbs_numpy(combined, (), temperature_k)
        count = len(eligible)
        feed_phase_gibbs = tuple(np.split(values, [count, 2 * count]))
    eligible_lookup = {source: local for local, source in enumerate(eligible)}

    output: list[dict[str, Any]] = []
    for local_row, (_, row) in enumerate(rows.iterrows()):
        seed = seeds[local_row]
        record = row.to_dict()
        record.update(
            {
                "active_component_count": active_count,
                "active_indices_json": json.dumps(active_indices),
                "raw_status": seed["raw_status"],
                "raw_fraction": float(seed["raw_fraction"]),
                "raw_split_gibbs": float(seed["raw_split_gibbs"]),
                "raw_gibbs_driving_force": float(seed["raw_gibbs_driving_force"]),
                "raw_grid_phase_distance": float(seed["raw_grid_phase_distance"]),
                "raw_active_phase1_x_json": json_array(seed["raw_phase1"]),
                "raw_active_phase2_x_json": json_array(seed["raw_phase2"]),
                "coarse_grid_size": int(len(grid)) if grid is not None else int(seed['coarse_grid_size']),
                "polished_attempted": False,
                "polished_root_converged": False,
                "polished_valid": False,
                "polished_gibbs_supported": False,
                "polished_global_grid_supported": False,
                "polished_phase_split_supported": False,
                "polished_status": "not_applicable",
            }
        )
        if local_row not in eligible_lookup:
            output.append(record)
            continue

        if solved is None or feed_phase_gibbs is None:
            raise RuntimeError("Missing polished phase-split solution")
        solved_index = eligible_lookup[local_row]
        phase1_active = solved["phase1"][solved_index]
        phase2_active = solved["phase2"][solved_index]
        beta = float(solved["fraction"][solved_index])
        residual = solved["residual"][solved_index]
        equilibrium = residual[:active_count]
        material = residual[active_count:]
        equilibrium_max = float(np.abs(equilibrium).max(initial=0.0))
        material_max = float(np.abs(material).max(initial=0.0))
        phase_distance = float(np.linalg.norm(phase1_active - phase2_active))
        minimum_fraction = min(beta, 1.0 - beta)
        feed_g, first_g, second_g = feed_phase_gibbs
        split_gibbs = float(
            beta * first_g[solved_index] + (1.0 - beta) * second_g[solved_index]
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
            split_gibbs <= float(seed["raw_split_gibbs"]) + max(1e-8, 10.0 * tolerance)
        )
        supported = bool(local_valid and gibbs_supported and global_supported)
        total_components = int(row["n_components"])
        phase1 = expand(phase1_active, active_indices, total_components)
        phase2 = expand(phase2_active, active_indices, total_components)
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
        if supported and pd.notna(row.get("true_phase1_x_json")) and pd.notna(row.get("true_phase2_x_json")):
            true1 = np.asarray(json.loads(str(row["true_phase1_x_json"])), dtype=float)[
                :total_components
            ]
            true2 = np.asarray(json.loads(str(row["true_phase2_x_json"])), dtype=float)[
                :total_components
            ]
            if np.isfinite(true1).all() and np.isfinite(true2).all():
                record.update(
                    {f"polished_{name}": value for name, value in endpoint_metrics(
                        phase1, phase2, true1, true2
                    ).items()}
                )
        output.append(record)
    return output


def discomax_seeds(engine, feeds, temperature, config):
    """Compute initial two-phase seeds via discretized DISCOMAX flash."""
    from Utils.solver import discomax_simplex_subdivisions, high_precision_discomax_flash

    z = torch.as_tensor(feeds, dtype=torch.float64, device=engine.device)
    n = z.shape[1]
    tau = (engine.a + engine.b / float(temperature))[None].expand(len(z), -1, -1)
    alpha = engine.alpha[None].expand(len(z), -1, -1)
    with torch.no_grad():
        flash = high_precision_discomax_flash(z, tau, alpha, torch.ones_like(z, dtype=torch.bool),
            grid_points=config['discomax_grid_points'],
            ternary_simplex_subdivisions=config['discomax_ternary_simplex_subdivisions'],
            ternary_phase_fraction_points=config['discomax_ternary_phase_fraction_points'],
            ternary_refinement_levels=config['discomax_ternary_refinement_levels'],
            temperature=config['discomax_temperature_min'],
            tie_break=config['discomax_tie_break'],
            candidate_chunk_size=config['discomax_candidate_chunk_size'])
    if not bool(flash.validity.finite.all()) or not bool(flash.validity.valid_for_prediction.all()):
        raise RuntimeError('DISCOMAX did not produce a finite material-balanced seed')
    first, second = flash.phase1_x.cpu().numpy(), flash.phase2_x.cpu().numpy()
    fractions = flash.phase_fraction.cpu().numpy()
    feed_gibbs = engine.total_gibbs_numpy(feeds, (), temperature)
    subdivisions = discomax_simplex_subdivisions(config['discomax_ternary_simplex_subdivisions'], n)
    nodes = math.comb(subdivisions + n - 1, n - 1)
    result = []
    for i, feed in enumerate(feeds):
        beta = float(fractions[i])
        phases = np.stack([first[i], second[i]])
        computed = engine.total_gibbs_numpy(phases, (), temperature)
        split_gibbs = beta * computed[0] + (1 - beta) * computed[1]
        distance = float(np.linalg.norm(first[i] - second[i]))
        advantage = float(feed_gibbs[i] - split_gibbs)
        two_phase = advantage > 1e-8 and distance >= 1e-4 and min(beta, 1 - beta) >= 1e-8
        result.append(dict(raw_status='two_phase' if two_phase else 'single_phase',
            raw_phase1=first[i] if two_phase else feed, raw_phase2=second[i] if two_phase else feed,
            raw_fraction=beta if two_phase else 0.5, raw_split_gibbs=float(split_gibbs) if two_phase else float(feed_gibbs[i]),
            raw_gibbs_driving_force=advantage if two_phase else 0.0, raw_grid_phase_distance=distance if two_phase else 0.0,
            raw_global_candidate_kind='discomax_multicomponent_two_phase_grid',
            coarse_grid_size=nodes, candidate_count=int(flash.candidate_count[i]), subdivisions=subdivisions))
    return result


def solve_frame(cases, settings, multicomponent_settings=None):
    records = []
    for key, positions in grouped_positions(cases, 1e-12):
        extra = {}
        if len(key[0]) > 3:
            engine = NrtlEnergyEngine(
                *(np.asarray(json.loads(value)) for value in key[2:]), key[0], torch.device("cpu"))
            feeds = np.stack([np.asarray(json.loads(value))[list(key[0])]
                              for value in cases.iloc[positions].feed_x_json])
            feeds /= feeds.sum(1, keepdims=True)
            extra = dict(engine=engine, initial_seeds=discomax_seeds(
                engine, feeds, key[1], multicomponent_settings))
        records.extend(evaluate_group(cases, positions, key,
                       device=torch.device("cpu"), **extra, **settings))
    result = pd.DataFrame(records).sort_values("dataset_position").reset_index(drop=True)
    if "endpoint_observation_basis" in result and "true_phase1_x_json" in result:
        def vector(value):
            decoded = json.loads(value)
            return np.asarray(list(decoded.values()) if isinstance(decoded, dict) else decoded, dtype=float)

        result["native_endpoint_rmsd_percent"] = np.nan
        for index, row in result.iterrows():
            if not row.polished_phase_split_supported:
                continue
            predictions = [vector(row[f"polished_phase{phase}_composition"]) for phase in (1, 2)]
            if row.endpoint_observation_basis == "mass_fraction":
                if pd.isna(row.get("phase1_native_json")) or pd.isna(row.get("phase2_native_json")):
                    continue
                masses = vector(row.endpoint_molar_masses_json)
                predictions = [mole_to_mass(x, masses) for x in predictions]
                targets = [vector(row[f"phase{phase}_native_json"]) for phase in (1, 2)]
            else:
                if pd.isna(row.get("true_phase1_x_json")) or pd.isna(row.get("true_phase2_x_json")):
                    continue
                targets = [vector(row[f"true_phase{phase}_x_json"])[:int(row.n_components)] for phase in (1, 2)]
            result.loc[index, "native_endpoint_rmsd_percent"] = endpoint_metrics(
                *predictions, *targets)["endpoint_rmsd_percent"]
    return result
