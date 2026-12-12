"""Convex-hull phase seeds and Newton refinement of the equilibrium equations."""
from __future__ import annotations
import math
from typing import Any
import numpy as np
import torch
from scipy.spatial import ConvexHull

def binary_grid(points: int) -> np.ndarray:
    x1 = np.linspace(0.0, 1.0, int(points), dtype=float)
    return np.column_stack((x1, 1.0 - x1))


def ternary_grid(subdivisions: int) -> np.ndarray:
    scale = float(subdivisions)
    return np.asarray(
        [
            (first / scale, second / scale, (subdivisions - first - second) / scale)
            for first in range(subdivisions + 1)
            for second in range(subdivisions - first + 1)
        ],
        dtype=float,
    )


def lower_chain_indices(x: np.ndarray, g: np.ndarray) -> np.ndarray:
    hull: list[int] = []
    for index in range(len(x)):
        while len(hull) >= 2:
            first, second = hull[-2], hull[-1]
            cross = (x[second] - x[first]) * (g[index] - g[second]) - (
                g[second] - g[first]
            ) * (x[index] - x[second])
            if cross > 1e-14:
                break
            hull.pop()
        hull.append(index)
    return np.asarray(hull, dtype=int)


def binary_seed(
    grid: np.ndarray,
    gibbs: np.ndarray,
    feed: np.ndarray,
    feed_gibbs: float,
) -> dict[str, Any]:
    chain = lower_chain_indices(grid[:, 0], gibbs)
    position = int(np.searchsorted(grid[chain, 0], feed[0], side="right"))
    position = min(max(position, 1), len(chain) - 1)
    left_index, right_index = int(chain[position - 1]), int(chain[position])
    left, right = grid[left_index], grid[right_index]
    denominator = float(right[0] - left[0])
    beta = float((right[0] - feed[0]) / denominator) if denominator > 0 else 0.5
    split_gibbs = beta * float(gibbs[left_index]) + (1.0 - beta) * float(gibbs[right_index])
    phase_distance = float(np.linalg.norm(left - right))
    skipped_grid_point = right_index - left_index > 1
    advantage = float(feed_gibbs - split_gibbs)
    two_phase = bool(skipped_grid_point and phase_distance >= 1e-4 and advantage > 1e-8)
    return {
        "raw_status": "two_phase" if two_phase else "single_phase",
        "raw_phase1": left if two_phase else feed,
        "raw_phase2": right if two_phase else feed,
        "raw_fraction": beta if two_phase else 0.5,
        "raw_split_gibbs": split_gibbs if two_phase else float(feed_gibbs),
        "raw_gibbs_driving_force": advantage if two_phase else 0.0,
        "raw_grid_phase_distance": phase_distance if two_phase else 0.0,
        "raw_global_candidate_kind": "binary_lower_convex_envelope",
    }


def ternary_lower_facets(grid: np.ndarray, gibbs: np.ndarray) -> np.ndarray:
    cloud = np.column_stack((grid[:, :2], gibbs))
    hull = ConvexHull(cloud, qhull_options="QJ")
    return hull.simplices[hull.equations[:, 2] < -1e-10]


def ternary_seed(
    grid: np.ndarray,
    gibbs: np.ndarray,
    lower_facets: np.ndarray,
    feed: np.ndarray,
    feed_gibbs: float,
    subdivisions: int,
) -> dict[str, Any]:
    vertices = grid[lower_facets, :2]
    origin = vertices[:, 0, :]
    matrices = np.stack((vertices[:, 1, :] - origin, vertices[:, 2, :] - origin), axis=-1)
    # Solve the two-dimensional barycentric coordinates analytically.
    first_first = matrices[:, 0, 0]
    first_second = matrices[:, 0, 1]
    second_first = matrices[:, 1, 0]
    second_second = matrices[:, 1, 1]
    determinant = first_first * second_second - first_second * second_first
    nondegenerate = np.abs(determinant) > 1e-12
    barycentric = np.full((len(lower_facets), 3), np.nan, dtype=float)
    difference = feed[:2][None, :] - origin
    solved = np.column_stack(
        (
            (
                second_second[nondegenerate] * difference[nondegenerate, 0]
                - first_second[nondegenerate] * difference[nondegenerate, 1]
            )
            / determinant[nondegenerate],
            (
                -second_first[nondegenerate] * difference[nondegenerate, 0]
                + first_first[nondegenerate] * difference[nondegenerate, 1]
            )
            / determinant[nondegenerate],
        )
    )
    barycentric[nondegenerate, 1:] = solved
    barycentric[nondegenerate, 0] = 1.0 - solved.sum(axis=1)
    contains = nondegenerate & np.all(np.where(np.isnan(barycentric), -np.inf, barycentric) >= -1e-8, axis=1)
    if not bool(contains.any()):
        return {
            "raw_status": "no_lower_facet",
            "raw_phase1": feed,
            "raw_phase2": feed,
            "raw_fraction": 0.5,
            "raw_split_gibbs": float(feed_gibbs),
            "raw_gibbs_driving_force": 0.0,
            "raw_grid_phase_distance": 0.0,
            "raw_global_candidate_kind": "ternary_lower_convex_envelope",
        }
    candidate_indices = np.flatnonzero(contains)
    planes = np.sum(
        barycentric[candidate_indices] * gibbs[lower_facets[candidate_indices]], axis=1
    )
    facet_position = int(candidate_indices[int(np.argmax(planes))])
    facet = lower_facets[facet_position]
    weights = np.clip(barycentric[facet_position], 0.0, None)
    weights /= weights.sum()
    points = grid[facet]
    positive = np.flatnonzero(weights > 1e-8)
    split_gibbs = float(weights @ gibbs[facet])
    advantage = float(feed_gibbs - split_gibbs)
    spacing = 1.0 / float(subdivisions)

    if positive.size <= 1:
        status = "single_phase"
        phase1 = phase2 = feed
        beta = 0.5
    elif positive.size == 2:
        first, second = (int(positive[0]), int(positive[1]))
        phase1, phase2 = points[first], points[second]
        beta = float(weights[first] / (weights[first] + weights[second]))
        status = "two_phase"
    else:
        distances = np.asarray(
            [
                (np.linalg.norm(points[0] - points[1]), (0, 1, 2)),
                (np.linalg.norm(points[0] - points[2]), (0, 2, 1)),
                (np.linalg.norm(points[1] - points[2]), (1, 2, 0)),
            ],
            dtype=object,
        )
        closest_distance, order = min(distances, key=lambda item: float(item[0]))
        first, second, far = order
        # Merge the closest pair of vertices before testing the continuous two-phase root.
        beta = float(weights[first] + weights[second])
        phase1 = (weights[first] * points[first] + weights[second] * points[second]) / beta
        phase2 = points[far]
        status = "two_phase"

    phase_distance = float(np.linalg.norm(phase1 - phase2))
    if status == "two_phase" and (advantage <= 1e-8 or phase_distance < 2.1 * spacing):
        status = "single_phase"
        phase1 = phase2 = feed
        beta = 0.5
        phase_distance = 0.0
        split_gibbs = float(feed_gibbs)
        advantage = 0.0
    return {
        "raw_status": status,
        "raw_phase1": phase1,
        "raw_phase2": phase2,
        "raw_fraction": beta,
        "raw_split_gibbs": split_gibbs,
        "raw_gibbs_driving_force": advantage,
        "raw_grid_phase_distance": phase_distance,
        "raw_global_candidate_kind": "ternary_lower_convex_envelope",
    }


def reduced_logits(composition: np.ndarray) -> np.ndarray:
    # Keep boundary seeds away from saturated softmax gradients.
    values = np.clip(np.asarray(composition, dtype=float), 1e-6, None)
    values /= values.sum()
    return np.log(values[:-1] / values[-1])


def initial_root_state(phase1: np.ndarray, phase2: np.ndarray, fraction: float) -> np.ndarray:
    beta = float(np.clip(fraction, 1e-12, 1.0 - 1e-12))
    return np.concatenate(
        (reduced_logits(phase1), reduced_logits(phase2), [math.log(beta / (1.0 - beta))])
    )


def decode_root_state(state: torch.Tensor, component_count: int) -> tuple[torch.Tensor, ...]:
    reduced = component_count - 1
    zero = torch.zeros((len(state), 1), device=state.device, dtype=state.dtype)
    phase1 = torch.softmax(torch.cat((state[:, :reduced], zero), dim=1), dim=1)
    phase2 = torch.softmax(
        torch.cat((state[:, reduced : 2 * reduced], zero), dim=1), dim=1
    )
    fraction = torch.sigmoid(state[:, -1])
    return phase1, phase2, fraction


def root_residual(
    state: torch.Tensor,
    feed: torch.Tensor,
    engine: Any,
    smiles: tuple[str, ...],
    temperature_K: float,
    *,
    create_graph: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    component_count = int(feed.shape[1])
    phase1, phase2, fraction = decode_root_state(state, component_count)
    phases = torch.cat((phase1, phase2), dim=0)
    log_gamma, _ = engine.log_gamma_tensor(
        phases, smiles, temperature_K, create_graph=create_graph
    )
    gamma1, gamma2 = log_gamma.chunk(2, dim=0)
    equilibrium = (
        torch.log(phase1.clamp_min(1e-30))
        + gamma1
        - torch.log(phase2.clamp_min(1e-30))
        - gamma2
    )
    reconstructed = fraction[:, None] * phase1 + (1.0 - fraction[:, None]) * phase2
    material = reconstructed[:, :-1] - feed[:, :-1]
    return torch.cat((equilibrium, material), dim=1), phase1, phase2, fraction


def polish_batch(
    engine: Any,
    smiles: tuple[str, ...],
    temperature_K: float,
    feeds: np.ndarray,
    initial_phase1: np.ndarray,
    initial_phase2: np.ndarray,
    initial_fraction: np.ndarray,
    *,
    max_iterations: int,
    tolerance: float,
) -> dict[str, np.ndarray]:
    states = np.stack(
        [
            initial_root_state(first, second, beta)
            for first, second, beta in zip(
                initial_phase1, initial_phase2, initial_fraction, strict=True
            )
        ],
        axis=0,
    )
    state = torch.as_tensor(states, device=engine.device, dtype=engine.dtype)
    feed = torch.as_tensor(feeds, device=engine.device, dtype=engine.dtype)
    evaluations = np.zeros(len(states), dtype=int)
    condition = np.full(len(states), np.nan, dtype=float)
    iterations = np.zeros(len(states), dtype=int)
    damping = 1e-10

    for iteration in range(int(max_iterations)):
        state = state.detach().requires_grad_(True)
        residual, _, _, _ = root_residual(
            state,
            feed,
            engine,
            smiles,
            temperature_K,
            create_graph=True,
        )
        evaluations += 1
        maximum = residual.detach().abs().amax(dim=1)
        active = maximum > float(tolerance)
        iterations[active.detach().cpu().numpy()] = iteration + 1
        if not bool(active.any()):
            break
        dimension = int(residual.shape[1])
        jacobian_rows: list[torch.Tensor] = []
        for output_index in range(dimension):
            gradient = torch.autograd.grad(
                residual[:, output_index].sum(),
                state,
                retain_graph=output_index < dimension - 1,
            )[0]
            jacobian_rows.append(gradient)
        jacobian = torch.stack(jacobian_rows, dim=1).detach()
        residual_value = residual.detach()
        singular_values = torch.linalg.svdvals(jacobian)
        condition_tensor = singular_values[:, 0] / singular_values[:, -1].clamp_min(1e-30)
        condition = condition_tensor.detach().cpu().numpy()
        identity = torch.eye(dimension, device=state.device, dtype=state.dtype)[None, :, :]
        normal = jacobian.transpose(1, 2) @ jacobian + damping * identity
        right = -(jacobian.transpose(1, 2) @ residual_value[:, :, None]).squeeze(-1)
        try:
            step = torch.linalg.solve(normal, right)
        except RuntimeError:
            step = torch.linalg.lstsq(normal, right[:, :, None]).solution.squeeze(-1)
        largest = step.abs().amax(dim=1).clamp_min(1.0)
        step = step / largest[:, None] * torch.minimum(largest, torch.full_like(largest, 2.0))[:, None]
        step = torch.where(active[:, None], step, torch.zeros_like(step))

        scales = torch.tensor([1.0, 0.5, 0.25, 0.1], device=state.device, dtype=state.dtype)
        candidates = state.detach()[:, None, :] + scales[None, :, None] * step[:, None, :]
        candidate_feed = feed[:, None, :].expand(-1, len(scales), -1)
        flat_state = candidates.reshape(-1, dimension).detach().requires_grad_(True)
        flat_feed = candidate_feed.reshape(-1, feed.shape[1])
        trial_residual, _, _, _ = root_residual(
            flat_state,
            flat_feed,
            engine,
            smiles,
            temperature_K,
            create_graph=False,
        )
        evaluations += len(scales)
        trial_norm = trial_residual.detach().abs().amax(dim=1).reshape(len(state), -1)
        current_norm = maximum[:, None]
        all_norms = torch.cat((current_norm, trial_norm), dim=1)
        selected = torch.argmin(all_norms, dim=1)
        trial_selected = (selected - 1).clamp_min(0)
        chosen = candidates[torch.arange(len(state), device=state.device), trial_selected]
        state = torch.where((selected > 0)[:, None], chosen, state.detach())

    state = state.detach().requires_grad_(True)
    residual, phase1, phase2, fraction = root_residual(
        state,
        feed,
        engine,
        smiles,
        temperature_K,
        create_graph=False,
    )
    evaluations += 1
    return {
        "phase1": phase1.detach().cpu().numpy(),
        "phase2": phase2.detach().cpu().numpy(),
        "fraction": fraction.detach().cpu().numpy(),
        "residual": residual.detach().cpu().numpy(),
        "iterations": iterations,
        "evaluations": evaluations,
        "condition": condition,
    }
