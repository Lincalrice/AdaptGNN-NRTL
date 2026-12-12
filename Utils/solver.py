"""Differentiable phase equilibrium, stability tests and DISCOMAX flash."""

from __future__ import annotations

from dataclasses import dataclass, field, fields

import torch

from Model.nrtl import clean_composition, compute_nrtl_ln_gamma, log_activity_from_ln_gamma


@dataclass
class PhaseSplitResult:
    phase1_x: torch.Tensor
    phase2_x: torch.Tensor
    phase_fraction: torch.Tensor


SolverStatusValue = torch.Tensor | tuple[bool | None, ...] | None


@dataclass
class FlashSolverStatus:
    """Orthogonal solver checks; ``None`` means the check was not performed."""

    finite: SolverStatusValue
    fixed_iterations_completed: SolverStatusValue
    equilibrium_equations_valid: SolverStatusValue
    material_balance_valid: SolverStatusValue
    simplex_valid: SolverStatusValue
    phase_fraction_valid: SolverStatusValue
    phase_separation_valid: SolverStatusValue
    local_root_valid: SolverStatusValue
    global_stability_valid: SolverStatusValue
    valid_for_prediction: SolverStatusValue
    valid_for_implicit_gradient: SolverStatusValue

    def sample_dict(self, sample_index: int) -> dict[str, bool | None]:
        row: dict[str, bool | None] = {}
        for status_field in fields(self):
            value = getattr(self, status_field.name)
            if value is None:
                row[status_field.name] = None
            elif isinstance(value, torch.Tensor):
                selected = value if value.ndim == 0 else value[int(sample_index)]
                row[status_field.name] = bool(selected.detach().cpu().item())
            else:
                row[status_field.name] = value[int(sample_index)]
        return row


@dataclass
class FlashResult(PhaseSplitResult):
    objective: torch.Tensor
    residual: torch.Tensor
    iterations: int
    converged: torch.Tensor
    status: FlashSolverStatus | None = field(default=None, kw_only=True)


@dataclass
class TPDSearchResult:
    minimum_tpd: torch.Tensor
    minimizing_composition: torch.Tensor
    candidate_index: torch.Tensor
    candidate_tpd: torch.Tensor


@dataclass
class FlashValidity:
    valid_for_prediction: torch.Tensor
    valid_for_implicit_gradient: torch.Tensor
    finite: torch.Tensor
    material_balance_residual: torch.Tensor
    equilibrium_residual: torch.Tensor
    phase_distance: torch.Tensor
    minimum_phase_fraction: torch.Tensor
    jacobian_condition: torch.Tensor


@dataclass
class ImplicitFlashResult(FlashResult):
    validity: FlashValidity
    jacobian_condition: torch.Tensor


@dataclass
class DiscomaxFlashResult(ImplicitFlashResult):
    """DISCOMAX hard equilibrium with soft straight-through diagnostics."""

    soft_phase1_x: torch.Tensor
    soft_phase2_x: torch.Tensor
    candidate_count: torch.Tensor
    grid_spacing: torch.Tensor
    binary_global: torch.Tensor


def phase_equilibrium_component_mask(
    feed_z: torch.Tensor,
    component_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return components that are both nominally defined and present in the feed.

    A component with exactly zero total feed cannot occur in either equilibrium
    phase.  Its chemical-potential equality is therefore not an equation of the
    reduced closed-system flash problem.  Keeping such a component active makes
    the logit root singular at the simplex boundary.
    """

    nominal = (
        torch.ones_like(feed_z, dtype=torch.bool)
        if component_mask is None
        else component_mask.to(device=feed_z.device, dtype=torch.bool)
    )
    feed = clean_composition(feed_z, nominal)
    return nominal & feed.gt(0.0)


def tangent_plane_distance(
    trial_x: torch.Tensor,
    reference_x: torch.Tensor,
    tau: torch.Tensor,
    alpha: torch.Tensor,
    component_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return dimensionless TPD for one or many trial compositions per batch row."""
    if reference_x.dim() != 2 or trial_x.dim() not in {2, 3}:
        raise ValueError("Expected reference_x with shape [B, C] and trial_x with shape [B, C] or [B, K, C]")
    if trial_x.shape[0] != reference_x.shape[0] or trial_x.shape[-1] != reference_x.shape[-1]:
        raise ValueError("Batch and component dimensions differ between trial_x and reference_x")

    reference = clean_composition(reference_x, component_mask)
    reference_ln_gamma = compute_nrtl_ln_gamma(reference, tau, alpha, component_mask)
    reference_log_activity = log_activity_from_ln_gamma(
        reference,
        reference_ln_gamma,
        component_mask,
    )
    if trial_x.dim() == 2:
        trial = clean_composition(trial_x, component_mask)
        trial_ln_gamma = compute_nrtl_ln_gamma(trial, tau, alpha, component_mask)
        trial_log_activity = log_activity_from_ln_gamma(trial, trial_ln_gamma, component_mask)
        return torch.sum(trial * (trial_log_activity - reference_log_activity), dim=-1)

    batch_size, num_candidates, num_components = trial_x.shape
    flat_trial = trial_x.reshape(batch_size * num_candidates, num_components)
    flat_mask = None
    if component_mask is not None:
        flat_mask = (
            component_mask[:, None, :]
            .expand(batch_size, num_candidates, num_components)
            .reshape(batch_size * num_candidates, num_components)
        )
    flat_trial = clean_composition(flat_trial, flat_mask)
    flat_tau = (
        tau[:, None, :, :]
        .expand(batch_size, num_candidates, num_components, num_components)
        .reshape(batch_size * num_candidates, num_components, num_components)
    )
    flat_alpha = (
        alpha[:, None, :, :]
        .expand(batch_size, num_candidates, num_components, num_components)
        .reshape(batch_size * num_candidates, num_components, num_components)
    )
    flat_ln_gamma = compute_nrtl_ln_gamma(flat_trial, flat_tau, flat_alpha, flat_mask)
    flat_log_activity = log_activity_from_ln_gamma(flat_trial, flat_ln_gamma, flat_mask)
    trial = flat_trial.reshape(batch_size, num_candidates, num_components)
    trial_log_activity = flat_log_activity.reshape(batch_size, num_candidates, num_components)
    residual = trial_log_activity - reference_log_activity[:, None, :]
    return torch.sum(trial * residual, dim=-1)


def generate_tpd_candidates(
    reference_x: torch.Tensor,
    component_mask: torch.Tensor | None = None,
    *,
    num_random: int = 32,
    seed: int = 20260711,
    boundary_epsilon: float = 1e-4,
    extra_candidates: torch.Tensor | None = None,
) -> torch.Tensor:
    """Generate deterministic reference, boundary and Dirichlet-like TPD candidates."""
    if reference_x.dim() != 2:
        raise ValueError("Expected reference_x with shape [B, C]")
    if num_random < 0:
        raise ValueError("num_random must be a nonnegative integer")
    reference = clean_composition(reference_x, component_mask)
    batch_size, num_components = reference.shape
    if component_mask is None:
        mask = torch.ones_like(reference, dtype=torch.bool)
    else:
        mask = component_mask.to(device=reference.device, dtype=torch.bool)
    candidates = [reference[:, None, :]]

    eps = float(boundary_epsilon)
    for component_index in range(num_components):
        valid = mask[:, component_index]
        boundary = mask.to(dtype=reference.dtype) * eps
        available = mask.sum(dim=-1).clamp_min(1).to(dtype=reference.dtype)
        dominant = 1.0 - eps * (available - 1.0)
        boundary[:, component_index] = torch.where(valid, dominant, boundary[:, component_index])
        boundary = clean_composition(boundary, mask)
        boundary = torch.where(valid[:, None], boundary, reference)
        candidates.append(boundary[:, None, :])

    if num_random:
        generator = torch.Generator(device=reference.device)
        generator.manual_seed(int(seed))
        uniform = torch.rand(
            (batch_size, int(num_random), num_components),
            generator=generator,
            device=reference.device,
            dtype=reference.dtype,
        ).clamp_min(torch.finfo(reference.dtype).tiny)
        positive = -torch.log(uniform) * mask[:, None, :].to(dtype=reference.dtype)
        random_candidates = positive / positive.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        candidates.append(random_candidates)

    if extra_candidates is not None:
        extra = extra_candidates
        if extra.dim() == 2:
            extra = extra[:, None, :]
        if extra.dim() != 3 or extra.shape[0] != batch_size or extra.shape[-1] != num_components:
            raise ValueError("Expected extra_candidates with shape [B, C] or [B, K, C]")
        flat_extra = clean_composition(
            extra.reshape(-1, num_components),
            mask[:, None, :].expand_as(extra).reshape(-1, num_components),
        )
        candidates.append(flat_extra.reshape_as(extra))
    return torch.cat(candidates, dim=1)


def search_minimum_tpd(
    reference_x: torch.Tensor,
    tau: torch.Tensor,
    alpha: torch.Tensor,
    component_mask: torch.Tensor | None = None,
    *,
    num_random: int = 32,
    seed: int = 20260711,
    extra_candidates: torch.Tensor | None = None,
    refinement_steps: int = 0,
    refinement_learning_rate: float = 0.2,
) -> TPDSearchResult:
    """Select the most dangerous candidate without recording the discrete search graph."""
    with torch.no_grad():
        candidates = generate_tpd_candidates(
            reference_x,
            component_mask,
            num_random=num_random,
            seed=seed,
            extra_candidates=extra_candidates,
        )
        candidate_tpd = tangent_plane_distance(candidates, reference_x, tau, alpha, component_mask)
        candidate_index = torch.argmin(candidate_tpd, dim=1)
        batch_index = torch.arange(reference_x.shape[0], device=reference_x.device)
        minimizing = candidates[batch_index, candidate_index]
        minimum = candidate_tpd[batch_index, candidate_index]
    result = TPDSearchResult(
        minimum_tpd=minimum,
        minimizing_composition=minimizing,
        candidate_index=candidate_index,
        candidate_tpd=candidate_tpd,
    )
    if int(refinement_steps) <= 0:
        return result
    refined = refine_tpd_composition(
        reference_x,
        result.minimizing_composition,
        tau,
        alpha,
        component_mask,
        num_steps=int(refinement_steps),
        learning_rate=float(refinement_learning_rate),
    )
    with torch.no_grad():
        refined_tpd = tangent_plane_distance(refined, reference_x, tau, alpha, component_mask)
        use_refined = refined_tpd < result.minimum_tpd
        minimizing = torch.where(use_refined[:, None], refined, result.minimizing_composition)
        minimum = torch.where(use_refined, refined_tpd, result.minimum_tpd)
    return TPDSearchResult(
        minimum_tpd=minimum,
        minimizing_composition=minimizing,
        candidate_index=result.candidate_index,
        candidate_tpd=result.candidate_tpd,
    )


def refine_tpd_composition(
    reference_x: torch.Tensor,
    initial_x: torch.Tensor,
    tau: torch.Tensor,
    alpha: torch.Tensor,
    component_mask: torch.Tensor | None = None,
    *,
    num_steps: int = 24,
    learning_rate: float = 0.2,
) -> torch.Tensor:
    """Locally minimize TPD in masked softmax coordinates."""
    if component_mask is None:
        mask = torch.ones_like(reference_x, dtype=torch.bool)
    else:
        mask = component_mask.to(device=reference_x.device, dtype=torch.bool)
    logits = torch.log(clean_composition(initial_x, mask).clamp_min(1e-12)).detach()
    with torch.enable_grad():
        logits = logits.requires_grad_(True)
        optimizer = torch.optim.Adam([logits], lr=float(learning_rate))
        for _ in range(max(0, int(num_steps))):
            optimizer.zero_grad(set_to_none=True)
            masked_logits = torch.where(mask, logits, torch.full_like(logits, -50.0))
            trial = clean_composition(torch.softmax(masked_logits, dim=-1), mask)
            objective = tangent_plane_distance(
                trial,
                reference_x.detach(),
                tau.detach(),
                alpha.detach(),
                mask,
            ).sum()
            objective.backward()
            optimizer.step()
    with torch.no_grad():
        masked_logits = torch.where(mask, logits, torch.full_like(logits, -50.0))
        return clean_composition(torch.softmax(masked_logits, dim=-1), mask).detach()


def minimum_tpd_stability_loss(
    reference_x: torch.Tensor,
    tau: torch.Tensor,
    alpha: torch.Tensor,
    component_mask: torch.Tensor | None = None,
    *,
    num_random: int = 32,
    seed: int = 20260711,
    tolerance: float = 1e-7,
    extra_candidates: torch.Tensor | None = None,
    refinement_steps: int = 0,
) -> tuple[torch.Tensor, TPDSearchResult]:
    search_result = search_minimum_tpd(
        reference_x,
        tau,
        alpha,
        component_mask,
        num_random=num_random,
        seed=seed,
        extra_candidates=extra_candidates,
        refinement_steps=refinement_steps,
    )
    selected_tpd = tangent_plane_distance(
        search_result.minimizing_composition.detach(),
        reference_x,
        tau,
        alpha,
        component_mask,
    )
    violation = torch.relu(-selected_tpd - float(tolerance))
    return torch.mean(violation.square()), search_result


def _as_phase_fraction_tensor(
    phase_fraction: float | torch.Tensor,
    reference: torch.Tensor,
) -> torch.Tensor:
    if isinstance(phase_fraction, torch.Tensor):
        value = phase_fraction.to(device=reference.device, dtype=reference.dtype)
    else:
        value = torch.full(
            reference.shape[:-1],
            float(phase_fraction),
            dtype=reference.dtype,
            device=reference.device,
        )
    return value.clamp(0.0, 1.0)


def construct_feed_from_tieline(
    phase1_x: torch.Tensor,
    phase2_x: torch.Tensor,
    phase_fraction: float | torch.Tensor = 0.5,
    component_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    phase1 = clean_composition(phase1_x, component_mask)
    phase2 = clean_composition(phase2_x, component_mask)
    beta = _as_phase_fraction_tensor(phase_fraction, phase1).unsqueeze(-1)
    feed = beta * phase1 + (1.0 - beta) * phase2
    return clean_composition(feed, component_mask)


def nrtl_excess_gibbs_over_rt(
    x: torch.Tensor,
    tau: torch.Tensor,
    alpha: torch.Tensor,
    component_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    x_clean = clean_composition(x, component_mask)
    g = torch.exp((-alpha * tau).clamp(min=-50.0, max=50.0))
    if component_mask is not None:
        mask = component_mask.to(dtype=x.dtype, device=x.device)
        pair_mask = mask[:, :, None] * mask[:, None, :]
        g = torch.where(pair_mask > 0, g, torch.zeros_like(g))
        diagonal = torch.eye(g.size(1), dtype=g.dtype, device=g.device).unsqueeze(0)
        g = torch.where(diagonal > 0, torch.ones_like(g), g)

    denom = torch.einsum("bk,bki->bi", x_clean, g).clamp_min(1e-12)
    local = torch.einsum("bj,bji,bji->bi", x_clean, tau, g) / denom
    excess = torch.sum(x_clean * local, dim=-1)
    return torch.nan_to_num(excess, nan=0.0, posinf=50.0, neginf=-50.0)


def nrtl_mixing_gibbs_over_rt(
    x: torch.Tensor,
    tau: torch.Tensor,
    alpha: torch.Tensor,
    component_mask: torch.Tensor | None = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    x_clean = clean_composition(x, component_mask)
    if component_mask is not None:
        mask = component_mask.to(dtype=x_clean.dtype, device=x_clean.device)
    else:
        mask = torch.ones_like(x_clean)
    ideal = torch.sum(
        torch.where(mask > 0, x_clean * torch.log(x_clean.clamp_min(eps)), torch.zeros_like(x_clean)),
        dim=-1,
    )
    return ideal + nrtl_excess_gibbs_over_rt(x_clean, tau, alpha, component_mask)


def _discomax_candidate_block(
    left_coordinate: torch.Tensor,
    right_coordinate: torch.Tensor,
    left_gibbs: torch.Tensor,
    right_gibbs: torch.Tensor,
    tie_break: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return lever-rule energy and phase weights for one feasible candidate block."""

    denominator = right_coordinate - left_coordinate
    same_state = denominator.abs() <= 1e-14
    denominator_safe = torch.where(
        same_state,
        torch.ones_like(denominator),
        denominator,
    )
    left_weight = right_coordinate / denominator_safe
    right_weight = -left_coordinate / denominator_safe
    left_weight = torch.where(same_state, torch.full_like(left_weight, 0.5), left_weight)
    right_weight = torch.where(same_state, torch.full_like(right_weight, 0.5), right_weight)
    energy = left_weight * left_gibbs + right_weight * right_gibbs
    energy = energy - same_state.to(dtype=energy.dtype) * float(tie_break)
    return energy, left_weight, right_weight


class _DISCOMAXStraightThrough1D(torch.autograd.Function):
    """Memory-bounded DISCOMAX enumeration on a 1D binary composition grid.

    Returns the hard grid minimizer in the forward pass and recomputes the
    masked softmax blockwise in the backward pass for the straight-through
    gradient without storing the full quadratic candidate graph.
    """

    @staticmethod
    def forward(
        ctx,
        coordinate_grid: torch.Tensor,
        gibbs_grid: torch.Tensor,
        temperature: float,
        tie_break: float,
        candidate_chunk_size: int,
    ) -> tuple[torch.Tensor, ...]:
        solver_coordinate = coordinate_grid.detach().to(dtype=torch.float64)
        solver_gibbs = gibbs_grid.detach().to(dtype=torch.float64)
        batch_size, grid_width = solver_coordinate.shape
        hard_left = torch.zeros(batch_size, dtype=torch.float64, device=gibbs_grid.device)
        hard_right = torch.zeros_like(hard_left)
        hard_energy = torch.full_like(hard_left, float("inf"))
        running_max = torch.full_like(hard_left, float("-inf"))
        running_sum = torch.zeros_like(hard_left)
        running_left = torch.zeros_like(hard_left)
        running_right = torch.zeros_like(hard_left)
        candidate_count = (
            (solver_coordinate <= 0.0).sum(dim=1)
            * (solver_coordinate >= 0.0).sum(dim=1)
        )
        block_width = max(1, int(candidate_chunk_size))
        soft_temperature = float(temperature)
        right_coordinate = solver_coordinate[:, None, :]
        right_gibbs = solver_gibbs[:, None, :]

        for start in range(0, int(grid_width), block_width):
            stop = min(start + block_width, int(grid_width))
            left_coordinate = solver_coordinate[:, start:stop, None]
            left_gibbs = solver_gibbs[:, start:stop, None]
            valid = (left_coordinate <= 0.0) & (right_coordinate >= 0.0)
            energy, _, _ = _discomax_candidate_block(
                left_coordinate,
                right_coordinate,
                left_gibbs,
                right_gibbs,
                tie_break,
            )
            masked_energy = torch.where(
                valid,
                energy,
                torch.full_like(energy, float("inf")),
            )
            block_best, flat_index = torch.min(
                masked_energy.reshape(batch_size, -1),
                dim=1,
            )
            local_left = torch.div(flat_index, grid_width, rounding_mode="floor")
            local_right = flat_index.remainder(grid_width)
            block_left = torch.gather(
                solver_coordinate[:, start:stop],
                1,
                local_left[:, None],
            ).squeeze(1)
            block_right = torch.gather(
                solver_coordinate,
                1,
                local_right[:, None],
            ).squeeze(1)
            improved = block_best < hard_energy
            hard_energy = torch.where(improved, block_best, hard_energy)
            hard_left = torch.where(improved, block_left, hard_left)
            hard_right = torch.where(improved, block_right, hard_right)

            logits = torch.where(
                valid,
                -energy / soft_temperature,
                torch.full_like(energy, float("-inf")),
            )
            block_max = torch.amax(logits, dim=(1, 2))
            new_max = torch.maximum(running_max, block_max)
            old_scale = torch.exp(running_max - new_max)
            block_weights = torch.exp(logits - new_max[:, None, None])
            running_sum = running_sum * old_scale + block_weights.sum(dim=(1, 2))
            running_left = (
                running_left * old_scale
                + (block_weights * left_coordinate).sum(dim=(1, 2))
            )
            running_right = (
                running_right * old_scale
                + (block_weights * right_coordinate).sum(dim=(1, 2))
            )
            running_max = new_max

        soft_left = running_left / running_sum
        soft_right = running_right / running_sum
        log_normalizer = running_max + torch.log(running_sum)

        ctx.save_for_backward(
            solver_coordinate,
            solver_gibbs,
            soft_left,
            soft_right,
            log_normalizer,
        )
        ctx.temperature = soft_temperature
        ctx.tie_break = float(tie_break)
        ctx.candidate_chunk_size = block_width
        ctx.gibbs_dtype = gibbs_grid.dtype
        outputs = (
            hard_left.to(dtype=gibbs_grid.dtype),
            hard_right.to(dtype=gibbs_grid.dtype),
            hard_energy.to(dtype=gibbs_grid.dtype),
            soft_left.to(dtype=gibbs_grid.dtype),
            soft_right.to(dtype=gibbs_grid.dtype),
            candidate_count,
        )
        ctx.mark_non_differentiable(*outputs[2:])
        return outputs

    @staticmethod
    def backward(ctx, grad_left, grad_right, *_):
        coordinate_grid, gibbs_grid, soft_left, soft_right, log_normalizer = ctx.saved_tensors
        grad_gibbs = torch.zeros_like(gibbs_grid)
        if grad_left is None and grad_right is None:
            return None, grad_gibbs.to(dtype=ctx.gibbs_dtype), None, None, None
        resolved_grad_left = (
            torch.zeros(coordinate_grid.shape[0], device=coordinate_grid.device, dtype=torch.float64)
            if grad_left is None
            else grad_left.to(dtype=torch.float64)
        )
        resolved_grad_right = (
            torch.zeros_like(resolved_grad_left)
            if grad_right is None
            else grad_right.to(dtype=torch.float64)
        )
        block_width = int(ctx.candidate_chunk_size)
        batch_size, grid_width = coordinate_grid.shape
        right_coordinate = coordinate_grid[:, None, :]
        right_gibbs = gibbs_grid[:, None, :]
        for start in range(0, int(grid_width), block_width):
            stop = min(start + block_width, int(grid_width))
            left_coordinate = coordinate_grid[:, start:stop, None]
            left_gibbs = gibbs_grid[:, start:stop, None]
            valid = (left_coordinate <= 0.0) & (right_coordinate >= 0.0)
            energy, left_weight, right_weight = _discomax_candidate_block(
                left_coordinate,
                right_coordinate,
                left_gibbs,
                right_gibbs,
                ctx.tie_break,
            )
            probability = torch.where(
                valid,
                torch.exp(
                    -energy / ctx.temperature - log_normalizer[:, None, None]
                ),
                torch.zeros_like(energy),
            )
            endpoint_sensitivity = (
                resolved_grad_left[:, None, None]
                * (left_coordinate - soft_left[:, None, None])
                + resolved_grad_right[:, None, None]
                * (right_coordinate - soft_right[:, None, None])
            )
            energy_gradient = -probability * endpoint_sensitivity / ctx.temperature
            grad_gibbs[:, start:stop] = (
                grad_gibbs[:, start:stop]
                + (energy_gradient * left_weight).sum(dim=2)
            )
            grad_gibbs = grad_gibbs + (energy_gradient * right_weight).sum(dim=1)

        return None, grad_gibbs.to(dtype=ctx.gibbs_dtype), None, None, None


def _ternary_simplex_lattice(
    subdivisions: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return all barycentric lattice points on the ternary composition simplex."""

    rows = [
        (first, second, int(subdivisions) - first - second)
        for first in range(int(subdivisions) + 1)
        for second in range(int(subdivisions) - first + 1)
    ]
    return torch.tensor(rows, device=device, dtype=dtype) / float(subdivisions)


def _pad_ternary_lattice(
    lattice: torch.Tensor,
    component_mask: torch.Tensor,
) -> torch.Tensor:
    """Map canonical ternary barycentric coordinates to each row's active slots."""

    batch_size = int(component_mask.shape[0])
    active = torch.argsort(~component_mask, dim=-1)[:, :lattice.shape[1]]
    padded = torch.zeros(
        (batch_size, lattice.shape[0], component_mask.shape[1]),
        device=lattice.device,
        dtype=lattice.dtype,
    )
    return padded.scatter(
        2,
        active[:, None, :].expand(-1, lattice.shape[0], -1),
        lattice[None, :, :].expand(batch_size, -1, -1),
    )


def _ternary_discomax_energy_block(
    feed_z: torch.Tensor,
    phase1_x: torch.Tensor,
    phase_fraction: torch.Tensor,
    tau: torch.Tensor,
    alpha: torch.Tensor,
    component_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate a block of material-balanced two-phase candidates.

    ``phase1_x`` has shape ``[B, K, C]`` and ``phase_fraction`` has shape ``[F]``;
    phase 2 is obtained analytically from the lever rule.
    """

    batch_size, block_width, component_count = phase1_x.shape
    fraction_count = int(phase_fraction.numel())
    beta = phase_fraction.view(1, 1, fraction_count, 1)
    phase2_x = (
        feed_z[:, None, None, :] - beta * phase1_x[:, :, None, :]
    ) / (1.0 - beta)
    expanded_mask = component_mask[:, None, None, :]
    feasible = torch.where(
        expanded_mask,
        (phase2_x >= -1e-10) & (phase2_x <= 1.0 + 1e-10),
        phase2_x.abs() <= 1e-10,
    ).all(dim=-1)

    phase1_mask = component_mask[:, None, :].expand(-1, block_width, -1)
    phase1_gibbs = nrtl_mixing_gibbs_over_rt(
        phase1_x.reshape(-1, component_count),
        tau[:, None, :, :]
        .expand(-1, block_width, -1, -1)
        .reshape(-1, component_count, component_count),
        alpha[:, None, :, :]
        .expand(-1, block_width, -1, -1)
        .reshape(-1, component_count, component_count),
        phase1_mask.reshape(-1, component_count),
    ).reshape(batch_size, block_width)

    phase2_mask = component_mask[:, None, None, :].expand(
        -1, block_width, fraction_count, -1
    )
    phase2_gibbs = nrtl_mixing_gibbs_over_rt(
        phase2_x.reshape(-1, component_count),
        tau[:, None, None, :, :]
        .expand(-1, block_width, fraction_count, -1, -1)
        .reshape(-1, component_count, component_count),
        alpha[:, None, None, :, :]
        .expand(-1, block_width, fraction_count, -1, -1)
        .reshape(-1, component_count, component_count),
        phase2_mask.reshape(-1, component_count),
    ).reshape(batch_size, block_width, fraction_count)
    beta_scalar = phase_fraction.view(1, 1, fraction_count)
    energy = (
        beta_scalar * phase1_gibbs[:, :, None]
        + (1.0 - beta_scalar) * phase2_gibbs
    )
    return energy, feasible, phase2_x


def _ternary_discomax_point_energy(
    feed_z: torch.Tensor,
    phase1_x: torch.Tensor,
    phase_fraction: torch.Tensor,
    tau: torch.Tensor,
    alpha: torch.Tensor,
    component_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate row-specific ternary candidates used by local grid refinement."""

    batch_size, candidate_width, component_count = phase1_x.shape
    beta = phase_fraction[:, :, None]
    phase2_x = (feed_z[:, None, :] - beta * phase1_x) / (1.0 - beta)
    expanded_mask = component_mask[:, None, :]
    phase1_feasible = torch.where(
        expanded_mask,
        (phase1_x >= -1e-10) & (phase1_x <= 1.0 + 1e-10),
        phase1_x.abs() <= 1e-10,
    ).all(dim=-1)
    phase2_feasible = torch.where(
        expanded_mask,
        (phase2_x >= -1e-10) & (phase2_x <= 1.0 + 1e-10),
        phase2_x.abs() <= 1e-10,
    ).all(dim=-1)
    feasible = (
        phase1_feasible
        & phase2_feasible
        & (phase_fraction > 0.0)
        & (phase_fraction < 1.0)
    )
    flat_mask = component_mask[:, None, :].expand(-1, candidate_width, -1).reshape(
        -1, component_count
    )
    expanded_tau = tau[:, None, :, :].expand(
        -1, candidate_width, -1, -1
    ).reshape(-1, component_count, component_count)
    expanded_alpha = alpha[:, None, :, :].expand(
        -1, candidate_width, -1, -1
    ).reshape(-1, component_count, component_count)
    phase1_gibbs = nrtl_mixing_gibbs_over_rt(
        phase1_x.reshape(-1, component_count),
        expanded_tau,
        expanded_alpha,
        flat_mask,
    ).reshape(batch_size, candidate_width)
    phase2_gibbs = nrtl_mixing_gibbs_over_rt(
        phase2_x.reshape(-1, component_count),
        expanded_tau,
        expanded_alpha,
        flat_mask,
    ).reshape(batch_size, candidate_width)
    energy = phase_fraction * phase1_gibbs + (1.0 - phase_fraction) * phase2_gibbs
    return energy, feasible, phase2_x


def _merge_soft_candidate_block(
    logits: torch.Tensor,
    valid: torch.Tensor,
    phase1_x: torch.Tensor,
    phase2_x: torch.Tensor,
    running_max: torch.Tensor,
    running_sum: torch.Tensor,
    running_phase1: torch.Tensor,
    running_phase2: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Online log-sum-exp accumulation for endpoint soft expectations."""

    masked_logits = torch.where(valid, logits, torch.full_like(logits, float("-inf")))
    block_max = torch.amax(masked_logits, dim=(1, 2))
    new_max = torch.maximum(running_max, block_max)
    old_scale = torch.exp(running_max - new_max)
    weights = torch.exp(masked_logits - new_max[:, None, None])
    new_sum = running_sum * old_scale + weights.sum(dim=(1, 2))
    phase1_weights = weights.sum(dim=2)
    new_phase1 = (
        running_phase1 * old_scale[:, None]
        + (phase1_weights[:, :, None] * phase1_x).sum(dim=1)
    )
    new_phase2 = (
        running_phase2 * old_scale[:, None]
        + (weights[:, :, :, None] * phase2_x).sum(dim=(1, 2))
    )
    return new_max, new_sum, new_phase1, new_phase2


def _composition_simplex_lattice(subdivisions, dimensions, *, device, dtype):
    """Return integer simplex lattice points scaled to sum to 1."""
    if dimensions == 3:
        return _ternary_simplex_lattice(subdivisions, device=device, dtype=dtype)
    def partitions(total, width):
        if width == 1:
            yield (total,)
        else:
            for first in range(total + 1):
                for rest in partitions(total - first, width - 1):
                    yield (first, *rest)
    return torch.tensor(list(partitions(int(subdivisions), dimensions)),
                        device=device, dtype=dtype) / float(subdivisions)


def discomax_simplex_subdivisions(ternary_subdivisions, dimensions):
    """Choose simplex subdivisions for >3 components within the ternary grid-point budget."""
    from math import comb
    if dimensions == 3:
        return int(ternary_subdivisions)
    budget = comb(int(ternary_subdivisions) + 2, 2)
    subdivisions = 2
    while comb(subdivisions + dimensions, dimensions - 1) <= budget:
        subdivisions += 1
    return subdivisions


class _DISCOMAXStraightThroughTernary(torch.autograd.Function):
    """Discretized multicomponent two-phase search with a memory-bounded ST gradient.

    Forward pass enumerates the phase-1 simplex lattice and phase-fraction grid,
    followed by optional local hard refinement. Backward pass recomputes the
    coarse lattice blockwise to differentiate the soft endpoint expectation.
    """

    @staticmethod
    def forward(
        ctx,
        feed_z: torch.Tensor,
        tau: torch.Tensor,
        alpha: torch.Tensor,
        component_mask: torch.Tensor,
        simplex_subdivisions: int,
        phase_fraction_points: int,
        temperature: float,
        tie_break: float,
        candidate_chunk_size: int,
        refinement_levels: int,
    ) -> tuple[torch.Tensor, ...]:
        mask = component_mask.to(device=feed_z.device, dtype=torch.bool)
        dimensions = int(mask[0].sum())
        lattice = _composition_simplex_lattice(
            int(simplex_subdivisions),
            dimensions,
            device=feed_z.device,
            dtype=feed_z.dtype,
        )
        phase1_grid = _pad_ternary_lattice(lattice, mask)
        beta_grid = torch.arange(
            1,
            int(phase_fraction_points) + 1,
            device=feed_z.device,
            dtype=feed_z.dtype,
        ) / float(int(phase_fraction_points) + 1)
        batch_size, grid_width, component_count = phase1_grid.shape
        soft_temperature = float(temperature)
        single_energy = nrtl_mixing_gibbs_over_rt(feed_z, tau, alpha, mask) - float(tie_break)
        single_logits = -single_energy / soft_temperature

        hard_phase1 = feed_z.detach().clone()
        hard_phase2 = feed_z.detach().clone()
        hard_fraction = torch.full_like(single_energy, 0.5)
        hard_energy = single_energy.detach().clone()
        running_max = single_logits.detach().clone()
        running_sum = torch.ones_like(single_energy)
        running_phase1 = feed_z.detach().clone()
        running_phase2 = feed_z.detach().clone()
        candidate_count = torch.ones(
            batch_size,
            device=feed_z.device,
            dtype=torch.int64,
        )
        block_width = max(1, int(candidate_chunk_size))

        for start in range(0, int(grid_width), block_width):
            stop = min(start + block_width, int(grid_width))
            phase1 = phase1_grid[:, start:stop, :]
            energy, feasible, phase2 = _ternary_discomax_energy_block(
                feed_z,
                phase1,
                beta_grid,
                tau,
                alpha,
                mask,
            )
            candidate_count = candidate_count + feasible.sum(dim=(1, 2))
            masked_energy = torch.where(
                feasible,
                energy,
                torch.full_like(energy, float("inf")),
            )
            block_best, flat_index = torch.min(masked_energy.reshape(batch_size, -1), dim=1)
            phase1_index = torch.div(
                flat_index,
                int(beta_grid.numel()),
                rounding_mode="floor",
            )
            fraction_index = flat_index.remainder(int(beta_grid.numel()))
            selected_phase1 = torch.gather(
                phase1,
                1,
                phase1_index[:, None, None].expand(-1, 1, component_count),
            ).squeeze(1)
            selected_phase2 = torch.gather(
                phase2.reshape(batch_size, -1, component_count),
                1,
                flat_index[:, None, None].expand(-1, 1, component_count),
            ).squeeze(1)
            selected_fraction = beta_grid[fraction_index]
            improved = block_best < hard_energy
            hard_energy = torch.where(improved, block_best, hard_energy)
            hard_phase1 = torch.where(improved[:, None], selected_phase1, hard_phase1)
            hard_phase2 = torch.where(improved[:, None], selected_phase2, hard_phase2)
            hard_fraction = torch.where(improved, selected_fraction, hard_fraction)
            (
                running_max,
                running_sum,
                running_phase1,
                running_phase2,
            ) = _merge_soft_candidate_block(
                -energy / soft_temperature,
                feasible,
                phase1,
                phase2,
                running_max,
                running_sum,
                running_phase1,
                running_phase2,
            )

        if int(refinement_levels) > 0:
            local_axis = torch.tensor(
                [-1.0, 0.0, 1.0],
                device=feed_z.device,
                dtype=feed_z.dtype,
            )
            local_offsets = torch.cartesian_prod(*([local_axis] * dimensions))
            active = torch.argsort(~mask, dim=-1)[:, :dimensions]
            composition_step = 0.5 / float(int(simplex_subdivisions))
            fraction_step = 0.5 / float(int(phase_fraction_points) + 1)
            for _ in range(int(refinement_levels)):
                independent_delta = local_offsets[:, :dimensions-1] * composition_step
                canonical_delta = torch.cat(
                    [independent_delta, -independent_delta.sum(-1, keepdim=True)], dim=-1)
                padded_delta = torch.zeros(
                    (batch_size, local_offsets.shape[0], component_count),
                    device=feed_z.device,
                    dtype=feed_z.dtype,
                ).scatter(
                    2,
                    active[:, None, :].expand(-1, local_offsets.shape[0], -1),
                    canonical_delta[None, :, :].expand(batch_size, -1, -1),
                )
                local_phase1 = hard_phase1[:, None, :] + padded_delta
                local_fraction = (
                    hard_fraction[:, None]
                    + local_offsets[None, :, dimensions-1] * fraction_step
                )
                local_energy, local_feasible, local_phase2 = _ternary_discomax_point_energy(
                    feed_z,
                    local_phase1,
                    local_fraction,
                    tau,
                    alpha,
                    mask,
                )
                candidate_count = candidate_count + local_feasible.sum(dim=1)
                masked_local_energy = torch.where(
                    local_feasible,
                    local_energy,
                    torch.full_like(local_energy, float("inf")),
                )
                local_best, local_index = torch.min(masked_local_energy, dim=1)
                selected_phase1 = torch.gather(
                    local_phase1,
                    1,
                    local_index[:, None, None].expand(-1, 1, component_count),
                ).squeeze(1)
                selected_phase2 = torch.gather(
                    local_phase2,
                    1,
                    local_index[:, None, None].expand(-1, 1, component_count),
                ).squeeze(1)
                selected_fraction = torch.gather(
                    local_fraction,
                    1,
                    local_index[:, None],
                ).squeeze(1)
                improved = local_best < hard_energy
                hard_energy = torch.where(improved, local_best, hard_energy)
                hard_phase1 = torch.where(improved[:, None], selected_phase1, hard_phase1)
                hard_phase2 = torch.where(improved[:, None], selected_phase2, hard_phase2)
                hard_fraction = torch.where(improved, selected_fraction, hard_fraction)
                composition_step *= 0.5
                fraction_step *= 0.5

        soft_phase1 = running_phase1 / running_sum[:, None]
        soft_phase2 = running_phase2 / running_sum[:, None]
        log_normalizer = running_max + torch.log(running_sum)
        ctx.save_for_backward(feed_z, tau, alpha, mask, soft_phase1, soft_phase2, log_normalizer)
        ctx.simplex_subdivisions = int(simplex_subdivisions)
        ctx.phase_fraction_points = int(phase_fraction_points)
        ctx.temperature = soft_temperature
        ctx.tie_break = float(tie_break)
        ctx.candidate_chunk_size = block_width
        outputs = (
            hard_phase1,
            hard_phase2,
            hard_fraction,
            hard_energy,
            soft_phase1,
            soft_phase2,
            candidate_count,
        )
        ctx.mark_non_differentiable(*outputs[2:])
        return outputs

    @staticmethod
    def backward(ctx, grad_phase1, grad_phase2, *_):
        feed_z, tau, alpha, mask, soft_phase1, soft_phase2, log_normalizer = ctx.saved_tensors
        grad_tau = torch.zeros_like(tau)
        grad_alpha = torch.zeros_like(alpha)
        if grad_phase1 is None and grad_phase2 is None:
            return None, grad_tau, grad_alpha, None, None, None, None, None, None, None
        resolved_grad_phase1 = (
            torch.zeros_like(feed_z) if grad_phase1 is None else grad_phase1
        )
        resolved_grad_phase2 = (
            torch.zeros_like(feed_z) if grad_phase2 is None else grad_phase2
        )
        lattice = _composition_simplex_lattice(
            ctx.simplex_subdivisions,
            int(mask[0].sum()),
            device=feed_z.device,
            dtype=feed_z.dtype,
        )
        phase1_grid = _pad_ternary_lattice(lattice, mask)
        beta_grid = torch.arange(
            1,
            ctx.phase_fraction_points + 1,
            device=feed_z.device,
            dtype=feed_z.dtype,
        ) / float(ctx.phase_fraction_points + 1)
        grid_width = int(phase1_grid.shape[1])

        with torch.enable_grad():
            tau_variable = tau.detach().requires_grad_(True)
            alpha_variable = alpha.detach().requires_grad_(True)
            single_energy = (
                nrtl_mixing_gibbs_over_rt(feed_z, tau_variable, alpha_variable, mask)
                - ctx.tie_break
            )
            single_probability = torch.exp(
                -single_energy / ctx.temperature - log_normalizer
            )
            single_sensitivity = (
                resolved_grad_phase1 * (feed_z - soft_phase1)
                + resolved_grad_phase2 * (feed_z - soft_phase2)
            ).sum(dim=-1)
            single_energy_gradient = (
                -single_probability * single_sensitivity / ctx.temperature
            )
            single_gradients = torch.autograd.grad(
                single_energy,
                (tau_variable, alpha_variable),
                grad_outputs=single_energy_gradient,
                allow_unused=True,
            )
            if single_gradients[0] is not None:
                grad_tau = grad_tau + single_gradients[0]
            if single_gradients[1] is not None:
                grad_alpha = grad_alpha + single_gradients[1]

            for start in range(0, grid_width, ctx.candidate_chunk_size):
                stop = min(start + ctx.candidate_chunk_size, grid_width)
                phase1 = phase1_grid[:, start:stop, :]
                energy, feasible, phase2 = _ternary_discomax_energy_block(
                    feed_z,
                    phase1,
                    beta_grid,
                    tau_variable,
                    alpha_variable,
                    mask,
                )
                probability = torch.where(
                    feasible,
                    torch.exp(
                        -energy / ctx.temperature - log_normalizer[:, None, None]
                    ),
                    torch.zeros_like(energy),
                )
                endpoint_sensitivity = (
                    (
                        resolved_grad_phase1[:, None, None, :]
                        * (phase1[:, :, None, :] - soft_phase1[:, None, None, :])
                    ).sum(dim=-1)
                    + (
                        resolved_grad_phase2[:, None, None, :]
                        * (phase2 - soft_phase2[:, None, None, :])
                    ).sum(dim=-1)
                )
                energy_gradient = (
                    -probability * endpoint_sensitivity / ctx.temperature
                )
                gradients = torch.autograd.grad(
                    energy,
                    (tau_variable, alpha_variable),
                    grad_outputs=energy_gradient,
                    allow_unused=True,
                )
                if gradients[0] is not None:
                    grad_tau = grad_tau + gradients[0]
                if gradients[1] is not None:
                    grad_alpha = grad_alpha + gradients[1]

        return None, grad_tau, grad_alpha, None, None, None, None, None, None, None


def high_precision_discomax_flash(
    feed_z: torch.Tensor,
    tau: torch.Tensor,
    alpha: torch.Tensor,
    component_mask: torch.Tensor,
    *,
    grid_points: int = 2001,
    ternary_simplex_subdivisions: int = 30,
    ternary_phase_fraction_points: int = 31,
    ternary_refinement_levels: int = 6,
    temperature: float = 0.05,
    tie_break: float = 1e-6,
    candidate_chunk_size: int = 32,
) -> DiscomaxFlashResult:
    """Discretized two-phase DISCOMAX flash solver for 2-7 active components.

    Binary systems use a 1D composition grid; multicomponent systems enumerate a
    phase-1 simplex lattice and phase-fraction grid (recovering phase 2 from
    material balance) followed by optional local refinement.
    """

    if int(grid_points) < 3:
        raise ValueError("DISCOMAX grid_points must be at least 3")
    if int(ternary_simplex_subdivisions) < 2:
        raise ValueError("DISCOMAX ternary_simplex_subdivisions must be at least 2")
    if int(ternary_phase_fraction_points) < 2:
        raise ValueError("DISCOMAX ternary_phase_fraction_points must be at least 2")
    if int(ternary_refinement_levels) < 0:
        raise ValueError("DISCOMAX ternary_refinement_levels must be nonnegative")
    if float(temperature) <= 0.0:
        raise ValueError("DISCOMAX temperature must be positive")
    if int(candidate_chunk_size) <= 0:
        raise ValueError("DISCOMAX candidate_chunk_size must be a positive integer")

    mask = phase_equilibrium_component_mask(feed_z, component_mask)
    feed = clean_composition(feed_z, mask)
    active_count = mask.sum(dim=-1)
    if bool(((active_count < 2) | (active_count > 7)).any()):
        raise ValueError("DISCOMAX supports 2 to 7 nonzero feed components")

    result_indices: list[torch.Tensor] = []
    result_values: list[tuple[torch.Tensor, ...]] = []
    binary_indices = torch.nonzero(active_count == 2, as_tuple=False).squeeze(-1)
    if binary_indices.numel() > 0:
        binary_feed = feed[binary_indices]
        binary_tau = tau[binary_indices]
        binary_alpha = alpha[binary_indices]
        binary_mask = mask[binary_indices]
        active = torch.argsort(~binary_mask, dim=-1)[:, :2]
        direction = torch.zeros_like(binary_feed)
        direction = direction.scatter(
            1,
            active[:, :1],
            torch.ones_like(active[:, :1], dtype=binary_feed.dtype),
        )
        direction = direction.scatter(
            1,
            active[:, 1:2],
            -torch.ones_like(active[:, 1:2], dtype=binary_feed.dtype),
        )
        first_feed = torch.gather(binary_feed, 1, active[:, :1]).squeeze(1)
        unit_grid = torch.linspace(
            0.0,
            1.0,
            steps=int(grid_points),
            device=feed.device,
            dtype=feed.dtype,
        )
        coordinate_grid = torch.cat(
            [
                unit_grid[None, :] - first_feed[:, None],
                torch.zeros_like(first_feed[:, None]),
            ],
            dim=1,
        )
        composition_grid = (
            binary_feed[:, None, :] + coordinate_grid[:, :, None] * direction[:, None, :]
        )
        grid_width = int(coordinate_grid.shape[1])
        expanded_mask = binary_mask[:, None, :].expand_as(composition_grid)
        gibbs_grid = nrtl_mixing_gibbs_over_rt(
            composition_grid.reshape(-1, composition_grid.shape[-1]),
            binary_tau[:, None, :, :]
            .expand(-1, grid_width, -1, -1)
            .reshape(-1, tau.shape[-2], tau.shape[-1]),
            binary_alpha[:, None, :, :]
            .expand(-1, grid_width, -1, -1)
            .reshape(-1, alpha.shape[-2], alpha.shape[-1]),
            expanded_mask.reshape(-1, expanded_mask.shape[-1]),
        ).reshape(binary_feed.shape[0], grid_width)
        (
            hard_left,
            hard_right,
            hard_energy,
            soft_left,
            soft_right,
            candidate_count,
        ) = _DISCOMAXStraightThrough1D.apply(
            coordinate_grid,
            gibbs_grid,
            float(temperature),
            float(tie_break),
            int(candidate_chunk_size),
        )
        binary_phase1 = binary_feed + hard_left[:, None] * direction
        binary_phase2 = binary_feed + hard_right[:, None] * direction
        binary_soft_phase1 = binary_feed + soft_left[:, None] * direction
        binary_soft_phase2 = binary_feed + soft_right[:, None] * direction
        denominator = hard_right - hard_left
        binary_fraction = torch.where(
            denominator.abs() > 1e-14,
            hard_right / denominator,
            torch.full_like(denominator, 0.5),
        ).clamp(0.0, 1.0)
        result_indices.append(binary_indices)
        result_values.append(
            (
                binary_phase1,
                binary_phase2,
                binary_fraction,
                hard_energy,
                binary_soft_phase1,
                binary_soft_phase2,
                candidate_count,
                torch.full_like(hard_energy, 1.0 / float(int(grid_points) - 1)),
            )
        )

    for dimensions in sorted(set(active_count.tolist()) - {2}):
        ternary_indices = torch.nonzero(active_count == dimensions, as_tuple=False).squeeze(-1)
        subdivisions = discomax_simplex_subdivisions(ternary_simplex_subdivisions, dimensions)
        ternary_values = _DISCOMAXStraightThroughTernary.apply(
            feed[ternary_indices],
            tau[ternary_indices],
            alpha[ternary_indices],
            mask[ternary_indices],
            subdivisions,
            int(ternary_phase_fraction_points),
            float(temperature),
            float(tie_break),
            int(candidate_chunk_size),
            int(ternary_refinement_levels),
        )
        result_indices.append(ternary_indices)
        result_values.append(
            (
                *ternary_values,
                torch.full_like(
                    ternary_values[3],
                    1.0
                    / float(
                        subdivisions
                        * (2 ** int(ternary_refinement_levels))
                    ),
                ),
            )
        )

    combined_indices = torch.cat(result_indices, dim=0)
    restore_order = torch.argsort(combined_indices)

    def combine(position: int) -> torch.Tensor:
        return torch.cat([values[position] for values in result_values], dim=0)[restore_order]

    phase1 = combine(0)
    phase2 = combine(1)
    phase_fraction = combine(2)
    hard_energy = combine(3)
    soft_phase1 = combine(4)
    soft_phase2 = combine(5)
    candidate_count = combine(6)
    grid_spacing = combine(7)
    reconstructed = phase_fraction[:, None] * phase1 + (1.0 - phase_fraction[:, None]) * phase2
    material_residual = torch.max(torch.abs(reconstructed - feed), dim=-1).values
    equilibrium_vector = tieline_log_activity_residual(phase1, phase2, tau, alpha, mask)
    masked_equilibrium = torch.where(mask, equilibrium_vector.abs(), torch.zeros_like(equilibrium_vector))
    equilibrium_residual = torch.max(masked_equilibrium, dim=-1).values
    phase_distance = torch.linalg.vector_norm(
        torch.where(mask, phase1 - phase2, torch.zeros_like(phase1)),
        dim=-1,
    )
    minimum_fraction = torch.minimum(phase_fraction, 1.0 - phase_fraction)
    finite = (
        torch.isfinite(phase1).all(dim=-1)
        & torch.isfinite(phase2).all(dim=-1)
        & torch.isfinite(hard_energy)
        & torch.isfinite(soft_phase1).all(dim=-1)
        & torch.isfinite(soft_phase2).all(dim=-1)
    )
    globally_enumerated = finite & (material_residual <= 1e-6)
    condition = torch.ones_like(material_residual)
    validity = FlashValidity(
        valid_for_prediction=globally_enumerated,
        valid_for_implicit_gradient=globally_enumerated,
        finite=finite,
        material_balance_residual=material_residual,
        equilibrium_residual=equilibrium_residual,
        phase_distance=phase_distance,
        minimum_phase_fraction=minimum_fraction,
        jacobian_condition=condition,
    )
    residual = equilibrium_vector
    binary_global = active_count == 2
    status = FlashSolverStatus(
        finite=finite,
        fixed_iterations_completed=None,
        equilibrium_equations_valid=None,
        material_balance_valid=material_residual <= 1e-6,
        simplex_valid=finite,
        phase_fraction_valid=torch.isfinite(phase_fraction),
        phase_separation_valid=phase_distance >= 1e-4,
        local_root_valid=None,
        global_stability_valid=globally_enumerated,
        valid_for_prediction=globally_enumerated,
        valid_for_implicit_gradient=globally_enumerated,
    )
    return DiscomaxFlashResult(
        phase1_x=phase1,
        phase2_x=phase2,
        phase_fraction=phase_fraction,
        objective=hard_energy,
        residual=residual,
        iterations=1,
        converged=globally_enumerated,
        validity=validity,
        jacobian_condition=condition,
        status=status,
        soft_phase1_x=soft_phase1,
        soft_phase2_x=soft_phase2,
        candidate_count=candidate_count,
        grid_spacing=grid_spacing,
        binary_global=binary_global,
    )


def two_phase_gibbs_objective(
    phase1_x: torch.Tensor,
    phase2_x: torch.Tensor,
    phase_fraction: torch.Tensor,
    tau: torch.Tensor,
    alpha: torch.Tensor,
    component_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    beta = phase_fraction.to(device=phase1_x.device, dtype=phase1_x.dtype)
    g1 = nrtl_mixing_gibbs_over_rt(phase1_x, tau, alpha, component_mask)
    g2 = nrtl_mixing_gibbs_over_rt(phase2_x, tau, alpha, component_mask)
    return beta * g1 + (1.0 - beta) * g2


def tieline_log_activity_residual(
    phase1_x: torch.Tensor,
    phase2_x: torch.Tensor,
    tau: torch.Tensor,
    alpha: torch.Tensor,
    component_mask: torch.Tensor | None = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    phase1 = clean_composition(phase1_x, component_mask)
    phase2 = clean_composition(phase2_x, component_mask)
    ln_gamma1 = compute_nrtl_ln_gamma(phase1, tau, alpha, component_mask)
    ln_gamma2 = compute_nrtl_ln_gamma(phase2, tau, alpha, component_mask)
    log_activity1 = log_activity_from_ln_gamma(phase1, ln_gamma1, component_mask, eps=eps)
    log_activity2 = log_activity_from_ln_gamma(phase2, ln_gamma2, component_mask, eps=eps)
    return log_activity1 - log_activity2
