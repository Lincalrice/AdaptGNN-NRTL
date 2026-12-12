"""IDAC and multicomponent LLE training objectives for HANNA.

All loss terms returned by ``loss_sums`` are unnormalized sums; the training loop
divides by the effective batch size and applies the Lipschitz penalty once per update.
"""
import math

import torch
import torch.nn.functional as F

from . import hanna_flash as discomax
from Model.losses import (_phase_endpoint_observation_terms, build_tieline_observation_masks,
                    resolve_tieline_feed_from_batch)
from Model.hanna import LipschitzLinearLayer
from Model.nrtl import clean_composition
from Model.prediction_losses import endpoint_risk, native_endpoint_coordinates
from Utils.solver import _composition_simplex_lattice, phase_equilibrium_component_mask


def begin_batch(model, training):
    discomax.begin_step(model, training)


def lipschitz_product(model):
    return torch.stack([F.softplus(layer.ci) for layer in model.modules()
                        if isinstance(layer, LipschitzLinearLayer)]).prod()


def _endpoints(first, second, batch):
    mask = batch["component_mask"]
    statuses = build_tieline_observation_masks(batch)
    first, second, targets = native_endpoint_coordinates(first, second, batch)
    observations = [(targets[i-1], statuses[f"phase{i}_status"],
                     batch.get(f"phase{i}_detection_limit", torch.full_like(first, torch.nan)))
                    for i in (1, 2)]

    def assignment(predictions):
        sums = torch.zeros_like(first[:, 0])
        count = torch.zeros_like(sums)
        for pred, (target, status, limit) in zip(predictions, observations):
            errors, weights, _ = _phase_endpoint_observation_terms(
                pred, target, status, limit, mask, reported_zero_weight=1.0)
            valid_errors = torch.where(weights > 0, errors, 0.0)
            costs = F.smooth_l1_loss(valid_errors, torch.zeros_like(valid_errors),
                                     reduction="none", beta=0.35)
            sums = sums + (costs * weights).sum(dim=1)
            count = count + weights.sum(dim=1)
        if not bool(count.gt(0).all()):
            raise ValueError("LLE row has no observed endpoint components")
        return sums / count

    # Phase-permutation-invariant endpoint loss.
    return torch.minimum(assignment((first, second)), assignment((second, first)))


def _grid_and_basis(active, size, dtype):
    """Interior simplex and equal-length tangent coordinates; permuting components is immaterial."""
    divisions = 100 if size == 2 else 16
    simplex = _composition_simplex_lattice(divisions, size, device=active.device, dtype=dtype)
    simplex = simplex[(simplex > 0).all(dim=1)]
    ids = (~active).long().argsort(dim=1)[:, :size]
    axes = F.one_hot(ids, num_classes=active.shape[1]).to(dtype)
    points = torch.einsum("gn,bnc->bgc", simplex, axes)
    # Scaled Helmert contrasts. The binary column is [1,-1], so its Hessian
    # is precisely d²(g_mix/RT)/dx1². Ternary contrasts use the same scale.
    basis = [(axes[:, :i].sum(dim=1) - i * axes[:, i]) * math.sqrt(2 / (i * (i + 1)))
             for i in range(1, size)]
    return points, torch.stack(basis, dim=1)


def _minimum_curvature(surface, rows, points, basis, training):
    """Search the grid without retaining a parameter graph, then differentiate one winning mode."""
    count, grid_size = points.shape[:2]
    dimensions = basis.shape[1]
    with torch.enable_grad():
        delta = points.new_zeros((count, grid_size, dimensions), requires_grad=True)
        x = points + torch.einsum("bgd,bdc->bgc", delta, basis)
        energy = surface.total(x, rows)
        slope, = torch.autograd.grad(energy.sum(), delta, create_graph=True)
        hessian = torch.stack([torch.autograd.grad(slope[..., i].sum(), delta,
                               retain_graph=i + 1 < dimensions)[0] for i in range(dimensions)], dim=-1)
    if dimensions == 1:
        index = hessian[..., 0, 0].argmin(dim=1)
        direction = basis[:, 0]
        minimum = hessian[..., 0, 0].gather(1, index[:, None]).squeeze(1)
    else:
        eigenvalues, vectors = torch.linalg.eigh((hessian + hessian.transpose(-1, -2)) * 0.5)
        minimum, index = eigenvalues[..., 0].min(dim=1)
        mode = vectors[torch.arange(count, device=rows.device), index, :, 0]
        direction = torch.einsum("bd,bdc->bc", mode, basis)
    if not bool(torch.isfinite(minimum).all()):
        raise FloatingPointError("nonfinite minimum Gibbs curvature")
    unstable = minimum < 0
    penalties = minimum.clamp_min(0)
    positive = torch.where(minimum > 0)[0]
    if training and positive.numel():
        with torch.enable_grad():
            coord = points.new_zeros(positive.numel(), requires_grad=True)
            x = points[positive, index[positive]] + coord[:, None] * direction[positive]
            g = surface.total(x, rows[positive])
            slope, = torch.autograd.grad(g.sum(), coord, create_graph=True)
            curvature, = torch.autograd.grad(slope.sum(), coord, create_graph=True)
        penalties = penalties.index_copy(0, positive, curvature.clamp_min(0))
    return unstable, penalties


def _curvature(surface, active, dtype, training):
    sizes = active.sum(dim=1)
    if not bool(((sizes == 2) | (sizes == 3)).all()):
        raise ValueError("HANNA LLE loss supports two or three active feed components")
    unstable = torch.empty_like(sizes, dtype=torch.bool)
    penalties = torch.zeros_like(sizes, dtype=dtype)
    for size in sizes.unique().tolist():
        rows = torch.where(sizes == size)[0]
        grid, basis = _grid_and_basis(active[rows], size, dtype)
        mask, values = _minimum_curvature(surface, rows, grid, basis, training)
        unstable[rows] = mask
        penalties = penalties.index_copy(0, rows, values)
    return unstable, penalties


def loss_sums(model, batch, scaled_temperature, embeddings, recipe, training, observe=None):
    surface = discomax.HannaSurface(model, scaled_temperature, embeddings, training)
    mask = batch["component_mask"]
    zero = embeddings.new_zeros(())
    if batch["task_type"] == "activity_coefficient":
        gamma, _ = surface.gamma(clean_composition(batch["composition_x"], mask))
        pred = gamma.gather(1, batch["target_component_index"][:, None]).squeeze(1)
        target = batch["target_ln_gamma"].reshape_as(pred)
        if observe is not None:
            observe(batch, prediction=pred.detach(), target=target.detach())
        return dict(data_sum=0.5 * F.smooth_l1_loss(pred, target, reduction="sum", beta=2.0),
                    gibbs_sum=zero, idac_abs_sum=(pred - target).abs().sum().detach(), risk_sum=zero)

    if batch["task_type"] != "tieline_equilibrium":
        raise ValueError(f"unexpected HANNA task {batch['task_type']}")
    feed, _ = resolve_tieline_feed_from_batch(batch, batch["phase1_x"], batch["phase2_x"], mask,
                                              default_phase_fraction=recipe["flash_phase_fraction"])
    active = phase_equilibrium_component_mask(feed, mask)
    unstable, penalty = _curvature(surface, active, embeddings.dtype, training)
    solution = discomax.flash(clean_composition(feed, active), surface.total, recipe,
                              recipe["discomax_temperature_start"], differentiable=training)
    costs = _endpoints(solution.phase1_x, solution.phase2_x, batch)
    with torch.no_grad():
        risk = endpoint_risk(solution.phase1_x, solution.phase2_x, batch)
        if observe is not None:
            observe(batch, feed=feed, first=solution.phase1_x, second=solution.phase2_x,
                    unstable=unstable, cost=costs, weighted_loss=recipe["w_lle"] * unstable * costs)
    return dict(data_sum=recipe["w_lle"] * (unstable * costs).sum(), gibbs_sum=penalty.sum(),
                idac_abs_sum=zero, risk_sum=risk * len(feed))
