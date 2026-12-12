"""Differentiable Gibbs minimization on the HANNA excess-energy surface."""
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from Utils import solver


def normalized_weight(layer):
    weight = layer.linear.weight
    singular = layer._u.detach().clone().dot(weight @ layer._v.detach().clone())
    return weight / (singular + layer.eps) * F.softplus(layer.ci)


def begin_step(model, training):
    # Update spectral-norm buffers once per step so forward and checkpointed backward share the same surface.
    if training:
        for module in model.modules():
            if hasattr(module, '_power_iteration'):
                module._power_iteration(module.linear.weight)
    model.eval()
    model.requires_grad_(training)


class HannaSurface:
    def __init__(self, model, temperature, embedding, training=True):
        self.training = training
        theta = model.theta(embedding)
        rbf = model.rbf_similarity(theta[:, :, None], theta[:, None, :])
        self.i, self.j = torch.triu_indices(embedding.shape[1], embedding.shape[1], 1, device=embedding.device)
        first = model.alpha[0]
        weight = normalized_weight(first)
        base = F.linear(theta, weight[:, :-2], first.linear.bias)
        base = base + temperature[:, None, :] * weight[:, -1]
        # Cache component and temperature affine terms for repeated grid evaluations.
        self.q = .5 * (rbf[:, self.i] - rbf[:, self.j])
        self.base_i, self.base_j = base[:, self.i], base[:, self.j]
        self.factor = 1-rbf[:, self.i, self.j]
        self.x_weight = weight[:, -2]
        self.layers = [(normalized_weight(layer), layer.linear.bias)
                       for layer in [model.alpha[2], model.phi[0], model.phi[2]]]

    def excess(self, x, rows=None):
        q, bi, bj, factor = self.q, self.base_i, self.base_j, self.factor
        if rows is not None:
            q, bi, bj, factor = (v[rows] for v in [q, bi, bj, factor])
        shape = (x.shape[0], *([1]*(x.ndim-2)))
        xi = .5 + torch.einsum('b...n,bpn->b...p', x, q)
        bi, bj = bi.reshape(*shape, *bi.shape[1:]), bj.reshape(*shape, *bj.shape[1:])
        ai = F.silu(bi + xi[..., None]*self.x_weight)
        aj = F.silu(bj + (1-xi)[..., None]*self.x_weight)
        w, b = self.layers[0]
        value = F.silu(F.linear(ai, w, b)) + F.silu(F.linear(aj, w, b))
        w, b = self.layers[1]
        value = F.silu(F.linear(value, w, b))
        w, b = self.layers[2]
        pair = F.linear(value, w, b).squeeze(-1)
        factor = factor.reshape(*shape, factor.shape[-1])
        return (pair*x[..., self.i]*x[..., self.j]*factor).sum(-1)

    def total(self, x, rows=None):
        # Clamp infeasible trial vectors before masking so grid energies stay finite.
        clean = x.clamp_min(0)
        clean = clean/clean.sum(-1, keepdim=True).clamp_min(1e-12)
        return (clean*clean.clamp_min(1e-8).log()).sum(-1) + self.excess(clean, rows)

    def gamma(self, x):
        with torch.enable_grad():
            point = x.detach().clone().requires_grad_(True)
            ge = self.excess(point)
            derivative = torch.autograd.grad(ge.sum(), point, create_graph=self.training)[0]
            gamma = ge[:, None] + derivative - (point*derivative).sum(-1, keepdim=True)
        return gamma, ge


def _evaluate(energy, x, differentiable):
    if differentiable:
        return checkpoint(energy, x, use_reentrant=False)
    with torch.no_grad():
        return energy(x)


def _binary(feed, mask, energy, cfg, temperature, differentiable):
    active = torch.argsort(~mask, dim=-1)[:, :2]
    direction = torch.zeros_like(feed).scatter(1, active[:, :1], 1.).scatter(1, active[:, 1:2], -1.)
    first = feed.gather(1, active[:, :1]).squeeze(1)
    grid = torch.linspace(0, 1, cfg['discomax_grid_points'], device=feed.device, dtype=feed.dtype)
    coordinate = torch.cat([grid[None]-first[:, None], torch.zeros_like(first[:, None])], -1)
    x = feed[:, None] + coordinate[..., None]*direction[:, None]
    gibbs = _evaluate(energy, x, differentiable)
    left, right, hard_g, soft_left, soft_right, count = solver._DISCOMAXStraightThrough1D.apply(
        coordinate, gibbs, temperature, cfg['discomax_tie_break'], cfg['discomax_candidate_chunk_size'])
    denominator = right.detach()-left.detach()
    fraction = torch.where(denominator.abs()>1e-14, right.detach()/denominator, .5).clamp(0, 1)
    return (feed+left[:, None]*direction, feed+right[:, None]*direction, fraction,
            hard_g, feed+soft_left[:, None]*direction, feed+soft_right[:, None]*direction, count,
            torch.full_like(hard_g, 1/(cfg['discomax_grid_points']-1)))


def _multicomponent(feed, mask, energy, cfg, temperature, differentiable):
    dimensions = int(mask[0].sum())
    subdivisions = solver.discomax_simplex_subdivisions(cfg['discomax_ternary_simplex_subdivisions'], dimensions)
    lattice = solver._composition_simplex_lattice(subdivisions, dimensions, device=feed.device, dtype=feed.dtype)
    grid = solver._pad_ternary_lattice(lattice, mask)
    fractions = torch.arange(1, cfg['discomax_ternary_phase_fraction_points']+1,
                             device=feed.device, dtype=feed.dtype)/(cfg['discomax_ternary_phase_fraction_points']+1)
    b, width, n = grid.shape
    chunk = cfg['discomax_candidate_chunk_size']
    single = _evaluate(energy, feed, differentiable)-cfg['discomax_tie_break']
    energies, firsts, seconds = [single[:, None]], [feed[:, None]], [feed[:, None]]
    betas = [torch.full_like(single[:, None], .5)]
    count = torch.ones(b, device=feed.device, dtype=torch.int64)
    for start in range(0, width, chunk):
        first = grid[:, start:start+chunk]
        second = (feed[:, None, None]-fractions[None, None, :, None]*first[:, :, None])/(1-fractions[None, None, :, None])
        feasible = torch.where(mask[:, None, None], (second>=-1e-10)&(second<=1+1e-10), second.abs()<=1e-10).all(-1)
        first_g = _evaluate(energy, first, differentiable)
        second_g = _evaluate(energy, second, differentiable)
        value = fractions[None, None]*first_g[:, :, None]+(1-fractions[None, None])*second_g
        energies.append(value.masked_fill(~feasible, float('inf')).reshape(b, -1))
        firsts.append(first[:, :, None].expand_as(second).reshape(b, -1, n))
        seconds.append(second.reshape(b, -1, n))
        betas.append(fractions[None, None].expand(b, first.shape[1], -1).reshape(b, -1))
        count += feasible.sum((1, 2))
    values = torch.cat(energies, 1)
    all_first, all_second, all_beta = torch.cat(firsts, 1), torch.cat(seconds, 1), torch.cat(betas, 1)
    probability = torch.softmax(-values/temperature, -1)
    soft_first = (probability[..., None]*all_first).sum(1)
    soft_second = (probability[..., None]*all_second).sum(1)
    with torch.no_grad():
        hard_g, index = values.min(-1)
        hard_first = all_first[torch.arange(b, device=feed.device), index]
        hard_second = all_second[torch.arange(b, device=feed.device), index]
        hard_fraction = all_beta.gather(1, index[:, None]).squeeze(1)
        axis = torch.tensor([-1., 0., 1.], device=feed.device, dtype=feed.dtype)
        offsets = torch.cartesian_prod(*([axis]*dimensions))
        active = torch.argsort(~mask, dim=-1)[:, :dimensions]
        composition_step, fraction_step = .5/subdivisions, .5/(len(fractions)+1)
        for _ in range(cfg['discomax_ternary_refinement_levels']):
            independent = offsets[:, :dimensions-1]*composition_step
            delta = torch.cat([independent, -independent.sum(-1, keepdim=True)], -1)
            padded = torch.zeros((b, len(delta), n), device=feed.device, dtype=feed.dtype).scatter(
                2, active[:, None].expand(-1, len(delta), -1), delta[None].expand(b, -1, -1))
            first = hard_first[:, None]+padded
            fraction = hard_fraction[:, None]+offsets[None, :, dimensions-1]*fraction_step
            second = (feed[:, None]-fraction[..., None]*first)/(1-fraction[..., None])
            feasible = ((first>=-1e-10)&(first<=1+1e-10)&(second>=-1e-10)&(second<=1+1e-10)).all(-1)
            feasible &= (fraction>0)&(fraction<1)
            value = fraction*energy(first)+(1-fraction)*energy(second)
            local_g, local_index = value.masked_fill(~feasible, float('inf')).min(-1)
            improved = local_g<hard_g
            rows = torch.arange(b, device=feed.device)
            hard_g = torch.where(improved, local_g, hard_g)
            hard_first = torch.where(improved[:, None], first[rows, local_index], hard_first)
            hard_second = torch.where(improved[:, None], second[rows, local_index], hard_second)
            hard_fraction = torch.where(improved, fraction[rows, local_index], hard_fraction)
            count += feasible.sum(-1)
            composition_step *= .5
            fraction_step *= .5
    # Straight-through estimator: local refinement affects the forward pass only.
    first = hard_first+(soft_first-soft_first.detach())
    second = hard_second+(soft_second-soft_second.detach())
    return first, second, hard_fraction, hard_g, soft_first.detach(), soft_second.detach(), count, torch.full_like(hard_g, 1/(subdivisions*2**cfg['discomax_ternary_refinement_levels']))


def flash(feed, energy, cfg, temperature, differentiable=True):
    """Energy callback accepts composition [selected B,...,N] and row indices."""
    feed = feed/feed.sum(-1, keepdim=True)
    mask = feed>0
    active_counts = mask.sum(-1)
    if bool((active_counts<2).any()):
        raise ValueError('DISCOMAX needs at least two active feed components')
    indices, outputs = [], []
    for dimensions in active_counts.unique(sorted=True).tolist():
        rows = torch.where(active_counts==dimensions)[0]
        def local_energy(x, selected=rows):
            return energy(x, selected)
        method = _binary if dimensions==2 else _multicomponent
        outputs.append(method(feed[rows], mask[rows], local_energy, cfg, temperature, differentiable))
        indices.append(rows)
    order = torch.argsort(torch.cat(indices))
    combined = [torch.cat([part[i] for part in outputs], 0)[order] for i in range(8)]
    first, second, fraction, objective, soft_first, soft_second, count, spacing = combined
    reconstructed = fraction[:, None]*first+(1-fraction[:, None])*second
    balance = (reconstructed-feed).abs().amax(-1)
    if not bool(torch.isfinite(first).all() & torch.isfinite(second).all() & torch.isfinite(objective).all()):
        raise FloatingPointError('nonfinite DISCOMAX result')
    if not bool(balance.le(1e-6).all()):
        raise FloatingPointError(f'DISCOMAX material balance failed: {float(balance.max())}')
    return SimpleNamespace(phase1_x=first, phase2_x=second, phase_fraction=fraction,
        objective=objective, soft_phase1_x=soft_first, soft_phase2_x=soft_second,
        candidate_count=count, grid_spacing=spacing, material_balance=balance,
        phase_distance=torch.linalg.vector_norm(first-second, dim=-1))
