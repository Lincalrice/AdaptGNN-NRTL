"""Prediction-oriented loss terms for IDAC and two-phase LLE training."""
from __future__ import annotations

import torch
import torch.nn.functional as F

ENDPOINT_SCALE = 0.05
ACTIVITY_SCALE = 0.10
CHEMICAL_POTENTIAL_SCALE = 0.10
ENERGY_SCALE = 0.005  # ENDPOINT_SCALE * CHEMICAL_POTENTIAL_SCALE (in g/RT units)
PHYSICS_GRADIENT_BUDGET = 0.5


def native_endpoint_coordinates(pred1, pred2, batch):
    """Return predictions and labels in each observation's reported basis."""
    device = pred1.device
    mask = batch["component_mask"].to(device=device, dtype=torch.bool)
    targets = [batch[f"phase{i}_x"].to(pred1) for i in [1, 2]]
    mass_rows = batch.get("endpoint_mass_basis")
    if mass_rows is not None and bool(mass_rows.any()):
        mass_rows = mass_rows.to(device=device, dtype=torch.bool)[:, None]
        masses = batch["endpoint_molar_masses"].to(pred1)

        def native(x):
            weighted = torch.where(mask, x * masses, torch.zeros_like(x))
            return torch.where(mass_rows, weighted / weighted.sum(-1, keepdim=True).clamp_min(1e-30), x)

        pred1, pred2 = native(pred1), native(pred2)
        targets = [torch.where(mass_rows, batch[f"phase{i}_native"].to(pred1), target)
                   for i, target in zip([1, 2], targets)]
    return pred1, pred2, targets


def endpoint_risk(pred1, pred2, batch):
    from Model.losses import build_tieline_observation_masks, _phase_endpoint_observation_terms
    masks = build_tieline_observation_masks(batch)
    pred1, pred2, targets = native_endpoint_coordinates(pred1, pred2, batch)
    device = pred1.device
    mask = batch["component_mask"].to(device=device, dtype=torch.bool)
    statuses = [masks[f"phase{i}_status"].to(device) for i in [1, 2]]
    limits = [batch.get(f"phase{i}_detection_limit", torch.full_like(pred1, float("nan"))).to(pred1)
              for i in [1, 2]]

    def assignment(p1, p2):
        errors, weights = [], []
        for p, target, status, limit in zip([p1, p2], targets, statuses, limits):
            e, w, _ = _phase_endpoint_observation_terms(
                p, target, status, limit, mask, reported_zero_weight=1.0,
            )
            errors.append(torch.where(w > 0, e, torch.zeros_like(e)))
            weights.append(w)
        e, w = torch.cat(errors, -1), torch.cat(weights, -1)
        core = (torch.cat(targets, -1) > 1e-8) & (w > 0)
        core_count = core.sum(-1)
        core_mae = (e.abs() * core).sum(-1) / core_count.clamp_min(1)
        mse = (w * e.square()).sum(-1) / w.sum(-1).clamp_min(1)
        rmsd = torch.sqrt(mse + 1e-12) - 1e-6
        value = torch.where(core_count > 0, 0.5 * (core_mae + rmsd), rmsd)
        return value, core_mae, rmsd, w.sum(-1) > 0

    direct, swapped = assignment(pred1, pred2), assignment(pred2, pred1)
    use_swapped = swapped[0] < direct[0]
    value = torch.where(use_swapped, swapped[0], direct[0])
    valid = direct[3]
    if not bool(valid.any()):
        raise ValueError("prediction loss requires at least one observed endpoint component")
    if not bool(torch.isfinite(value[valid]).all()):
        raise FloatingPointError("nonfinite predicted endpoint error")
    return value[valid].mean() / ENDPOINT_SCALE


def robust_mean(residual, mask, scale):
    selected = residual[mask]
    if selected.numel() == 0:
        return residual.sum() * 0
    if not bool(torch.isfinite(selected).all()):
        raise FloatingPointError("nonfinite physical residual")
    return F.smooth_l1_loss(selected / scale, torch.zeros_like(selected), beta=1.0)


def scaled_tpd_rms(mean_squared_violation):
    return (torch.sqrt(mean_squared_violation + 1e-12) - 1e-6) / ENERGY_SCALE


def compute_prediction_loss_report(output, batch, report):
    from Model.losses import compute_activity_regression_loss, build_tieline_observation_masks
    from Utils.solver import tieline_log_activity_residual

    report["loss_terms"] = {}
    if batch["task_type"] == "activity_coefficient":
        raw = compute_activity_regression_loss(output, batch, loss_type="mae")
        primary = raw / ACTIVITY_SCALE
        report["metrics"]["activity_loss"] = raw.detach()
        auxiliary = primary * 0
    else:
        if "_prediction_state" not in report:
            raise ValueError("prediction loss requires eligible observed LLE endpoints and a feed")
        state = report.pop("_prediction_state")
        solution, selected, tau, alpha, observed = (state[k] for k in
            ["solution", "mask", "tau", "alpha", "observed"])
        if not bool(solution.validity.finite.all()):
            raise FloatingPointError("nonfinite flash solution")
        endpoint = endpoint_risk(solution.phase1_x, solution.phase2_x, observed)
        observation_masks = build_tieline_observation_masks(observed)
        label_residual = tieline_log_activity_residual(
            observed["phase1_x"], observed["phase2_x"], tau, alpha, selected,
        )
        exact_positive_pair = (selected & (observed["phase1_x"] > 0)
                               & (observed["phase2_x"] > 0)
                               & observation_masks["all_observed"].to(selected.device)
                               & ~observation_masks["censored"].to(selected.device))
        label = robust_mean(label_residual, exact_positive_pair, CHEMICAL_POTENTIAL_SCALE)
        predicted_residual = tieline_log_activity_residual(
            solution.phase1_x.detach(), solution.phase2_x.detach(), tau, alpha, selected,
        )
        interior = selected & (solution.phase1_x.detach() > 1e-8) & (solution.phase2_x.detach() > 1e-8)
        equilibrium = robust_mean(predicted_residual, interior, CHEMICAL_POTENTIAL_SCALE)
        tpd = scaled_tpd_rms(state["tpd"])
        split = state["split"] / ENERGY_SCALE
        primary = endpoint + split
        auxiliary = (label + equilibrium + tpd) / 3
        report["loss_terms"]["prediction_endpoint"] = endpoint
        report["loss_terms"]["prediction_phase_support"] = split
        report["metrics"].update({
            "prediction_endpoint_risk": endpoint.detach(),
            "prediction_phase_support": split.detach(),
            "prediction_label_constraint": label.detach(),
            "prediction_equilibrium_constraint": equilibrium.detach(),
            "prediction_tpd_constraint": tpd.detach(),
            "prediction_split_constraint": split.detach(),
        })
        report["loss_terms"]["prediction_physics"] = auxiliary
    report["loss_terms"]["prediction_data"] = primary
    report["prediction_primary"] = primary
    report["prediction_auxiliary"] = auxiliary
    report["loss"] = primary
    report["metrics"]["prediction_risk"] = primary.detach()
    report["metrics"]["prediction_physics_penalty"] = auxiliary.detach()
    return report


def apply_physics_gradient_budget(report, model):
    """Scale auxiliary physics loss so its parameter gradient norm stays within budget."""
    if "prediction_primary" not in report:
        return
    primary, auxiliary = report["prediction_primary"], report["prediction_auxiliary"]
    if not auxiliary.requires_grad or float(auxiliary.detach()) == 0:
        report["loss"] = primary
        return
    parameters = [p for p in model.parameters() if p.requires_grad]
    norms = []
    for value in [primary, auxiliary]:
        grads = torch.autograd.grad(value, parameters, retain_graph=True, allow_unused=True)
        norm2 = sum((g.detach().double().square().sum() for g in grads if g is not None),
                    primary.new_zeros((), dtype=torch.float64))
        norms.append(torch.sqrt(norm2))
    main_norm, physics_norm = norms
    if not bool(torch.isfinite(main_norm) & torch.isfinite(physics_norm)):
        raise FloatingPointError("nonfinite prediction/constraint gradient")
    scale = torch.clamp(PHYSICS_GRADIENT_BUDGET * main_norm / physics_norm.clamp_min(1e-12), max=1).to(primary)
    report["loss"] = primary + scale * auxiliary
    if "prediction_physics" in report["loss_terms"]:
        report["loss_terms"]["prediction_physics"] = scale * auxiliary
    report["metrics"].update({
        "prediction_physics_gradient_scale": scale.detach(),
        "prediction_primary_gradient_norm": main_norm.to(primary),
        "prediction_physics_gradient_norm": physics_norm.to(primary),
        "prediction_effective_gradient_ratio": (scale.double() * physics_norm / main_norm.clamp_min(1e-12)).to(primary),
    })
