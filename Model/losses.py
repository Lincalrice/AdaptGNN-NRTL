"""Activity regression and observation-aware tie-line supervision."""

from typing import Any

import torch

from Data.dataset import COMPOSITION_OBSERVATION_STATUS_TO_ID
from Utils.solver import (construct_feed_from_tieline, high_precision_discomax_flash,
                          minimum_tpd_stability_loss, nrtl_mixing_gibbs_over_rt,
                          phase_equilibrium_component_mask, two_phase_gibbs_objective)
from Utils.solver_metrics import (resolve_endpoint_supervision_eligibility,
                                 resolve_label_endpoint_tpd_eligibility, resolve_tieline_flash_eligibility)


VALID_SCALAR_LOSSES = ("mse", "mae", "huber")


def resolve_tieline_feed_from_batch(
    batch: dict[str, Any],
    phase1_x: torch.Tensor,
    phase2_x: torch.Tensor,
    component_mask: torch.Tensor,
    default_phase_fraction: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Use the recorded feed when available, otherwise construct a tie-line midpoint."""

    dtype = phase1_x.dtype
    device = phase1_x.device
    default_fraction = torch.full(
        (phase1_x.shape[0],),
        float(default_phase_fraction),
        dtype=dtype,
        device=device,
    )
    batch_fraction = batch.get("feed_phase1_fraction")
    if isinstance(batch_fraction, torch.Tensor):
        batch_fraction = batch_fraction.to(device=device, dtype=dtype).reshape(-1)
        valid_fraction = torch.isfinite(batch_fraction) & (batch_fraction >= 0.0) & (
            batch_fraction <= 1.0
        )
        phase_fraction = torch.where(valid_fraction, batch_fraction, default_fraction)
    else:
        phase_fraction = default_fraction

    fallback_feed = construct_feed_from_tieline(
        phase1_x,
        phase2_x,
        phase_fraction=phase_fraction,
        component_mask=component_mask,
    )
    batch_feed = batch.get("feed_x")
    if not isinstance(batch_feed, torch.Tensor):
        return fallback_feed, phase_fraction

    batch_feed = batch_feed.to(device=device, dtype=dtype)
    mask = component_mask.to(device=device, dtype=torch.bool)
    finite = torch.isfinite(batch_feed)
    valid = torch.where(mask, finite & (batch_feed >= 0.0), torch.ones_like(mask)).all(dim=-1)
    cleaned = torch.where(mask & finite, batch_feed.clamp_min(0.0), torch.zeros_like(batch_feed))
    total = cleaned.sum(dim=-1, keepdim=True)
    valid = valid & (total.squeeze(-1) > 0.0)
    normalized = cleaned / total.clamp_min(torch.finfo(dtype).eps)
    feed_z = torch.where(valid.unsqueeze(-1), normalized, fallback_feed)
    return feed_z, phase_fraction


def compute_split_gibbs_advantage_loss(
    feed_z: torch.Tensor,
    phase1_x: torch.Tensor,
    phase2_x: torch.Tensor,
    phase1_fraction: torch.Tensor,
    tau: torch.Tensor,
    alpha: torch.Tensor,
    component_mask: torch.Tensor,
    *,
    eligible_mask: torch.Tensor | None = None,
    margin: float = 0.0,
) -> torch.Tensor:
    """Penalize labelled two-phase states that do not beat the feed Gibbs energy."""

    if float(margin) < 0.0:
        raise ValueError("split_gibbs_margin must be nonnegative")
    split_gibbs = two_phase_gibbs_objective(
        phase1_x,
        phase2_x,
        phase1_fraction,
        tau,
        alpha,
        component_mask,
    )
    single_gibbs = nrtl_mixing_gibbs_over_rt(
        feed_z,
        tau,
        alpha,
        component_mask,
    )
    violation = (split_gibbs - single_gibbs + float(margin)).clamp_min(0.0)
    if eligible_mask is None:
        return violation.mean()
    mask = eligible_mask.to(device=violation.device, dtype=torch.bool).reshape(-1)
    if not bool(mask.any()):
        return tau.sum() * 0.0
    return violation[mask].mean()


def compute_activity_mae(output: dict[str, torch.Tensor], batch: dict[str, Any]) -> torch.Tensor:
    target = batch["target_ln_gamma"].to(output["ln_gamma_pred"].device)
    mask = torch.isfinite(target)
    if not mask.any():
        return output["ln_gamma_pred"].sum() * 0.0
    return torch.mean(torch.abs(output["ln_gamma_pred"][mask] - target[mask]))


def build_tieline_observation_masks(
    batch: dict[str, Any],
    *,
    trace_threshold: float = 1e-8,
) -> dict[str, torch.Tensor]:
    component_mask = batch["component_mask"].to(dtype=torch.bool)
    phase1_x = batch["phase1_x"].to(device=component_mask.device)
    phase2_x = batch["phase2_x"].to(device=component_mask.device)

    def resolve_status(name: str, values: torch.Tensor) -> torch.Tensor:
        status = batch.get(name)
        if status is not None:
            return status.to(device=component_mask.device, dtype=torch.long)
        exact = torch.full_like(values, COMPOSITION_OBSERVATION_STATUS_TO_ID["exact_positive"], dtype=torch.long)
        zero = torch.full_like(
            values,
            COMPOSITION_OBSERVATION_STATUS_TO_ID["reported_zero_without_limit"],
            dtype=torch.long,
        )
        missing = torch.full_like(
            values,
            COMPOSITION_OBSERVATION_STATUS_TO_ID["missing_or_padding"],
            dtype=torch.long,
        )
        return torch.where(
            torch.isfinite(values),
            torch.where(values > 0.0, exact, zero),
            missing,
        )

    phase1_status = resolve_status("phase1_observation_status", phase1_x)
    phase2_status = resolve_status("phase2_observation_status", phase2_x)
    observed = (
        component_mask
        & torch.isfinite(phase1_x)
        & torch.isfinite(phase2_x)
        & phase1_status.gt(COMPOSITION_OBSERVATION_STATUS_TO_ID["missing_or_padding"])
        & phase2_status.gt(COMPOSITION_OBSERVATION_STATUS_TO_ID["missing_or_padding"])
    )
    censored_id = COMPOSITION_OBSERVATION_STATUS_TO_ID["below_detection_limit"]
    zero_id = COMPOSITION_OBSERVATION_STATUS_TO_ID["reported_zero_without_limit"]
    censored = observed & (phase1_status.eq(censored_id) | phase2_status.eq(censored_id))
    reported_zero = observed & (phase1_status.eq(zero_id) | phase2_status.eq(zero_id))
    absent_from_both_phases = observed & phase1_x.eq(0.0) & phase2_x.eq(0.0)
    trace = observed & (
        phase1_x.le(float(trace_threshold)) | phase2_x.le(float(trace_threshold))
    )
    return {
        "all_observed": observed,
        "core": observed & ~trace,
        "trace": trace,
        "censored": censored,
        "reported_zero_without_limit": reported_zero,
        "absent_from_both_phases": absent_from_both_phases,
        "phase1_status": phase1_status,
        "phase2_status": phase2_status,
    }


def reduce_weighted_error_loss(
    error: torch.Tensor,
    weights: torch.Tensor,
    *,
    loss_type: str,
    huber_delta: float,
) -> torch.Tensor:
    loss_type = loss_type.lower().strip()
    if loss_type not in VALID_SCALAR_LOSSES:
        raise ValueError(f"loss_type must be one of {list(VALID_SCALAR_LOSSES)}")
    weights = weights.to(device=error.device, dtype=error.dtype)
    valid = torch.isfinite(error) & torch.isfinite(weights) & weights.gt(0.0)
    if not valid.any():
        return error.sum() * 0.0
    selected_error = error[valid]
    selected_weights = weights[valid]
    if loss_type == "mse":
        element_loss = selected_error.square()
    elif loss_type == "mae":
        element_loss = selected_error.abs()
    else:
        delta = float(huber_delta)
        if delta <= 0:
            raise ValueError("huber_delta must be positive")
        abs_error = selected_error.abs()
        quadratic = torch.minimum(abs_error, torch.full_like(abs_error, delta))
        linear = abs_error - quadratic
        element_loss = 0.5 * quadratic.square() + delta * linear
    return torch.sum(selected_weights * element_loss) / selected_weights.sum().clamp_min(1e-12)


def compute_activity_regression_loss(
    output: dict[str, torch.Tensor],
    batch: dict[str, Any],
    *,
    loss_type: str = "mse",
    huber_delta: float = 1.0,
) -> torch.Tensor:
    prediction = output["ln_gamma_pred"]
    target = batch["target_ln_gamma"].to(
        device=prediction.device,
        dtype=prediction.dtype,
    )
    error = prediction - target
    sample_weights = batch.get("sample_weight")
    if sample_weights is None:
        weights = torch.ones_like(error)
    else:
        weights = torch.as_tensor(
            sample_weights,
            device=error.device,
            dtype=error.dtype,
        )
        if weights.shape != error.shape:
            raise ValueError(
                "Activity sample weights and target_ln_gamma must have the same shape"
            )
    return reduce_weighted_error_loss(
        error,
        weights,
        loss_type=loss_type,
        huber_delta=huber_delta,
    )


def _phase_endpoint_observation_terms(
    prediction: torch.Tensor,
    target: torch.Tensor,
    status: torch.Tensor,
    detection_limit: torch.Tensor,
    component_mask: torch.Tensor,
    *,
    reported_zero_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    exact_id = COMPOSITION_OBSERVATION_STATUS_TO_ID["exact_positive"]
    censored_id = COMPOSITION_OBSERVATION_STATUS_TO_ID["below_detection_limit"]
    zero_id = COMPOSITION_OBSERVATION_STATUS_TO_ID["reported_zero_without_limit"]
    mask = component_mask.to(device=prediction.device, dtype=torch.bool)
    target = target.to(device=prediction.device, dtype=prediction.dtype)
    status = status.to(device=prediction.device, dtype=torch.long)
    detection_limit = detection_limit.to(device=prediction.device, dtype=prediction.dtype)

    exact = mask & status.eq(exact_id) & torch.isfinite(target)
    reported_zero = mask & status.eq(zero_id) & torch.isfinite(target)
    censored_status = mask & status.eq(censored_id)
    invalid_limit = censored_status & (~torch.isfinite(detection_limit) | detection_limit.lt(0.0))
    if invalid_limit.any():
        raise ValueError("A below-detection-limit observation requires a finite, nonnegative detection limit")
    censored = censored_status & torch.isfinite(detection_limit)

    exact_error = prediction - target
    interval_error = torch.relu(prediction - detection_limit)
    error = torch.where(censored, interval_error, exact_error)
    weights = torch.zeros_like(prediction)
    weights = torch.where(exact, torch.ones_like(weights), weights)
    weights = torch.where(
        reported_zero,
        torch.full_like(weights, float(reported_zero_weight)),
        weights,
    )
    weights = torch.where(censored, torch.ones_like(weights), weights)
    return error, weights, censored


def endpoint_tpd_loss(phases, tau, alpha, component_mask, eligible, num_random, tolerance):
    losses = []
    for i, phase in enumerate(phases):
        indices = torch.where(eligible[:, i])[0]
        if indices.numel() == 0:
            continue
        ref = phase[indices]
        other = torch.where(eligible[indices, 1 - i, None], phases[1 - i][indices], ref)
        seed = {} if i == 0 else {"seed": 20260712}
        loss, _ = minimum_tpd_stability_loss(
            ref, tau[indices], alpha[indices], component_mask[indices], num_random=num_random,
            tolerance=tolerance, extra_candidates=other, **seed)
        losses.append((indices.numel(), loss))
    if not losses:
        return tau.sum() * 0.0
    return sum(n * loss for n, loss in losses) / sum(n for n, _ in losses)


def compute_joint_loss_report(output, batch, *, tpd_num_random, tpd_tolerance, flash):
    from Model.prediction_losses import compute_prediction_loss_report

    report = {"metrics": {}}
    if batch["task_type"] == "activity_coefficient":
        return compute_prediction_loss_report(output, batch, report)

    tau = output["tau"]
    alpha = output["alpha"].to(tau)
    mask = batch["component_mask"].to(tau.device)
    phases = [batch[f"phase{i}_x"].to(tau) for i in (1, 2)]
    feed, fraction = resolve_tieline_feed_from_batch(batch, *phases, mask)
    active = phase_equilibrium_component_mask(feed, mask)
    endpoints = resolve_label_endpoint_tpd_eligibility(batch, phase1_x=phases[0], phase2_x=phases[1])
    flash_eligible = resolve_tieline_flash_eligibility(batch, feed_x=feed, phase1_x=phases[0], phase2_x=phases[1])
    supervised = resolve_endpoint_supervision_eligibility(batch, flash_eligibility=flash_eligible)
    split = compute_split_gibbs_advantage_loss(feed, *phases, fraction, tau, alpha, active,
                                               eligible_mask=supervised.eligible_mask)
    tpd = endpoint_tpd_loss(phases, tau, alpha, active, endpoints.eligible_mask, tpd_num_random, tpd_tolerance)
    indices = torch.where(flash_eligible.eligible_mask)[0]
    if indices.numel() == 0:
        raise ValueError("Joint training requires an eligible feed and a pair of observed endpoints.")
    tau_sel, alpha_sel, active_sel = tau[indices], alpha[indices], active[indices]
    solution = high_precision_discomax_flash(feed[indices], tau_sel, alpha_sel, active_sel, **flash)
    fields = ("component_mask", "phase1_x", "phase2_x", "endpoint_mass_basis", "endpoint_molar_masses",
              "phase1_native", "phase2_native", "phase1_observation_status", "phase2_observation_status",
              "phase1_detection_limit", "phase2_detection_limit")
    observed = {name: batch[name][indices] for name in fields if name in batch}
    report["_prediction_state"] = dict(solution=solution, mask=active_sel, tau=tau_sel, alpha=alpha_sel,
                                       observed=observed, tpd=tpd, split=split)
    return compute_prediction_loss_report(output, batch, report)
