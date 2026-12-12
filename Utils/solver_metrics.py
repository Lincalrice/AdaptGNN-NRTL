"""Select observed endpoints, feeds, and components for the joint objective."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch


ELIGIBILITY_REJECTION_REASONS = (
    "invalid_composition",
    "composition_not_closed",
    "missing_temperature",
    "unsupported_component_count",
    "invalid_feed",
    "missing_endpoint_label",
    "incomplete_component_identity",
)


@dataclass(frozen=True)
class EligibilityResult:
    """A deterministic pre-solver decision with mutually exclusive main reasons."""

    expected_mask: torch.Tensor
    total_mask: torch.Tensor
    eligible_mask: torch.Tensor
    rejection_masks: dict[str, torch.Tensor]
    primary_rejection_masks: dict[str, torch.Tensor]

    def __post_init__(self) -> None:
        reference_shape = self.expected_mask.shape
        tensors = [
            self.total_mask,
            self.eligible_mask,
            *self.rejection_masks.values(),
            *self.primary_rejection_masks.values(),
        ]
        if any(tensor.shape != reference_shape for tensor in tensors):
            raise ValueError("eligibility masks must use the same shape")
        if any(tensor.dtype != torch.bool for tensor in tensors):
            raise TypeError("eligibility masks must be boolean")


def task_sample_mask(batch: dict[str, Any], expected_task: str) -> torch.Tensor:
    temperature = batch.get("temperature_K")
    component_mask = batch.get("component_mask")
    if isinstance(temperature, torch.Tensor) and temperature.ndim > 0:
        reference = temperature
    elif isinstance(component_mask, torch.Tensor) and component_mask.ndim > 0:
        reference = component_mask
    else:
        raise ValueError("batch must contain batched temperature_K or component_mask")
    batch_size = int(reference.shape[0])
    per_sample = batch.get("task_type_per_sample")
    if per_sample is not None:
        if len(per_sample) != batch_size:
            raise ValueError("task_type_per_sample length does not match batch size")
        return torch.tensor(
            [value == expected_task for value in per_sample],
            dtype=torch.bool,
            device=reference.device,
        )
    return torch.full(
        (batch_size,),
        batch.get("task_type") == expected_task,
        dtype=torch.bool,
        device=reference.device,
    )


def _primary_eligibility_result(
    expected_mask: torch.Tensor,
    total_mask: torch.Tensor,
    rejection_masks: Mapping[str, torch.Tensor],
) -> EligibilityResult:
    expected = expected_mask.to(dtype=torch.bool)
    total = total_mask.to(device=expected.device, dtype=torch.bool) & expected
    remaining = expected.clone()
    normalized: dict[str, torch.Tensor] = {}
    primary: dict[str, torch.Tensor] = {}
    for reason in ELIGIBILITY_REJECTION_REASONS:
        candidate = rejection_masks.get(reason)
        if candidate is None:
            candidate = torch.zeros_like(expected)
        candidate = candidate.to(device=expected.device, dtype=torch.bool) & expected
        normalized[reason] = candidate
        selected = remaining & candidate
        primary[reason] = selected
        remaining = remaining & ~selected
    return EligibilityResult(
        expected_mask=expected,
        total_mask=total,
        eligible_mask=remaining,
        rejection_masks=normalized,
        primary_rejection_masks=primary,
    )


def _component_mask(batch: Mapping[str, Any]) -> torch.Tensor:
    value = batch.get("component_mask")
    if not isinstance(value, torch.Tensor) or value.ndim != 2:
        raise ValueError("batch.component_mask must be a [B,C] tensor")
    return value.to(dtype=torch.bool)


def _temperature_missing(batch: Mapping[str, Any], reference: torch.Tensor) -> torch.Tensor:
    value = batch.get("temperature_K")
    if not isinstance(value, torch.Tensor) or value.ndim == 0:
        return torch.ones(reference.shape[0], dtype=torch.bool, device=reference.device)
    temperature = value.to(device=reference.device)
    return ~torch.isfinite(temperature) | temperature.le(0.0)


def _unsupported_component_count(
    component_mask: torch.Tensor,
    *,
    min_components: int,
    max_components: int | None,
) -> torch.Tensor:
    count = component_mask.sum(dim=-1)
    unsupported = count.lt(int(min_components))
    if max_components is not None:
        unsupported = unsupported | count.gt(int(max_components))
    return unsupported


def _component_identity_incomplete(
    batch: Mapping[str, Any],
    component_mask: torch.Tensor,
) -> torch.Tensor:
    names = batch.get("component_type_names")
    if not isinstance(names, (list, tuple)) or len(names) != component_mask.shape[0]:
        return torch.zeros(component_mask.shape[0], dtype=torch.bool, device=component_mask.device)
    result = []
    for row_index, row_names in enumerate(names):
        if not isinstance(row_names, (list, tuple)):
            result.append(True)
            continue
        missing = False
        for component_index, active in enumerate(component_mask[row_index].tolist()):
            if not active:
                continue
            name = row_names[component_index] if component_index < len(row_names) else None
            normalized = "" if name is None else str(name).strip().lower()
            if normalized in {"", "padding", "unknown", "none", "null", "nan"}:
                missing = True
                break
        result.append(missing)
    return torch.tensor(result, dtype=torch.bool, device=component_mask.device)


def _composition_checks(
    composition: torch.Tensor | None,
    component_mask: torch.Tensor,
    *,
    closure_tolerance: float,
    negative_tolerance: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    leading_shape = component_mask.shape[:-1]
    if composition is None:
        missing = torch.ones(leading_shape, dtype=torch.bool, device=component_mask.device)
        return ~missing, torch.zeros_like(missing), torch.zeros_like(missing)
    values = composition.to(device=component_mask.device)
    if values.shape != component_mask.shape:
        raise ValueError(
            f"composition shape {tuple(values.shape)} does not match mask {tuple(component_mask.shape)}"
        )
    finite_active = torch.isfinite(values) | ~component_mask
    present = (torch.isfinite(values) & component_mask).any(dim=-1)
    invalid = present & (
        (~finite_active).any(dim=-1)
        | (
            torch.where(component_mask, values, torch.zeros_like(values))
            < -float(negative_tolerance)
        ).any(dim=-1)
    )
    safe = torch.where(component_mask & torch.isfinite(values), values, torch.zeros_like(values))
    not_closed = present & ~invalid & safe.sum(dim=-1).sub(1.0).abs().gt(
        float(closure_tolerance)
    )
    return present, invalid, not_closed


def _feed_off_tieline(
    batch: Mapping[str, Any],
    reference: torch.Tensor,
    *,
    residual_tolerance: float,
) -> torch.Tensor:
    invalid = torch.zeros(reference.shape[0], dtype=torch.bool, device=reference.device)
    on_tieline = batch.get("feed_on_tieline")
    if isinstance(on_tieline, torch.Tensor) and on_tieline.ndim > 0:
        invalid = invalid | ~on_tieline.to(device=reference.device, dtype=torch.bool)
    residual = batch.get("feed_tieline_residual")
    if isinstance(residual, torch.Tensor) and residual.ndim > 0:
        residual = residual.to(device=reference.device)
        invalid = invalid | ~torch.isfinite(residual) | residual.gt(float(residual_tolerance))
    return invalid


def _observation_available(
    batch: Mapping[str, Any],
    component_mask: torch.Tensor,
) -> torch.Tensor:
    observed_per_phase = []
    for phase_name in ("phase1", "phase2"):
        status = batch.get(f"{phase_name}_observation_status")
        values = batch.get(f"{phase_name}_x")
        if isinstance(status, torch.Tensor):
            observed = status.to(device=component_mask.device).gt(0) & component_mask
        elif isinstance(values, torch.Tensor):
            observed = torch.isfinite(values.to(device=component_mask.device)) & component_mask
        else:
            observed = torch.zeros_like(component_mask)
        observed_per_phase.append(observed.any(dim=-1))
    return observed_per_phase[0] | observed_per_phase[1]


def resolve_label_endpoint_tpd_eligibility(
    batch: Mapping[str, Any],
    *,
    phase1_x: torch.Tensor | None = None,
    phase2_x: torch.Tensor | None = None,
    closure_tolerance: float = 1e-6,
    negative_tolerance: float = 1e-10,
    min_components: int = 2,
    max_components: int | None = None,
) -> EligibilityResult:
    component_mask = _component_mask(batch)
    task_mask = task_sample_mask(dict(batch), "tieline_equilibrium")
    endpoint_checks: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for override, name in ((phase1_x, "phase1_x"), (phase2_x, "phase2_x")):
        value = override if override is not None else batch.get(name)
        endpoint_checks.append(
            _composition_checks(
                value if isinstance(value, torch.Tensor) else None,
                component_mask,
                closure_tolerance=closure_tolerance,
                negative_tolerance=negative_tolerance,
            )
        )
    present = torch.stack([checks[0] for checks in endpoint_checks], dim=1)
    invalid = torch.stack([checks[1] for checks in endpoint_checks], dim=1)
    not_closed = torch.stack([checks[2] for checks in endpoint_checks], dim=1)
    expected = task_mask[:, None].expand(-1, 2)
    temperature_missing = _temperature_missing(batch, component_mask)[:, None].expand_as(expected)
    unsupported = _unsupported_component_count(
        component_mask,
        min_components=min_components,
        max_components=max_components,
    )[:, None].expand_as(expected)
    incomplete_identity = _component_identity_incomplete(
        batch,
        component_mask,
    )[:, None].expand_as(expected)
    return _primary_eligibility_result(
        expected,
        present,
        {
            "missing_endpoint_label": ~present,
            "missing_temperature": temperature_missing,
            "unsupported_component_count": unsupported,
            "incomplete_component_identity": incomplete_identity,
            "invalid_composition": invalid,
            "composition_not_closed": not_closed,
        },
    )


def resolve_tieline_flash_eligibility(
    batch: Mapping[str, Any],
    *,
    feed_x: torch.Tensor | None = None,
    phase1_x: torch.Tensor | None = None,
    phase2_x: torch.Tensor | None = None,
    closure_tolerance: float = 1e-6,
    feed_tieline_tolerance: float = 1e-6,
    negative_tolerance: float = 1e-10,
    min_components: int = 2,
    max_components: int | None = None,
) -> EligibilityResult:
    component_mask = _component_mask(batch)
    task_mask = task_sample_mask(dict(batch), "tieline_equilibrium")
    endpoint_result = resolve_label_endpoint_tpd_eligibility(
        batch,
        phase1_x=phase1_x,
        phase2_x=phase2_x,
        closure_tolerance=closure_tolerance,
        negative_tolerance=negative_tolerance,
        min_components=min_components,
        max_components=max_components,
    )
    endpoint_present = endpoint_result.total_mask.all(dim=1)
    endpoint_invalid = endpoint_result.rejection_masks["invalid_composition"].any(dim=1)
    endpoint_not_closed = endpoint_result.rejection_masks["composition_not_closed"].any(dim=1)
    feed_value = feed_x if feed_x is not None else batch.get("feed_x")
    feed_tensor = feed_value if isinstance(feed_value, torch.Tensor) else None
    feed_present, feed_invalid, feed_not_closed = _composition_checks(
        feed_tensor,
        component_mask,
        closure_tolerance=closure_tolerance,
        negative_tolerance=negative_tolerance,
    )
    return _primary_eligibility_result(
        task_mask,
        task_mask,
        {
            "missing_endpoint_label": ~endpoint_present,
            "missing_temperature": _temperature_missing(batch, component_mask),
            "unsupported_component_count": _unsupported_component_count(
                component_mask,
                min_components=min_components,
                max_components=max_components,
            ),
            "incomplete_component_identity": _component_identity_incomplete(
                batch,
                component_mask,
            ),
            "invalid_composition": endpoint_invalid,
            "composition_not_closed": endpoint_not_closed,
            "invalid_feed": (
                ~feed_present
                | feed_invalid
                | feed_not_closed
                | _feed_off_tieline(
                    batch,
                    component_mask,
                    residual_tolerance=feed_tieline_tolerance,
                )
            ),
        },
    )


def resolve_endpoint_supervision_eligibility(
    batch: Mapping[str, Any],
    *,
    flash_eligibility: EligibilityResult | None = None,
    **flash_kwargs: Any,
) -> EligibilityResult:
    component_mask = _component_mask(batch)
    flash = flash_eligibility or resolve_tieline_flash_eligibility(
        batch,
        **flash_kwargs,
    )
    observed = _observation_available(batch, component_mask)
    rejection_masks = {
        reason: mask.clone()
        for reason, mask in flash.rejection_masks.items()
    }
    rejection_masks["missing_endpoint_label"] = (
        rejection_masks["missing_endpoint_label"] | ~observed
    )
    return _primary_eligibility_result(
        flash.expected_mask,
        flash.total_mask,
        rejection_masks,
    )
