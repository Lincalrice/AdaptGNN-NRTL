from __future__ import annotations
from dataclasses import dataclass, field
from collections.abc import Iterable, Sequence
from typing import Any
import math
import torch
def _positive_width(width: Any) -> int:
    if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
        raise ValueError(f"width must be a positive integer, got {width!r}")
    return width


def _values_and_mask(
    values: Any,
    mask: Any,
    *,
    width: int,
    context: str,
    require_floating: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(values, torch.Tensor):
        try:
            values = torch.as_tensor(values)
        except (TypeError, ValueError, RuntimeError) as exc:
            raise ValueError(f"{context} values must be tensor-like") from exc
    if not isinstance(mask, torch.Tensor):
        try:
            mask = torch.as_tensor(mask)
        except (TypeError, ValueError, RuntimeError) as exc:
            raise ValueError(f"{context} mask must be tensor-like") from exc
    if values.ndim < 1 or values.shape[-1] != width:
        raise ValueError(
            f"{context} values last dimension must be {width}, got {tuple(values.shape)}"
        )
    if tuple(mask.shape) != tuple(values.shape):
        raise ValueError(
            f"{context} values and mask must have the same shape, got "
            f"{tuple(values.shape)} and {tuple(mask.shape)}"
        )
    if mask.dtype != torch.bool:
        raise ValueError(f"{context} mask must have bool dtype, got {mask.dtype}")
    if values.is_complex() or values.dtype == torch.bool:
        raise ValueError(f"{context} values must be real numeric tensors")
    if require_floating and not torch.is_floating_point(values):
        raise ValueError(f"{context} values must have a floating dtype, got {values.dtype}")
    return values, mask
@dataclass(frozen=True, eq=False, init=False)
class RobustMaskedScaler:
    _center: torch.Tensor = field(repr=False)
    _scale: torch.Tensor = field(repr=False)
    clip: float = 5.0

    def __init__(
        self,
        center: torch.Tensor | Sequence[float],
        scale: torch.Tensor | Sequence[float],
        clip: float = 5.0,
    ) -> None:
        object.__setattr__(self, "_center", center)
        object.__setattr__(self, "_scale", scale)
        object.__setattr__(self, "clip", clip)
        self.__post_init__()

    def __post_init__(self) -> None:
        try:
            center = torch.as_tensor(self._center).detach().to(device="cpu", dtype=torch.float32).clone()
            scale = torch.as_tensor(self._scale).detach().to(device="cpu", dtype=torch.float32).clone()
        except (TypeError, ValueError, RuntimeError) as exc:
            raise ValueError("center and scale must be real one-dimensional tensors") from exc
        if center.ndim != 1 or center.numel() == 0:
            raise ValueError(f"center must be a non-empty one-dimensional tensor, got {tuple(center.shape)}")
        if scale.ndim != 1 or tuple(scale.shape) != tuple(center.shape):
            raise ValueError(
                f"center and scale must have matching one-dimensional shapes, got "
                f"{tuple(center.shape)} and {tuple(scale.shape)}"
            )
        if not torch.isfinite(center).all():
            raise ValueError("center must contain only finite values")
        if not torch.isfinite(scale).all() or not torch.all(scale > 0):
            raise ValueError("scale must contain only finite values greater than zero")
        if isinstance(self.clip, bool):
            raise ValueError("clip must be a finite number greater than zero")
        try:
            clip = float(self.clip)
        except (TypeError, ValueError) as exc:
            raise ValueError("clip must be a finite number greater than zero") from exc
        if not math.isfinite(clip) or clip <= 0:
            raise ValueError("clip must be a finite number greater than zero")
        object.__setattr__(self, "_center", center.contiguous())
        object.__setattr__(self, "_scale", scale.contiguous())
        object.__setattr__(self, "clip", clip)

    @property
    def center(self) -> torch.Tensor:
        return self._center.clone()

    @property
    def scale(self) -> torch.Tensor:
        return self._scale.clone()

    @property
    def width(self) -> int:
        return int(self._center.numel())

    @classmethod
    def fit(
        cls,
        batches: Iterable[tuple[Any, Any]],
        width: int,
        clip: float = 5.0,
    ) -> RobustMaskedScaler:
        width = _positive_width(width)
        columns: list[list[torch.Tensor]] = [[] for _ in range(width)]
        for batch_index, batch in enumerate(batches):
            try:
                values, mask = batch
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"batch {batch_index} must be a (values, mask) pair"
                ) from exc
            values, mask = _values_and_mask(
                values,
                mask,
                width=width,
                context=f"batch {batch_index}",
                require_floating=False,
            )
            flat_values = values.detach().to(device="cpu", dtype=torch.float64).reshape(-1, width)
            flat_mask = mask.detach().to(device="cpu").reshape(-1, width)
            for column_index in range(width):
                column = flat_values[:, column_index]
                valid = flat_mask[:, column_index] & torch.isfinite(column)
                if valid.any():
                    columns[column_index].append(column[valid].clone())

        center = torch.zeros(width, dtype=torch.float32)
        scale = torch.ones(width, dtype=torch.float32)
        for column_index, chunks in enumerate(columns):
            if not chunks:
                continue
            column = torch.cat(chunks)
            column_center = torch.quantile(column, 0.5)
            mad = torch.quantile(torch.abs(column - column_center), 0.5) * 1.4826
            center[column_index] = column_center.to(torch.float32)
            if torch.isfinite(mad) and float(mad) > 1e-8:
                scale[column_index] = mad.to(torch.float32)
        return cls(center=center, scale=scale, clip=clip)

    def transform(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        values, mask = _values_and_mask(
            values,
            mask,
            width=self.width,
            context="transform",
            require_floating=True,
        )
        if values.device != mask.device:
            raise ValueError(
                f"transform values and mask must be on the same device, got "
                f"{values.device} and {mask.device}"
            )
        compute_dtype = torch.promote_types(values.dtype, torch.float32)
        compute_values = values.to(dtype=compute_dtype)
        center = self._center.to(device=values.device, dtype=compute_dtype)
        scale = self._scale.to(device=values.device, dtype=compute_dtype)
        transformed = ((compute_values - center) / scale).clamp(
            -self.clip,
            self.clip,
        )
        valid = mask & torch.isfinite(compute_values) & torch.isfinite(transformed)
        output = torch.where(
            valid,
            transformed,
            torch.zeros_like(transformed),
        ).to(dtype=values.dtype)
        return torch.where(
            mask & torch.isfinite(output),
            output,
            torch.zeros_like(values),
        )
