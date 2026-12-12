"""Single-fold training and validation for IDAC and joint models."""

from __future__ import annotations

import argparse
from typing import Any

import torch

from Data.sampling import build_task_schedule
from Model.losses import compute_activity_mae, compute_activity_regression_loss, compute_joint_loss_report
from Model.prediction_losses import apply_physics_gradient_budget


def move_batch_to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if (
        callable(getattr(value, "to", None))
        and hasattr(value, "atom_categorical")
        and hasattr(value, "edge_index")
    ):
        return value.to(device)
    if isinstance(value, dict):
        return {key: move_batch_to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return value
    return value


class EarlyStopping:
    def __init__(self, patience: int = 20, min_delta: float = 1e-4, enabled: bool = True) -> None:
        if patience < 0:
            raise ValueError("early_stopping_patience must be a nonnegative integer")
        if min_delta < 0:
            raise ValueError("early_stopping_min_delta must be nonnegative")
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.enabled = bool(enabled)
        self.best_score = float("inf")
        self.best_epoch = 0
        self.bad_epochs = 0
        self.stopped_epoch = 0

    def step(self, value: float, epoch: int) -> dict[str, Any]:
        current = float(value)
        improved = current < self.best_score - self.min_delta
        if improved:
            self.best_score = current
            self.best_epoch = int(epoch)
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        should_stop = self.enabled and self.bad_epochs >= self.patience
        if should_stop and self.stopped_epoch == 0:
            self.stopped_epoch = int(epoch)
        return {
            "improved": improved,
            "should_stop": should_stop,
            "bad_epochs": self.bad_epochs,
            "best_score": self.best_score,
            "best_epoch": self.best_epoch,
            "stopped_epoch": self.stopped_epoch,
        }


def build_lr_scheduler(optimizer: torch.optim.Optimizer, args: argparse.Namespace) -> Any | None:
    if args.lr_scheduler == "none":
        return None
    if args.lr_scheduler == "reduce_on_plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=args.lr_reduce_factor,
            patience=args.lr_reduce_patience,
            threshold=args.lr_reduce_min_delta,
            threshold_mode="abs",
            min_lr=args.min_lr,
        )
    raise ValueError(f"Unknown lr_scheduler: {args.lr_scheduler}")


def apply_finetune_lr_warmup(
    optimizer: torch.optim.Optimizer,
    base_lr: float,
    epoch: int,
    warmup_epochs: int,
    start_factor: float = 0.1,
) -> float:
    if warmup_epochs <= 0:
        factor = 1.0
    elif warmup_epochs == 1:
        factor = 1.0
    else:
        progress = min(1.0, max(0.0, (int(epoch) - 1) / (int(warmup_epochs) - 1)))
        factor = float(start_factor) + (1.0 - float(start_factor)) * progress
    resolved_lr = float(base_lr) * factor
    for group in optimizer.param_groups:
        group["lr"] = resolved_lr
    return resolved_lr


def loss_report(model, batch, args):
    output = model(batch)
    if args.stage == "IDAC":
        return {
            "loss": compute_activity_regression_loss(output, batch, **args.objective),
            "metrics": {"mae": compute_activity_mae(output, batch).detach()},
        }
    return compute_joint_loss_report(output, batch, **args.objective)


def train_epoch(model, loaders, optimizer, device, args, epoch):
    model.train()
    schedule = build_task_schedule({name: len(loader) for name, loader in loaders.items()},
                                   shuffle=True, seed=args.seed, epoch=epoch)
    iterators = {}
    for name, loader in loaders.items():
        loader.batch_sampler.set_epoch(epoch)
        iterators[name] = iter(loader)
    for task in schedule:
        batch = move_batch_to_device(next(iterators[task]), device)
        optimizer.zero_grad(set_to_none=True)
        report = loss_report(model, batch, args)
        apply_physics_gradient_budget(report, model)
        report["loss"].backward()
        if args.grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm)
        optimizer.step()


@torch.no_grad()
def evaluate(model, loaders, device, args):
    model.eval()
    total, count = 0.0, 0
    for loader in loaders.values():
        for batch in loader:
            batch = move_batch_to_device(batch, device)
            metrics = loss_report(model, batch, args)["metrics"]
            if args.validation_monitor in metrics:
                size = len(batch["temperature_K"])
                total += float(metrics[args.validation_monitor]) * size
                count += size
    return total / count
