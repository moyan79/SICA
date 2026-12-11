"""Cosine learning rate schedule matching SICA (Appendix E.1) & ForensicHub."""

from __future__ import annotations

import math
from typing import Optional

import torch


def compute_cosine_lr(
    epoch_progress: float,
    lr: float = 1e-4,
    min_lr: float = 1e-5,
    epochs: int = 10,
    warmup_epochs: float = 0.0,
) -> float:
    """Compute half-cycle cosine decayed learning rate at fractional epoch `epoch_progress`."""
    if epoch_progress < 0.0:
        epoch_progress = 0.0
    if warmup_epochs > 0.0 and epoch_progress < warmup_epochs:
        return lr * (epoch_progress / warmup_epochs)
    if epochs <= warmup_epochs:
        return min_lr
    t = min(max((epoch_progress - warmup_epochs) / (epochs - warmup_epochs), 0.0), 1.0)
    return min_lr + (lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * t))


def adjust_learning_rate(
    optimizer: torch.optim.Optimizer,
    epoch_progress: float,
    lr: float = 1e-4,
    min_lr: float = 1e-5,
    epochs: int = 10,
    warmup_epochs: float = 0.0,
) -> float:
    """Update learning rate for all parameter groups and return the new base LR."""
    new_lr = compute_cosine_lr(
        epoch_progress=epoch_progress,
        lr=lr,
        min_lr=min_lr,
        epochs=epochs,
        warmup_epochs=warmup_epochs,
    )
    for group in optimizer.param_groups:
        scale = float(group.get("lr_scale", 1.0))
        group["lr"] = new_lr * scale
    return new_lr
