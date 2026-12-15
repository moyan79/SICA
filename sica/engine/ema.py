"""Lightweight Exponential Moving Average (EMA) over trainable parameters only.

Designed for LoRA / PEFT fine-tuning of large frozen vision backbones (e.g., CLIP ViT-L/14):
  - Tracks ONLY `requires_grad=True` parameters (~1.18M floats = ~4.5 MB for SICA LoRA r=8),
    avoiding a 1.7 GB duplicate of the 427M frozen CLIP backbone.
  - Maintains shadows strictly in FP32 for numerical stability under AMP training.
  - Applies standard warmup decay: beta_t = min(decay, (1 + t) / (10 + t)).
  - Pairs naturally with Flat-LoRA random weight perturbations to converge to the geometric
    center of a wide, flat loss basin for superior OOD generalization.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Dict, Iterator, Optional

import torch
import torch.nn as nn


class TrainableEMA:
    """FP32 exponential moving average tracking only trainable parameters of a model."""

    def __init__(self, model: nn.Module, decay: float = 0.999, use_warmup: bool = True):
        if not (0.0 < float(decay) < 1.0):
            raise ValueError(f"EMA decay must be in (0, 1), got {decay}")
        self.decay = float(decay)
        self.use_warmup = bool(use_warmup)
        self.num_updates: int = 0
        self.shadow: Dict[str, torch.Tensor] = {}
        self._register(model)

    def _register(self, model: nn.Module) -> None:
        self.shadow.clear()
        for name, p in model.named_parameters():
            if p.requires_grad:
                self.shadow[name] = p.detach().float().clone()

    @property
    def num_tracked_elements(self) -> int:
        return sum(int(t.numel()) for t in self.shadow.values())

    def current_decay(self) -> float:
        if not self.use_warmup:
            return self.decay
        t = float(self.num_updates)
        return min(self.decay, (1.0 + t) / (10.0 + t))

    @torch.no_grad()
    def update(self, model: nn.Module) -> float:
        """Update FP32 shadow weights from the current raw model parameters."""
        self.num_updates += 1
        d = self.current_decay()
        one_minus_d = 1.0 - d
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            src = p.detach().float()
            if name not in self.shadow:
                self.shadow[name] = src.clone()
            else:
                self.shadow[name].mul_(d).add_(src, alpha=one_minus_d)
        return d

    @contextmanager
    def average_parameters(self, model: nn.Module) -> Iterator[None]:
        """Temporarily swap EMA shadow weights into `model` and restore raw weights on exit."""
        backup: Dict[str, torch.Tensor] = {}
        try:
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if name in self.shadow:
                        backup[name] = p.detach().clone()
                        p.data.copy_(self.shadow[name].to(device=p.device, dtype=p.dtype))
            yield
        finally:
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if name in backup:
                        p.data.copy_(backup[name])

    def state_dict(self) -> Dict[str, Any]:
        return {
            "decay": self.decay,
            "use_warmup": self.use_warmup,
            "num_updates": self.num_updates,
            "shadow": {k: v.detach().cpu() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state: Dict[str, Any], device: Optional[torch.device] = None) -> None:
        self.decay = float(state.get("decay", self.decay))
        self.use_warmup = bool(state.get("use_warmup", self.use_warmup))
        self.num_updates = int(state.get("num_updates", 0))
        loaded_shadow = state.get("shadow", {})
        for k, v in loaded_shadow.items():
            if k in self.shadow:
                target_dev = device if device is not None else self.shadow[k].device
                self.shadow[k] = v.detach().float().to(target_dev).clone()
            else:
                target_dev = device if device is not None else v.device
                self.shadow[k] = v.detach().float().to(target_dev).clone()
