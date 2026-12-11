"""LoRA parametrization matching SICA (`CLIP_LORA_PURE`) exactly.

Paper formula (Section 4.2):
    h_out = W_0 h_in + (alpha / r) B A h_in

Implemented via `torch.nn.utils.parametrize` on linear/MHA weight tensors so that
`W_effective = W_0 + (alpha / r) * (B @ A) * row_mask`, preserving exact parameter
names and checkpoint compatibility with ForensicHub and official SICA weights.
"""

from __future__ import annotations

from typing import Optional, Set

import torch
import torch.nn as nn


def parse_qkv_spec(spec: str) -> Set[str]:
    """Parse a Q/K/V subset specification such as 'qkv', 'qv', 'v', 'q,k,v'."""
    s = spec.lower().replace(" ", "")
    if s in {"all", "qkv"}:
        return {"q", "k", "v"}
    s = s.replace(",", "")
    allowed = {ch for ch in s if ch in {"q", "k", "v"}}
    if not allowed:
        raise ValueError(f"Invalid lora_qkv spec={spec!r}; expected subset of q/k/v or 'qkv'.")
    return allowed


def make_qkv_row_mask(out_features: int, qkv_set: Set[str]) -> torch.Tensor:
    """Create a [out_features, 1] mask selecting Q/K/V slices of a packed QKV weight."""
    mask = torch.zeros(out_features, 1, dtype=torch.float32)
    if out_features % 3 != 0:
        mask[:] = 1.0
        return mask
    d = out_features // 3
    if "q" in qkv_set:
        mask[0:d, 0] = 1.0
    if "k" in qkv_set:
        mask[d : 2 * d, 0] = 1.0
    if "v" in qkv_set:
        mask[2 * d : 3 * d, 0] = 1.0
    return mask


class LoRAParametrization(nn.Module):
    """Low-rank weight parametrization: W_eff = W_0 + (alpha / r) * (B @ A) [* row_mask]."""

    def __init__(
        self,
        out_features: int,
        in_features: int,
        r: int = 8,
        alpha: float = 16.0,
        row_mask: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        if r <= 0:
            raise ValueError(f"LoRA rank r must be positive, got {r}")
        self.out_features = int(out_features)
        self.in_features = int(in_features)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(r)
        self.enabled = True

        self.A = nn.Parameter(torch.zeros(self.r, self.in_features))
        self.B = nn.Parameter(torch.zeros(self.out_features, self.r))
        nn.init.kaiming_uniform_(self.A, a=5 ** 0.5)
        nn.init.zeros_(self.B)

        if row_mask is not None:
            self.register_buffer("row_mask", row_mask.float())
        else:
            self.row_mask = None

    def delta_weight(self) -> torch.Tensor:
        """Return ΔW = (alpha / r) * (B @ A) with optional Q/K/V row mask."""
        dW = (self.B @ self.A) * self.scaling
        if self.row_mask is not None:
            dW = dW * self.row_mask
        return dW

    def forward(self, W: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return W
        dW = self.delta_weight().to(dtype=W.dtype, device=W.device)
        return W + dW
