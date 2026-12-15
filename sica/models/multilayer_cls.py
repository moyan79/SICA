"""Multi-Layer Intermediate [CLS] Adaptive Aggregation Head (RINE-inspired, ECCV 2024).

Addresses SICA's final-layer-only bottleneck:
  - Standard SICA reads only Block 24's [CLS] token, washing out mid-level structural
    forgery cues critical for IMDL and Document tampering (Blocks 9-18).
  - Instead of supervising noisy local patches (which risks ID texture overfitting),
    this module aggregates CLIP-projected [CLS] tokens from ALL L Transformer blocks
    using a lightweight Content-Adaptive Trainable Importance Estimator (TIE):
        w(x) = Softmax(layer_logits + gate_proj(Dropout(LN(z_last))))  in Delta^{L-1}
        z_l_aligned = z_l * (||z_last||_2 / (||z_l||_2 + eps)) * layer_scale_l
        f_agg(x) = sum_{l=1}^L w_l(x) * z_l_aligned(x)

  Total overhead on CLIP ViT-L/14 (L=24, D=768): only 20,016 parameters (+1.7% vs SICA),
  zero MLP nonlinearity on top of CLIP's semantic space, and full per-domain layer-weight
  interpretability via `return_layer_weights=True`.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiLayerCLSHead(nn.Module):
    """Content-adaptive multi-layer [CLS] aggregator in CLIP's unified semantic space."""

    def __init__(
        self,
        feat_dim: int,
        num_layers: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}")
        self.feat_dim = int(feat_dim)
        self.num_layers = int(num_layers)

        self.gate_norm = nn.LayerNorm(self.feat_dim)
        self.gate_drop = nn.Dropout(float(dropout))
        self.gate_proj = nn.Linear(self.feat_dim, self.num_layers, bias=False)
        nn.init.zeros_(self.gate_proj.weight)

        # Smooth depth-biased prior: starts centered on deep semantic layers while giving
        # healthy initial gradients to shallow/mid layers from step 0.
        if self.num_layers == 1:
            init_logits = torch.zeros(1)
        else:
            init_logits = torch.linspace(-1.5, 2.5, steps=self.num_layers)
        self.layer_logits = nn.Parameter(init_logits)
        self.layer_scales = nn.Parameter(torch.ones(self.num_layers))

    def forward(self, cls_stack: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Aggregate [B, L, D] multi-layer [CLS] tokens into a single [B, D] feature + [B, L] weights."""
        if cls_stack.ndim != 3:
            raise ValueError(f"Expected 3D cls_stack [B, L, D], got {tuple(cls_stack.shape)}")
        if cls_stack.shape[1] != self.num_layers:
            raise ValueError(
                f"Expected {self.num_layers} layers in cls_stack, got {cls_stack.shape[1]}"
            )

        z_last = cls_stack[:, -1, :]  # [B, D]
        gate_in = self.gate_drop(self.gate_norm(z_last))
        logits = self.gate_proj(gate_in).float() + self.layer_logits.float().unsqueeze(0)  # [B, L]
        weights = F.softmax(logits, dim=-1)  # [B, L]

        # Align every intermediate layer's L2 norm smoothly to z_last's norm so early layers
        # never drown out or get drowned out by deep layers (l=L maps identically to z_last).
        norms = cls_stack.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)  # [B, L, 1]
        ref_norm = norms[:, -1:, :].detach()  # [B, 1, 1]
        scale_ratio = (ref_norm / norms) * self.layer_scales.float().view(1, self.num_layers, 1)
        aligned = cls_stack.float() * scale_ratio  # [B, L, D]

        agg = (weights.unsqueeze(-1) * aligned).sum(dim=1).to(dtype=cls_stack.dtype)
        return agg, weights
