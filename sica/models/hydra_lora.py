"""Semantic-Routed Asymmetric Multi-Expert LoRA (HydraLoRA, NeurIPS 2024 Oral) for SICA.

Directly addresses SICA's core challenge — the 'Ji-Zhe phenomenon' (cross-domain interference
between Deepfake, AIGC, IMDL, and Document forensics inside a single monolithic LoRA):
  1. Hierarchical Clean Split:
     - Shallow ViT blocks (default 1..8) stay standard linear LoRA (r=8) to preserve low-level
       spatial continuity across all 256 patches without routing noise.
     - Mid-deep ViT blocks (default 9..24) use HydraLoRA: 1 shared down-projection A in R^{r x d_in}
       + E independent expert up-projections B_1..B_E in R^{d_out x r} (default E=4).
  2. Image-Level [CLS] Semantic Router:
     - Computes smooth routing weights g(x_cls) = Softmax(W_g Dropout(LN(x_cls))) in Delta^{E-1}
       once per block from the block's [CLS] token (which naturally separates faces, natural
       scenes, artworks, and documents in CLIP's semantic space), keeping 100% spatial continuity
       across all 256 patch tokens within an image.
  3. Single-GEMM Exact Forward (4x faster than E separate projections):
       sum_e g_{b,e} (B_e (A x_{l,b})) == [B_1 ... B_E] @ concat_e(g_{b,e} * z_{l,b})
  4. Anti-Collapse & Anti-Interference Regularizers (training-only, zero inference cost):
     - Switch load-balancing loss preventing expert collapse,
     - Pairwise B-expert subspace orthogonality loss encouraging genuine expert specialization.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class HydraRoutingState(nn.Module):
    """Non-persistent runtime tracker for HydraLoRA balance loss, diversity loss, and usage stats."""

    def __init__(self, num_experts: int):
        super().__init__()
        if num_experts <= 1:
            raise ValueError(f"HydraLoRA requires num_experts >= 2, got {num_experts}")
        self.num_experts = int(num_experts)
        self._balance_losses: List[torch.Tensor] = []
        self._gate_history: List[torch.Tensor] = []
        self.collect_eval_gates: bool = False
        self._last_expert_usage: Optional[List[float]] = None
        self._last_entropy: float = 0.0

    def reset_step(self) -> None:
        self._balance_losses = []
        self._gate_history = []

    def record_gates(self, gates_be: torch.Tensor, training: bool = True) -> None:
        """Record [B, E] routing weights for one block and compute Switch balance loss when training."""
        if not training and not self.collect_eval_gates:
            return
        g = gates_be.float()
        if training:
            # Switch-style load balancing: E * sum_e (f_e * P_e), minimized at 1.0 under uniform usage
            mean_prob = g.mean(dim=0)  # (E,)
            top1_idx = g.argmax(dim=-1)
            one_hot = F.one_hot(top1_idx, num_classes=self.num_experts).float()
            frac = one_hot.mean(dim=0).detach()  # (E,)
            bal_loss = float(self.num_experts) * (frac * mean_prob).sum()
            self._balance_losses.append(bal_loss)
        self._gate_history.append(g.detach())

    def consume_eval_gates(self) -> Optional[torch.Tensor]:
        """Return stacked [N_blocks, B, E] gates collected during eval and clear buffer."""
        if not self._gate_history:
            return None
        stacked = torch.stack(self._gate_history, dim=0)
        self._gate_history = []
        self._balance_losses = []
        return stacked

    def consume_balance_loss(self, device: torch.device) -> Tuple[torch.Tensor, Dict[str, Any]]:
        if not self._balance_losses:
            zero = torch.zeros((), dtype=torch.float32, device=device)
            return zero, {"expert_usage": [1.0 / self.num_experts] * self.num_experts, "router_entropy": 0.0}

        bal_loss = torch.stack(self._balance_losses).mean()
        all_g = torch.cat(self._gate_history, dim=0)  # (N_blocks * B, E)
        usage = [round(float(v), 4) for v in all_g.mean(dim=0).cpu().tolist()]
        ent = float((-(all_g.clamp_min(1e-8) * all_g.clamp_min(1e-8).log()).sum(dim=-1)).mean().item())
        self._last_expert_usage = usage
        self._last_entropy = ent
        self._balance_losses = []
        self._gate_history = []
        return bal_loss, {"expert_usage": usage, "router_entropy": round(ent, 4)}


class HydraCLSRouter(nn.Module):
    """Lightweight block-level [CLS] semantic router: LN(d_model) -> Dropout -> Linear(d_model, E)."""

    def __init__(self, d_model: int, num_experts: int, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(int(d_model))
        self.drop = nn.Dropout(float(dropout))
        self.proj = nn.Linear(int(d_model), int(num_experts), bias=True)
        # Small random init breaks symmetry across zero-initialized B_1..B_E experts from step 1
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.proj.bias)

    def forward(self, cls_token: torch.Tensor) -> torch.Tensor:
        """Return [B, E] float32 routing probabilities from [B, d_model] [CLS] token."""
        logits = self.proj(self.drop(self.norm(cls_token))).float()
        return F.softmax(logits, dim=-1)


class HydraLoRABranch(nn.Module):
    """Asymmetric HydraLoRA branch: 1 shared A (r, in_features) + E expert B_e (E, out_features, r)."""

    def __init__(
        self,
        out_features: int,
        in_features: int,
        r: int = 8,
        alpha: float = 16.0,
        num_experts: int = 4,
        row_mask: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        if r <= 0:
            raise ValueError(f"HydraLoRA rank r must be positive, got {r}")
        if num_experts <= 1:
            raise ValueError(f"HydraLoRA num_experts must be >= 2, got {num_experts}")

        self.out_features = int(out_features)
        self.in_features = int(in_features)
        self.r = int(r)
        self.num_experts = int(num_experts)
        self.scaling = float(alpha) / float(r)
        self.enabled = True

        self.A = nn.Parameter(torch.empty(self.r, self.in_features))
        # Store experts contiguously as (out_features, E * r) for single-GEMM forward:
        # B_cat[:, e*r : (e+1)*r] is expert e's B_e matrix.
        self.B_experts = nn.Parameter(torch.zeros(self.out_features, self.num_experts * self.r))
        nn.init.kaiming_uniform_(self.A, a=5**0.5)

        if row_mask is None:
            self.row_mask = None
        else:
            self.register_buffer("row_mask", row_mask.float().reshape(-1))

    def expert_diversity_loss(self, eps: float = 1e-6) -> torch.Tensor:
        """Pairwise subspace orthogonality loss across B_1..B_E in pure FP32 (AMP step-0 safe)."""
        dev_type = self.B_experts.device.type
        amp_off = (
            torch.amp.autocast(device_type=dev_type, enabled=False)
            if dev_type == "cuda" and hasattr(torch, "amp")
            else nullcontext()
        )
        with amp_off:
            # Shape: (E, out_features, r)
            b_all = self.B_experts.float().view(self.out_features, self.num_experts, self.r).permute(1, 0, 2)
            # Frobenius norm squared per expert: (E,)
            norms_sq = (b_all * b_all).sum(dim=(1, 2)).clamp_min(eps)
            # Pairwise inner products B_i^T B_j -> (E, E, r, r) -> ||B_i^T B_j||_F^2 -> (E, E)
            gram = torch.einsum("eoi,foj->efij", b_all, b_all)
            pair_sq = (gram * gram).sum(dim=(2, 3))  # (E, E)
            denom = norms_sq.unsqueeze(1) * norms_sq.unsqueeze(0)  # (E, E)
            off_diag = 1.0 - torch.eye(self.num_experts, device=b_all.device, dtype=torch.float32)
            div = ((pair_sq / denom) * off_diag).sum() / float(self.num_experts * (self.num_experts - 1))
            return div

    def linear_delta_weight(self) -> torch.Tensor:
        """Mean-expert linear delta weight (alpha/r) * mean_e(B_e) @ A for spectral inspection."""
        b_mean = self.B_experts.view(self.out_features, self.num_experts, self.r).mean(dim=1)
        delta = (b_mean @ self.A) * self.scaling
        if self.row_mask is not None:
            delta = delta * self.row_mask.to(dtype=delta.dtype, device=delta.device).view(-1, 1)
        return delta

    def forward(self, x: torch.Tensor, gates: torch.Tensor) -> torch.Tensor:
        """Apply single-GEMM routed multi-expert update.

        Args:
            x: [L, B, in_features] (CLIP LND) or [B, L, in_features] (NLD)
            gates: [B, E] routing probabilities
        """
        if not self.enabled:
            return x.new_zeros((*x.shape[:-1], self.out_features))

        z = F.linear(x, self.A.to(dtype=x.dtype))  # [L, B, r] or [B, L, r]
        g = gates.to(dtype=z.dtype)
        if z.ndim == 3 and z.shape[1] == g.shape[0]:
            # LND layout (OpenAI CLIP): z [L, B, r], g [B, E] -> z_w [L, B, E*r]
            z_w = (z.unsqueeze(2) * g.unsqueeze(0).unsqueeze(-1)).reshape(z.shape[0], z.shape[1], self.num_experts * self.r)
        elif z.ndim == 3 and z.shape[0] == g.shape[0]:
            # NLD layout (timm ViT): z [B, L, r], g [B, E] -> z_w [B, L, E*r]
            z_w = (z.unsqueeze(2) * g.unsqueeze(1).unsqueeze(-1)).reshape(z.shape[0], z.shape[1], self.num_experts * self.r)
        else:
            raise ValueError(f"Incompatible shapes for HydraLoRABranch: x={tuple(x.shape)}, gates={tuple(gates.shape)}")

        out = F.linear(z_w, self.B_experts.to(dtype=z_w.dtype)) * self.scaling
        if self.row_mask is not None:
            out = out * self.row_mask.to(dtype=out.dtype)
        return out


class HydraMultiheadAttention(nn.Module):
    """Drop-in wrapper around OpenAI CLIP `nn.MultiheadAttention` with block-level [CLS] HydraLoRA routing."""

    def __init__(
        self,
        base_attn: nn.MultiheadAttention,
        router: HydraCLSRouter,
        routing_state: HydraRoutingState,
        in_branch: HydraLoRABranch,
        out_branch: Optional[HydraLoRABranch] = None,
    ):
        super().__init__()
        self.base_attn = base_attn
        self.router = router
        self._routing_state_ref = (routing_state,)
        self.in_proj_hydra = in_branch
        self.out_proj_hydra = out_branch

    @property
    def routing_state(self) -> HydraRoutingState:
        return self._routing_state_ref[0]

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        need_weights: bool = True,
        attn_mask: Optional[torch.Tensor] = None,
        average_attn_weights: bool = True,
        is_causal: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if not (query is key and key is value):
            return self.base_attn(
                query,
                key,
                value,
                key_padding_mask=key_padding_mask,
                need_weights=need_weights,
                attn_mask=attn_mask,
                average_attn_weights=average_attn_weights,
                is_causal=is_causal,
            )

        # OpenAI CLIP uses LND: query[0] is [CLS] token of shape [B, d_model]
        gates = self.router(query[0])  # [B, E]
        self.routing_state.record_gates(gates, training=self.training)

        tgt_len, bsz, embed_dim = query.shape
        num_heads = self.base_attn.num_heads
        head_dim = embed_dim // num_heads

        qkv = F.linear(query, self.base_attn.in_proj_weight, self.base_attn.in_proj_bias)
        qkv = qkv + self.in_proj_hydra(query, gates)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.contiguous().view(tgt_len, bsz * num_heads, head_dim).transpose(0, 1)
        k = k.contiguous().view(tgt_len, bsz * num_heads, head_dim).transpose(0, 1)
        v = v.contiguous().view(tgt_len, bsz * num_heads, head_dim).transpose(0, 1)

        dropout_p = self.base_attn.dropout if self.training else 0.0
        if not need_weights and key_padding_mask is None:
            attn_out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal
            )
            attn_weights = None
        else:
            scale = head_dim ** -0.5
            scores = torch.bmm(q * scale, k.transpose(-2, -1))
            if attn_mask is not None:
                scores = scores + attn_mask
            probs = F.softmax(scores, dim=-1)
            if dropout_p > 0.0:
                probs = F.dropout(probs, p=dropout_p, training=True)
            attn_out = torch.bmm(probs, v)
            attn_weights = probs.view(bsz, num_heads, tgt_len, tgt_len)
            if average_attn_weights:
                attn_weights = attn_weights.mean(dim=1)

        attn_out = attn_out.transpose(0, 1).contiguous().view(tgt_len, bsz, embed_dim)
        out = F.linear(attn_out, self.base_attn.out_proj.weight, self.base_attn.out_proj.bias)
        if self.out_proj_hydra is not None:
            out = out + self.out_proj_hydra(attn_out, gates)
        return out, attn_weights
