"""Mixture of Latent Recursions (MoLR) adapters for SICA.

Design highlights:
  - Per-adapter routing thresholds initialized at 0.5 (center of sigmoid(0)) and
    clamped to [0.0, 1.0], updated smoothly via proportional balancing
    `threshold_lr * (observed - target)` synchronized across DDP ranks.
  - Pure fixed-shape tensor masking inside `forward()` (zero `.nonzero()`,
    zero `index_select`/`index_copy`, zero GPU->CPU sync stalls).
  - Stabilized nonlinear latent recursion: LayerNorm + scaled non-degenerate
    sinusoidal step encoding + small-init shared latent_weight + GELU + learnable
    damped residual `step_scale`.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Tuple, Union

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


class MoLRRoutingState(nn.Module):
    """Per-adapter stopping thresholds and globally synchronized routing statistics."""

    def __init__(self, max_steps: int, threshold_lr: float):
        super().__init__()
        if max_steps <= 0:
            raise ValueError(f"MoLR max_steps must be positive, got {max_steps}")
        if not math.isfinite(threshold_lr) or threshold_lr <= 0:
            raise ValueError(f"MoLR threshold_lr must be positive, got {threshold_lr}")

        self.max_steps = int(max_steps)
        self.threshold_lr = float(threshold_lr)
        self.register_buffer("thresholds", torch.full((0, self.max_steps), 0.5))
        self._routing_counts: Optional[torch.Tensor] = None
        self._depth_counts: Optional[torch.Tensor] = None

    def configure_routes(self, num_routes: int) -> None:
        if num_routes <= 0:
            raise ValueError("MoLR requires at least one injected adapter route.")
        # Initialize at 0.5 (center of sigmoid) so token routing activates from step 1.
        self.thresholds = torch.full(
            (num_routes, self.max_steps),
            0.5,
            dtype=self.thresholds.dtype,
            device=self.thresholds.device,
        )

    def threshold(self, route_index: int, step: int) -> torch.Tensor:
        return self.thresholds[route_index, step]

    @torch.no_grad()
    def record_step(
        self,
        route_index: int,
        step: int,
        active_count: Union[int, torch.Tensor],
        continued_count: Union[int, torch.Tensor],
        device: torch.device,
    ) -> None:
        if self._routing_counts is None or self._routing_counts.device != device:
            self._routing_counts = torch.zeros(
                (*self.thresholds.shape, 2), dtype=torch.float64, device=device
            )
            self._depth_counts = torch.zeros(
                (self.thresholds.shape[0], self.max_steps + 1),
                dtype=torch.float64,
                device=device,
            )
        active = (
            active_count.to(device=device, dtype=self._routing_counts.dtype)
            if isinstance(active_count, torch.Tensor)
            else torch.tensor(float(active_count), dtype=self._routing_counts.dtype, device=device)
        )
        continued = (
            continued_count.to(device=device, dtype=self._routing_counts.dtype)
            if isinstance(continued_count, torch.Tensor)
            else torch.tensor(float(continued_count), dtype=self._routing_counts.dtype, device=device)
        )
        self._routing_counts[route_index, step, 0] += active
        self._routing_counts[route_index, step, 1] += continued
        self._depth_counts[route_index, step] += active - continued

    @torch.no_grad()
    def record_final_depth(
        self,
        route_index: int,
        active_count: Union[int, torch.Tensor],
        device: torch.device,
    ) -> None:
        if self._depth_counts is None or self._depth_counts.device != device:
            return
        active = (
            active_count.to(device=device, dtype=self._depth_counts.dtype)
            if isinstance(active_count, torch.Tensor)
            else torch.tensor(float(active_count), dtype=self._depth_counts.dtype, device=device)
        )
        self._depth_counts[route_index, self.max_steps] += active

    @torch.no_grad()
    def update_thresholds(self, distributed: bool = False) -> Optional[dict[str, Any]]:
        if self._routing_counts is None or self._depth_counts is None:
            return None

        counts = self._routing_counts
        depth_counts = self._depth_counts
        if distributed:
            dist.all_reduce(counts, op=dist.ReduceOp.SUM)
            dist.all_reduce(depth_counts, op=dist.ReduceOp.SUM)

        active_counts = counts[:, :, 0]
        continued_counts = counts[:, :, 1]
        observed = continued_counts / active_counts.clamp_min(1.0)
        steps = torch.arange(self.max_steps, device=counts.device, dtype=counts.dtype)
        # Uniform depth target: p_continue(s) = (T - s) / (T - s + 1)
        target = (self.max_steps - steps) / (self.max_steps - steps + 1.0)
        valid_steps = active_counts > 0

        # Smooth proportional adjustment avoids fixed-step sign oscillation around 0.5
        threshold_delta = self.threshold_lr * (observed - target) * valid_steps
        self.thresholds.add_(threshold_delta.to(device=self.thresholds.device, dtype=self.thresholds.dtype))
        self.thresholds.clamp_(0.0, 1.0)

        total_depths = depth_counts.sum(dim=0)
        total_tokens = total_depths.sum().clamp_min(1.0)
        depth_fractions = total_depths / total_tokens
        mean_depth = (
            depth_fractions
            * torch.arange(self.max_steps + 1, device=counts.device, dtype=counts.dtype)
        ).sum()
        continue_fractions = continued_counts.sum(dim=0) / active_counts.sum(dim=0).clamp_min(1.0)
        mean_thresholds = self.thresholds.float().mean(dim=0)

        summary = {
            "mean_depth": float(mean_depth.item()),
            "depth_fractions": [float(value) for value in depth_fractions.cpu().tolist()],
            "continue_fractions": [float(value) for value in continue_fractions.cpu().tolist()],
            "mean_thresholds": [float(value) for value in mean_thresholds.cpu().tolist()],
        }
        self._routing_counts.zero_()
        self._depth_counts.zero_()
        return summary


class MoLRBranch(nn.Module):
    """LoRA side branch with vectorized, zero-sync, threshold-routed latent recursion."""

    def __init__(
        self,
        out_features: int,
        in_features: int,
        routing_state: MoLRRoutingState,
        route_index: int,
        r: int = 8,
        alpha: float = 16.0,
        row_mask: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        if r <= 0:
            raise ValueError(f"LoRA rank r must be positive, got {r}")
        if route_index < 0 or route_index >= routing_state.thresholds.shape[0]:
            raise ValueError(f"Invalid MoLR route index {route_index}")

        self.out_features = int(out_features)
        self.in_features = int(in_features)
        self.r = int(r)
        self.scaling = float(alpha) / float(r)
        self.max_steps = routing_state.max_steps
        self.inference_steps = self.max_steps
        self.route_index = int(route_index)
        self.enabled = True

        # Keep the shared routing state registered once on the parent SICA model.
        self._routing_state_ref = (routing_state,)
        self.A = nn.Parameter(torch.empty(self.r, self.in_features))
        self.B = nn.Parameter(torch.zeros(self.out_features, self.r))
        self.latent_norm = nn.LayerNorm(self.r)
        self.latent_weight = nn.Parameter(torch.empty(self.r, self.r))
        self.router_weight = nn.Parameter(torch.empty(self.r))
        self.step_scale = nn.Parameter(torch.tensor(0.2))
        self.act = nn.GELU()

        nn.init.kaiming_uniform_(self.A, a=5**0.5)
        nn.init.normal_(self.latent_weight, mean=0.0, std=0.02)
        nn.init.normal_(self.router_weight, mean=0.0, std=0.02)

        if row_mask is None:
            self.row_mask = None
        else:
            self.register_buffer("row_mask", row_mask.float().reshape(-1))

        self.register_buffer(
            "step_encoding", self._make_step_encoding(self.max_steps, self.r), persistent=False
        )

    @property
    def routing_state(self) -> MoLRRoutingState:
        return self._routing_state_ref[0]

    @staticmethod
    def _make_step_encoding(max_steps: int, rank: int, scale: float = 0.1) -> torch.Tensor:
        """Non-degenerate, softly scaled sinusoidal step encoding (works for any max_steps >= 1)."""
        encoding = torch.zeros(max_steps, rank, dtype=torch.float32)
        for step in range(max_steps):
            for pair in range((rank + 1) // 2):
                angle = math.pi * (step + 1) * (pair + 1) / (max_steps + 1)
                coordinate = 2 * pair
                encoding[step, coordinate] = scale * math.sin(angle)
                if coordinate + 1 < rank:
                    encoding[step, coordinate + 1] = scale * math.cos(angle)
        return encoding

    def linear_delta_weight(self) -> torch.Tensor:
        """Return the depth-zero linear component for existing spectral tooling."""
        delta = (self.B @ self.A) * self.scaling
        if self.row_mask is not None:
            delta = delta * self.row_mask.view(-1, 1)
        return delta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return x.new_zeros((*x.shape[:-1], self.out_features))

        latent = F.linear(x, self.A.to(dtype=x.dtype)).reshape(-1, self.r)
        active_mask = torch.ones(latent.shape[0], dtype=torch.bool, device=latent.device)

        steps = self.max_steps if self.training else self.inference_steps
        for step in range(steps):
            # Keep routing comparisons in float32 under AMP (pure GPU ops, zero host sync).
            scores = torch.sigmoid((latent.float() * self.router_weight.float()).sum(dim=-1))
            threshold = self.routing_state.threshold(self.route_index, step)
            continue_mask = active_mask & (scores > threshold)

            if self.training:
                self.routing_state.record_step(
                    route_index=self.route_index,
                    step=step,
                    active_count=active_mask.sum(),
                    continued_count=continue_mask.sum(),
                    device=latent.device,
                )

            stage = self.step_encoding[step].to(dtype=latent.dtype)
            h = self.latent_norm(latent) + stage
            residual = self.act(F.linear(h, self.latent_weight.to(dtype=h.dtype)))
            gate = (scores * continue_mask.to(dtype=scores.dtype)).to(dtype=latent.dtype).unsqueeze(-1)
            latent = latent + self.step_scale.to(dtype=latent.dtype) * gate * residual
            active_mask = continue_mask

        if self.training:
            self.routing_state.record_final_depth(
                route_index=self.route_index,
                active_count=active_mask.sum(),
                device=latent.device,
            )
            # Keep every MoLR parameter connected to the graph for DDP (find_unused_parameters=False)
            # even when all tokens halt at step 0.
            conditional_zero = (
                self.latent_weight.sum()
                + self.router_weight.sum()
                + self.step_scale.sum()
                + self.latent_norm.weight.sum()
                + self.latent_norm.bias.sum()
            ) * 0.0
            latent = latent + conditional_zero.to(dtype=latent.dtype)

        output = F.linear(latent.reshape(*x.shape[:-1], self.r), self.B.to(dtype=latent.dtype))
        output = output * self.scaling
        if self.row_mask is not None:
            output = output * self.row_mask.to(dtype=output.dtype)
        return output


class MoLRLinear(nn.Module):
    def __init__(self, base_linear: nn.Linear, branch: MoLRBranch):
        super().__init__()
        self.base = base_linear
        self.molr = branch

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.molr(x)


class MoLRMultiheadAttention(nn.Module):
    """Self-attention wrapper that adds MoLR residuals to packed QKV and output projections."""

    def __init__(
        self,
        base_attn: nn.MultiheadAttention,
        in_proj_molr: Optional[MoLRBranch] = None,
        out_proj_molr: Optional[MoLRBranch] = None,
    ):
        super().__init__()
        self.base_attn = base_attn
        self.embed_dim = int(base_attn.embed_dim)
        self.num_heads = int(base_attn.num_heads)
        self.head_dim = self.embed_dim // self.num_heads
        self.in_proj_molr = in_proj_molr
        self.out_proj_molr = out_proj_molr

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        need_weights: bool = False,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if need_weights or query is not key or key is not value:
            return self.base_attn(query, key, value, need_weights=need_weights, attn_mask=attn_mask)

        seq_len, batch_size, embed_dim = query.shape
        qkv = F.linear(
            query,
            self.base_attn.in_proj_weight.to(dtype=query.dtype),
            self.base_attn.in_proj_bias.to(dtype=query.dtype)
            if self.base_attn.in_proj_bias is not None
            else None,
        )
        if self.in_proj_molr is not None:
            qkv = qkv + self.in_proj_molr(query)

        q, k, v = qkv.chunk(3, dim=-1)
        q = q.reshape(seq_len, batch_size, self.num_heads, self.head_dim).permute(1, 2, 0, 3)
        k = k.reshape(seq_len, batch_size, self.num_heads, self.head_dim).permute(1, 2, 0, 3)
        v = v.reshape(seq_len, batch_size, self.num_heads, self.head_dim).permute(1, 2, 0, 3)
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0)
        attn_out = attn_out.permute(2, 0, 1, 3).reshape(seq_len, batch_size, embed_dim)

        out = F.linear(
            attn_out,
            self.base_attn.out_proj.weight.to(dtype=attn_out.dtype),
            self.base_attn.out_proj.bias.to(dtype=attn_out.dtype)
            if self.base_attn.out_proj.bias is not None
            else None,
        )
        if self.out_proj_molr is not None:
            out = out + self.out_proj_molr(attn_out)
        return out, None
