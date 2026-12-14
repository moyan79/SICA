"""Forensics-Aware Hierarchical Mixture of Latent Recursions (FA-MoLR) for SICA.

Four visual-forensics-specific innovations over generic NLP MoLR:
  1. Hierarchical Heterogeneity (handled in `CLIP_LORA_PURE._inject_fa_molr_into_visual_attention`):
     - Shallow ViT blocks (default 1..8) use weight-tied linear LoRA bases (Plan B) to preserve
       low-level spatial boundary continuity for IMDL and compress parameters.
     - Mid-deep ViT blocks (default 9..24) run FA-MoLR dynamic latent recursion (optionally with
       stage-shared bases for ultra-compact mode).
  2. [CLS]-Patch Semantic Conflict Router:
     - Computes per-patch semantic/artifact discrepancy `|z_i^(t) - z_cls^(t)|` alongside token
       state `z_i^(t)` and a learnable per-route bias `router_bias`.
  3. 2D Spatially-Coupled & Semantic-Anchored Latent Recursion:
     - Augments channel mixing `W_lat` with a lightweight 3x3 depthwise 2D convolution on the
       16x16 patch grid (+80 params/route) plus learnable semantic anchor injection `lambda_0 * z^(0)`.
  4. Cross-Layer Global Adaptive Budget:
     - Synchronizes a shared global baseline threshold across all mid-deep routes (preventing global
       collapse while letting individual routes freely differentiate depth via learnable `router_bias`),
       while retaining exact zero-overhead mergeability at `inference_steps = 0`.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Union

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from .lora import SharedLoRABasis
from .molr import MoLRBranch


class FAMoLRRoutingState(nn.Module):
    """Globally balanced (or per-route balanced) stopping thresholds for FA-MoLR."""

    def __init__(self, max_steps: int, threshold_lr: float, global_budget: bool = True):
        super().__init__()
        if max_steps <= 0:
            raise ValueError(f"FA-MoLR max_steps must be positive, got {max_steps}")
        if not math.isfinite(threshold_lr) or threshold_lr <= 0:
            raise ValueError(f"FA-MoLR threshold_lr must be positive, got {threshold_lr}")

        self.max_steps = int(max_steps)
        self.threshold_lr = float(threshold_lr)
        self.global_budget = bool(global_budget)
        self.collect_patch_depth: bool = False
        self.register_buffer("thresholds", torch.full((0, self.max_steps), 0.5))
        self._routing_counts: Optional[torch.Tensor] = None
        self._depth_counts: Optional[torch.Tensor] = None
        self._patch_depth_sum: Optional[torch.Tensor] = None
        self._patch_depth_routes: int = 0

    def reset_patch_depth(self) -> None:
        self._patch_depth_sum = None
        self._patch_depth_routes = 0

    def accumulate_patch_depth(self, patch_depth_bn: torch.Tensor) -> None:
        depth_f = patch_depth_bn.float()
        if self._patch_depth_sum is None:
            self._patch_depth_sum = depth_f
        else:
            self._patch_depth_sum = self._patch_depth_sum + depth_f
        self._patch_depth_routes += 1

    def consume_patch_depth(self) -> Optional[torch.Tensor]:
        if self._patch_depth_sum is None or self._patch_depth_routes <= 0:
            self._patch_depth_sum = None
            self._patch_depth_routes = 0
            return None
        mean_depth = self._patch_depth_sum / float(self._patch_depth_routes)
        self._patch_depth_sum = None
        self._patch_depth_routes = 0
        return mean_depth

    def configure_routes(self, num_routes: int) -> None:
        if num_routes <= 0:
            raise ValueError("FA-MoLR requires at least one recursive adapter route.")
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
        steps = torch.arange(self.max_steps, device=counts.device, dtype=counts.dtype)
        target = (self.max_steps - steps) / (self.max_steps - steps + 1.0)

        if self.global_budget:
            # Cross-layer global budget (80%) + gentle anti-collapse per-route damping (20%):
            # allows free cross-layer depth specialization via learnable `router_bias` while
            # preventing any individual route from permanently dying at 0% or saturating at 100%.
            global_active = active_counts.sum(dim=0)
            global_continued = continued_counts.sum(dim=0)
            global_observed = global_continued / global_active.clamp_min(1.0)
            local_observed = continued_counts / active_counts.clamp_min(1.0)
            valid_global = global_active > 0
            valid_local = active_counts > 0
            global_delta = (global_observed - target) * valid_global
            local_delta = (local_observed - target) * valid_local
            threshold_delta = self.threshold_lr * (0.8 * global_delta.unsqueeze(0) + 0.2 * local_delta)
        else:
            observed = continued_counts / active_counts.clamp_min(1.0)
            valid_steps = active_counts > 0
            threshold_delta = self.threshold_lr * (observed - target) * valid_steps

        self.thresholds.add_(threshold_delta.to(device=self.thresholds.device, dtype=self.thresholds.dtype))
        self.thresholds.clamp_(0.0, 1.0)

        total_depths = depth_counts.sum(dim=0)
        total_tokens = total_depths.sum().clamp_min(1.0)
        depth_fractions = total_depths / total_tokens
        depth_weights = torch.arange(self.max_steps + 1, device=counts.device, dtype=counts.dtype)
        mean_depth = (depth_fractions * depth_weights).sum()

        route_totals = depth_counts.sum(dim=1).clamp_min(1.0)
        route_depths = (depth_counts * depth_weights.unsqueeze(0)).sum(dim=1) / route_totals
        continue_fractions = continued_counts.sum(dim=0) / active_counts.sum(dim=0).clamp_min(1.0)
        mean_thresholds = self.thresholds.float().mean(dim=0)

        summary = {
            "mean_depth": float(mean_depth.item()),
            "route_depth_min": float(route_depths.min().item()),
            "route_depth_max": float(route_depths.max().item()),
            "route_depth_std": float(route_depths.std(unbiased=False).item()),
            "depth_fractions": [float(v) for v in depth_fractions.cpu().tolist()],
            "continue_fractions": [float(v) for v in continue_fractions.cpu().tolist()],
            "mean_thresholds": [float(v) for v in mean_thresholds.cpu().tolist()],
        }
        self._routing_counts.zero_()
        self._depth_counts.zero_()
        return summary


class FAMoLRBranch(nn.Module):
    """Forensics-Aware MoLR side branch with semantic-conflict routing, 2D DWConv spatial coupling,
    semantic-anchored residual injection, and optional stage-shared (A, B) basis."""

    def __init__(
        self,
        out_features: int,
        in_features: int,
        routing_state: FAMoLRRoutingState,
        route_index: int,
        r: int = 8,
        alpha: float = 16.0,
        row_mask: Optional[torch.Tensor] = None,
        shared_basis: Optional[SharedLoRABasis] = None,
        use_conflict_router: bool = True,
        use_spatial_conv: bool = True,
        anchor_init: float = 0.5,
    ):
        super().__init__()
        if r <= 0:
            raise ValueError(f"LoRA rank r must be positive, got {r}")
        if route_index < 0 or route_index >= routing_state.thresholds.shape[0]:
            raise ValueError(f"Invalid FA-MoLR route index {route_index}")

        self.out_features = int(out_features)
        self.in_features = int(in_features)
        self.r = int(r)
        self.scaling = float(alpha) / float(r)
        self.max_steps = routing_state.max_steps
        self.inference_steps = self.max_steps
        self.route_index = int(route_index)
        self.use_conflict_router = bool(use_conflict_router)
        self.use_spatial_conv = bool(use_spatial_conv)
        self.enabled = True

        # Shared routing state & optional shared basis stored in 1-tuples so PyTorch registers them once.
        self._routing_state_ref = (routing_state,)
        self._basis_ref = (shared_basis,) if shared_basis is not None else None

        if shared_basis is None:
            self.A = nn.Parameter(torch.empty(self.r, self.in_features))
            self.B = nn.Parameter(torch.zeros(self.out_features, self.r))
            nn.init.kaiming_uniform_(self.A, a=5**0.5)
            self.layer_scale = None
        else:
            self.A = None
            self.B = None
            self.layer_scale = nn.Parameter(torch.ones(self.r))

        self.latent_norm = nn.LayerNorm(self.r)
        self.latent_weight = nn.Parameter(torch.empty(self.r, self.r))
        nn.init.normal_(self.latent_weight, mean=0.0, std=0.02)

        self.router_weight = nn.Parameter(torch.empty(self.r))
        nn.init.normal_(self.router_weight, mean=0.0, std=0.02)
        if self.use_conflict_router:
            self.conflict_weight = nn.Parameter(torch.zeros(self.r))
        else:
            self.conflict_weight = None
        # Per-route learnable bias enables cross-layer depth specialization under global budget
        self.router_bias = nn.Parameter(torch.zeros(()))

        self.step_scale = nn.Parameter(torch.tensor(0.2))
        self.anchor_scale = nn.Parameter(torch.tensor(float(anchor_init)))
        self.act = nn.GELU()

        if self.use_spatial_conv:
            self.spatial_conv = nn.Conv2d(
                self.r, self.r, kernel_size=3, padding=1, groups=self.r, bias=True
            )
            nn.init.normal_(self.spatial_conv.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.spatial_conv.bias)
        else:
            self.spatial_conv = None

        if row_mask is None:
            self.row_mask = None
        else:
            self.register_buffer("row_mask", row_mask.float().reshape(-1))

        self.register_buffer(
            "step_encoding", MoLRBranch._make_step_encoding(self.max_steps, self.r), persistent=False
        )

    @property
    def routing_state(self) -> FAMoLRRoutingState:
        return self._routing_state_ref[0]

    @property
    def shared_basis(self) -> Optional[SharedLoRABasis]:
        return None if self._basis_ref is None else self._basis_ref[0]

    def _get_AB(self) -> tuple[torch.Tensor, torch.Tensor]:
        basis = self.shared_basis
        if basis is not None:
            return basis.A, basis.B
        return self.A, self.B

    def linear_delta_weight(self) -> torch.Tensor:
        """Exact depth-0 linear delta weight (alpha/r) * B @ [diag(s_l) @] A for spectral & merge use."""
        A, B = self._get_AB()
        if self.layer_scale is not None:
            A_eff = self.layer_scale.to(dtype=A.dtype, device=A.device).view(-1, 1) * A
        else:
            A_eff = A
        delta = (B @ A_eff) * self.scaling
        if self.row_mask is not None:
            delta = delta * self.row_mask.to(dtype=delta.dtype, device=delta.device).view(-1, 1)
        elif self.shared_basis is not None and self.shared_basis.row_mask is not None:
            delta = delta * self.shared_basis.row_mask.to(dtype=delta.dtype, device=delta.device).view(-1, 1)
        return delta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return x.new_zeros((*x.shape[:-1], self.out_features))

        A, B = self._get_AB()
        z0 = F.linear(x, A.to(dtype=x.dtype))
        if self.layer_scale is not None:
            z0 = z0 * self.layer_scale.to(dtype=z0.dtype)

        is_seq_3d = (x.ndim == 3)
        if is_seq_3d:
            seq_len, batch_size, _ = z0.shape
            latent = z0
            active_mask = torch.ones((seq_len, batch_size), dtype=torch.bool, device=z0.device)
            n_patches = seq_len - 1
            grid = math.isqrt(n_patches) if n_patches > 0 else 0
            can_spatial = (self.spatial_conv is not None) and (n_patches > 0) and (grid * grid == n_patches)
        else:
            latent = z0.reshape(-1, self.r)
            z0_flat = latent
            active_mask = torch.ones((latent.shape[0],), dtype=torch.bool, device=z0.device)
            can_spatial = False

        steps = self.max_steps if self.training else self.inference_steps
        anchor_coeff = self.anchor_scale.to(dtype=latent.dtype)
        step_coeff = self.step_scale.to(dtype=latent.dtype)
        collect_depth = self.routing_state.collect_patch_depth and is_seq_3d and seq_len > 1
        patch_depth_acc: Optional[torch.Tensor] = None

        for step in range(steps):
            latent_f = latent.float()
            logits = (latent_f * self.router_weight.float()).sum(dim=-1) + self.router_bias.float()
            if self.use_conflict_router and self.conflict_weight is not None and is_seq_3d and seq_len > 1:
                cls_z = latent_f[0:1]  # (1, B, r)
                raw_conflict = (latent_f[1:] - cls_z).abs()  # (S-1, B, r)
                # Center per-image across patches so positive = above-average suspicious patch,
                # negative = consistent background patch (zero DC bias at init and during training).
                centered_patch_conflict = raw_conflict - raw_conflict.mean(dim=0, keepdim=True)
                conflict = torch.cat([torch.zeros_like(cls_z), centered_patch_conflict], dim=0)
                logits = logits + (conflict * self.conflict_weight.float()).sum(dim=-1)

            scores = torch.sigmoid(logits)
            threshold = self.routing_state.threshold(self.route_index, step)
            continue_mask = active_mask & (scores > threshold)

            if collect_depth:
                # Smooth differentiable expected recursion depth contribution along active path.
                step_soft = scores[1:] * active_mask[1:].to(dtype=scores.dtype)
                patch_depth_acc = step_soft if patch_depth_acc is None else (patch_depth_acc + step_soft)

            if self.training:
                self.routing_state.record_step(
                    route_index=self.route_index,
                    step=step,
                    active_count=active_mask.sum(),
                    continued_count=continue_mask.sum(),
                    device=latent.device,
                )

            stage = self.step_encoding[step].to(dtype=latent.dtype)
            z0_ref = z0 if is_seq_3d else z0_flat
            h = self.latent_norm(latent) + anchor_coeff * z0_ref + stage
            lin = F.linear(h, self.latent_weight.to(dtype=h.dtype))

            if can_spatial:
                # 2D 3x3 depthwise conv on the 16x16 patch grid; [CLS] token stays purely channel-mixed
                h_patch = h[1:].permute(1, 2, 0).reshape(batch_size, self.r, grid, grid)
                spatial_delta = self.spatial_conv(h_patch.to(dtype=self.spatial_conv.weight.dtype))
                spatial_delta = spatial_delta.to(dtype=lin.dtype).reshape(batch_size, self.r, n_patches).permute(2, 0, 1)
                lin = torch.cat([lin[:1], lin[1:] + spatial_delta], dim=0)

            residual = self.act(lin)
            gate = (scores * continue_mask.to(dtype=scores.dtype)).to(dtype=latent.dtype).unsqueeze(-1)
            latent = latent + step_coeff * gate * residual
            active_mask = continue_mask

        if collect_depth and patch_depth_acc is not None:
            self.routing_state.accumulate_patch_depth(patch_depth_acc.transpose(0, 1))

        if self.training:
            self.routing_state.record_final_depth(
                route_index=self.route_index,
                active_count=active_mask.sum(),
                device=latent.device,
            )
            # Keep every trainable FA-MoLR parameter attached to the autograd graph for DDP.
            zero_conn = (
                self.latent_weight.sum()
                + self.router_weight.sum()
                + self.router_bias.sum()
                + self.step_scale.sum()
                + self.anchor_scale.sum()
                + self.latent_norm.weight.sum()
                + self.latent_norm.bias.sum()
            )
            if self.conflict_weight is not None:
                zero_conn = zero_conn + self.conflict_weight.sum()
            if self.spatial_conv is not None:
                zero_conn = zero_conn + self.spatial_conv.weight.sum() + self.spatial_conv.bias.sum()
            latent = latent + (zero_conn * 0.0).to(dtype=latent.dtype)

        latent_out = latent if is_seq_3d else latent.reshape(*x.shape[:-1], self.r)
        output = F.linear(latent_out, B.to(dtype=latent_out.dtype)) * self.scaling
        if self.row_mask is not None:
            output = output * self.row_mask.to(dtype=output.dtype)
        elif self.shared_basis is not None and self.shared_basis.row_mask is not None:
            output = output * self.shared_basis.row_mask.to(dtype=output.dtype).reshape(-1)
        return output


class RecursionGuidedPatchMILHead(nn.Module):
    """Recursion-Guided Top-K Patch MIL Head breaking SICA's single-[CLS] pooling bottleneck.

    Selects the Top-K most suspicious patches using two complementary signals:
      1. Cross-layer FA-MoLR patch recursion depth (standardized per image across patches),
      2. Final-layer patch-to-[CLS] angular semantic discrepancy attention.

    Pools those Top-K patches in CLIP's shared semantic space and predicts a local forgery logit
    that complements the global [CLS] head (`logit = logit_cls + fusion_scale * logit_patch`).
    """

    def __init__(
        self,
        feat_dim: int,
        num_classes: int = 1,
        top_k: int = 16,
        attn_dim: int = 16,
        depth_weight_init: float = 1.0,
        fusion_init: float = 0.1,
        dropout: float = 0.1,
    ):
        super().__init__()
        if top_k <= 0:
            raise ValueError(f"patch_mil_topk must be positive, got {top_k}")
        if attn_dim <= 0:
            raise ValueError(f"patch_mil_attn_dim must be positive, got {attn_dim}")

        self.feat_dim = int(feat_dim)
        self.num_classes = int(num_classes)
        self.top_k = int(top_k)
        self.attn_dim = int(attn_dim)

        self.diff_norm = nn.LayerNorm(self.feat_dim)
        self.attn_fc1 = nn.Linear(self.feat_dim, self.attn_dim)
        self.attn_drop = nn.Dropout(float(dropout))
        self.attn_fc2 = nn.Linear(self.attn_dim, 1, bias=False)
        self.depth_weight = nn.Parameter(torch.tensor(float(depth_weight_init)))
        self.fc_patch = nn.Linear(self.feat_dim, self.num_classes)
        self.fusion_scale = nn.Parameter(torch.tensor(float(fusion_init)))

        nn.init.normal_(self.attn_fc1.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.attn_fc1.bias)
        nn.init.normal_(self.attn_fc2.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.fc_patch.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.fc_patch.bias)

    def forward(
        self,
        cls_feat: torch.Tensor,
        patch_feats: torch.Tensor,
        patch_depth: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # Angular semantic discrepancy between each patch and global [CLS]
        p_unit = F.normalize(patch_feats.float(), dim=-1, eps=1e-6)
        c_unit = F.normalize(cls_feat.float(), dim=-1, eps=1e-6)
        diff = (p_unit - c_unit.unsqueeze(1)).to(dtype=patch_feats.dtype)

        h = torch.tanh(self.attn_fc1(self.diff_norm(diff)))
        h = self.attn_drop(h)
        attn_logits = self.attn_fc2(h).squeeze(-1).float()  # (B, N)

        if patch_depth is not None:
            d = patch_depth.float()
            d_mean = d.mean(dim=1, keepdim=True)
            d_std = d.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-4)
            d_norm = (d - d_mean) / d_std
            attn_logits = attn_logits + self.depth_weight.float() * d_norm
        elif self.training:
            attn_logits = attn_logits + (self.depth_weight.float() * 0.0)

        k = min(self.top_k, patch_feats.shape[1])
        topk_scores, topk_idx = torch.topk(attn_logits, k=k, dim=1)  # (B, K)
        topk_weights = F.softmax(topk_scores, dim=1)  # (B, K)

        gather_idx = topk_idx.unsqueeze(-1).expand(-1, -1, self.feat_dim)
        topk_patches = torch.gather(patch_feats, dim=1, index=gather_idx)  # (B, K, D)
        pooled_patch = (topk_weights.to(dtype=topk_patches.dtype).unsqueeze(-1) * topk_patches).sum(dim=1)
        patch_logit = self.fc_patch(pooled_patch)  # (B, num_classes)

        info: dict[str, torch.Tensor] = {
            "patch_attn_logits": attn_logits,
            "topk_indices": topk_idx,
            "topk_weights": topk_weights,
        }
        if patch_depth is not None:
            info["patch_depth"] = patch_depth
        return patch_logit, info
