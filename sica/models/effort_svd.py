"""Effort (ICML 2025 Oral): SVD Residual Subspace Orthogonal Parameterization for SICA.

Inspired by "Effort: Efficient Orthogonal Modeling for Generalizable AI-Generated Image Detection"
(arXiv:2411.15633, ICML 2025 Oral), adapted cleanly to OpenAI CLIP's `nn.MultiheadAttention`:
  1. Exact Per-Projection SVD Decomposition:
     - Packed QKV `in_proj_weight` (3D x D) is decomposed into 3 independent D x D matrices (Q, K, V),
       and `out_proj.weight` (D x D) as 1 independent D x D matrix -> 96 independent D x D SVD blocks
       on ViT-L/14 (1-to-1 equivalent to HuggingFace CLIP q/k/v/out_proj decomposition).
  2. Anchor-Floored Zero-Perturbation Residual Parameterization:
     - For each D x D weight W_0 = U diag(S) V^T, initialize trainable residual factors from the
       trailing r_res singular vectors:
         U_res  in R^{D x r_res}  <- U[:, -r_res:]
         Vh_res in R^{r_res x D}  <- Vh[-r_res:, :]
         S_res  in R^{r_res}      <- max(S[-r_res:], s_floor)
       and store non-persistent W_res_anchor = U_res0 @ diag(S_res0) @ Vh_res0.
     - Effective weight:
         dW    = U_res @ diag(S_res) @ Vh_res - W_res_anchor
         W_eff = W_0 + dW
     - Properties:
         * Step 0: dW == 0 identically (zero initial perturbation to pretrained CLIP W_0).
         * Step 0 grads: s_floor > 0 guarantees non-zero, FP16-safe gradients to ALL U_res, S_res,
           Vh_res even on numerically rank-deficient CLIP layers (e.g., Block 1 Q/K where S[-6:] == 0).
         * Inference: exact lossless merge into W_eff (zero extra inference FLOPs/parameters).
         * Parameter parity: r_res=6 across 96 matrices gives 1,180,224 (+769 fc = 1,180,993)
           trainable params on ViT-L/14, matching SICA LoRA r=8 (1,180,417) within 0.05%.
  3. Non-Degenerate Principal-Subspace Orthogonality & Norm Preservation (Pure FP32):
     - Freezes top k_main principal singular directions (U_main, Vh_main; default k_main=256) as
       non-persistent FP16 buffers (zero checkpoint bloat) and penalizes:
         L_orth = (2 ||U_main^T U_res||_F^2 + ||U_res^T U_res - I||_F^2
                 + 2 ||V_main^T V_res||_F^2 + ||V_res^T V_res - I||_F^2) / (2 * r_res)
         L_ksv  = | ||W_eff||_F^2 - ||W_0||_F^2 | / (||W_0||_F^2 + eps)
       protecting CLIP's high-energy semantic subspace while leaving (D - k_main) orthogonal
       residual dimensions free for cross-domain forensic adaptation.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Optional, Tuple

import torch
import torch.nn as nn


class EffortSVDBlock(nn.Module):
    """Single-matrix Effort SVD residual subspace adapter for one (out_f x in_f) weight."""

    def __init__(
        self,
        weight_init: torch.Tensor,
        r_res: int = 6,
        k_main: int = 256,
        s_floor: float = 0.05,
        active: bool = True,
    ):
        super().__init__()
        if weight_init.ndim != 2:
            raise ValueError(f"EffortSVDBlock expects a 2D weight, got shape {tuple(weight_init.shape)}")
        out_f, in_f = int(weight_init.shape[0]), int(weight_init.shape[1])
        min_dim = min(out_f, in_f)
        if r_res <= 0 or r_res >= min_dim:
            raise ValueError(f"Effort r_res must be in [1, {min_dim - 1}], got {r_res}")

        self.out_features = out_f
        self.in_features = in_f
        self.r_res = int(r_res)
        self.k_main = int(min(max(k_main, 1), min_dim - self.r_res))
        self.s_floor = float(s_floor)
        self.active = bool(active)

        with torch.no_grad():
            w_f = weight_init.detach().float().cpu()
            U, S, Vh = torch.linalg.svd(w_f, full_matrices=False)
            # Principal semantic subspace (top k_main singular directions)
            u_main = U[:, : self.k_main].contiguous()
            vh_main = Vh[: self.k_main, :].contiguous()
            # Trailing residual subspace (bottom r_res singular directions)
            u_res0 = U[:, -self.r_res :].contiguous()
            s_res0 = S[-self.r_res :].clamp_min(self.s_floor).contiguous()
            vh_res0 = Vh[-self.r_res :, :].contiguous()
            w_res_anchor = (u_res0 * s_res0.unsqueeze(0)) @ vh_res0
            w0_norm_sq = (w_f * w_f).sum().clamp_min(1e-6)

        # Non-persistent principal buffers (recomputed from W_0 at init; zero checkpoint bloat)
        self.register_buffer("U_main", u_main.to(torch.float16), persistent=False)
        self.register_buffer("Vh_main", vh_main.to(torch.float16), persistent=False)
        self.register_buffer("w0_norm_sq", w0_norm_sq.float(), persistent=False)
        # Lightweight persistent anchor factors (~4.5 MB total across all 96 ViT-L/14 blocks):
        # guarantees exact bit-level reload parity even with pretrained=False and fast offline SVD analysis.
        self.register_buffer("U_res0", u_res0.float().clone(), persistent=True)
        self.register_buffer("S_res0", s_res0.float().clone(), persistent=True)
        self.register_buffer("Vh_res0", vh_res0.float().clone(), persistent=True)
        self.register_buffer("W_res_anchor", w_res_anchor.float().clone(), persistent=False)

        if self.active:
            self.U_res = nn.Parameter(u_res0.float().clone())
            self.S_res = nn.Parameter(s_res0.float().clone())
            self.Vh_res = nn.Parameter(vh_res0.float().clone())
        else:
            self.register_parameter("U_res", None)
            self.register_parameter("S_res", None)
            self.register_parameter("Vh_res", None)

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        with torch.no_grad():
            self.W_res_anchor.copy_((self.U_res0.float() * self.S_res0.float().unsqueeze(0)) @ self.Vh_res0.float())

    def delta_weight(self) -> torch.Tensor:
        """Return ΔW = U_res diag(S_res) Vh_res - W_res_anchor (pure FP32)."""
        if not self.active or self.U_res is None:
            return torch.zeros(
                (self.out_features, self.in_features),
                dtype=torch.float32,
                device=self.W_res_anchor.device,
            )
        w_res = (self.U_res.float() * self.S_res.float().unsqueeze(0)) @ self.Vh_res.float()
        return w_res - self.W_res_anchor.float()

    def regularization_losses(self, w0: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute Effort (orth_loss, ksv_loss) strictly in FP32 for AMP stability."""
        device = w0.device
        if not self.active or self.U_res is None:
            zero = torch.zeros((), dtype=torch.float32, device=device)
            return zero, zero

        dev_type = device.type
        amp_off = (
            torch.amp.autocast(device_type=dev_type, enabled=False)
            if dev_type == "cuda" and hasattr(torch, "amp")
            else nullcontext()
        )
        with amp_off:
            u_res = self.U_res.float()
            vh_res = self.Vh_res.float()
            u_main = self.U_main.float()
            vh_main = self.Vh_main.float()
            eye_r = torch.eye(self.r_res, dtype=torch.float32, device=device)

            # 1. Cross-subspace orthogonality + self-orthonormality of U_res and V_res
            # Equivalent to ||[U_main, U_res]^T [U_main, U_res] - I||_F^2 restricted to trainable terms
            cross_u = u_main.transpose(0, 1) @ u_res  # (k_main, r_res)
            self_u = u_res.transpose(0, 1) @ u_res - eye_r  # (r_res, r_res)
            cross_v = vh_main @ vh_res.transpose(0, 1)  # (k_main, r_res)
            self_v = vh_res @ vh_res.transpose(0, 1) - eye_r  # (r_res, r_res)

            orth_loss = (
                2.0 * (cross_u * cross_u).sum()
                + (self_u * self_u).sum()
                + 2.0 * (cross_v * cross_v).sum()
                + (self_v * self_v).sum()
            ) / float(2 * self.r_res)

            # 2. Relative Frobenius weight-energy preservation: | ||W_eff||_F^2 - ||W_0||_F^2 | / ||W_0||_F^2
            w0_f = w0.detach().float()
            dW = self.delta_weight()
            w_eff = w0_f + dW
            eff_norm_sq = (w_eff * w_eff).sum()
            ksv_loss = (eff_norm_sq - self.w0_norm_sq.float()).abs() / self.w0_norm_sq.float().clamp_min(1e-6)

            return orth_loss, ksv_loss


class EffortSVDParametrization(nn.Module):
    """PyTorch parametrization wrapping 1 (out_proj) or 3 (packed QKV in_proj) EffortSVDBlocks."""

    def __init__(
        self,
        weight_init: torch.Tensor,
        r_res: int = 6,
        k_main: int = 256,
        s_floor: float = 0.05,
        split_qkv: bool = False,
        qkv_set: Optional[set] = None,
    ):
        super().__init__()
        out_f, in_f = int(weight_init.shape[0]), int(weight_init.shape[1])
        self.out_features = out_f
        self.in_features = in_f
        self.r_res = int(r_res)
        self.k_main = int(k_main)
        self.s_floor = float(s_floor)
        self.split_qkv = bool(split_qkv and out_f % 3 == 0)
        self.enabled = True

        if self.split_qkv:
            d = out_f // 3
            allowed = qkv_set if qkv_set is not None else {"q", "k", "v"}
            self.blocks = nn.ModuleList(
                [
                    EffortSVDBlock(
                        weight_init=weight_init[i * d : (i + 1) * d],
                        r_res=self.r_res,
                        k_main=self.k_main,
                        s_floor=self.s_floor,
                        active=(tag in allowed),
                    )
                    for i, tag in enumerate(("q", "k", "v"))
                ]
            )
        else:
            self.blocks = nn.ModuleList(
                [
                    EffortSVDBlock(
                        weight_init=weight_init,
                        r_res=self.r_res,
                        k_main=self.k_main,
                        s_floor=self.s_floor,
                        active=True,
                    )
                ]
            )

    def delta_weight(self) -> torch.Tensor:
        if len(self.blocks) == 1:
            return self.blocks[0].delta_weight()
        return torch.cat([b.delta_weight() for b in self.blocks], dim=0)

    def forward(self, W: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return W
        dW = self.delta_weight().to(dtype=W.dtype, device=W.device)
        return W + dW

    def regularization_losses(self, W0: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if len(self.blocks) == 1:
            return self.blocks[0].regularization_losses(W0)
        d = self.out_features // 3
        orth_terms = []
        ksv_terms = []
        for i, blk in enumerate(self.blocks):
            if blk.active:
                o, k = blk.regularization_losses(W0[i * d : (i + 1) * d])
                orth_terms.append(o)
                ksv_terms.append(k)
        if not orth_terms:
            zero = torch.zeros((), dtype=torch.float32, device=W0.device)
            return zero, zero
        return torch.stack(orth_terms).mean(), torch.stack(ksv_terms).mean()
