"""Principal Semantic Subspace Orthogonality Regularizer for SICA / FA-MoLR.

Directly operationalizes SICA Section 4.3 (arXiv:2602.06676, Equations 2-8):
  Given frozen pretrained visual attention weights W_0 = U Sigma V^T in R^{m x n},
  we precompute once at initialization the top-k principal left/right semantic singular
  subspaces U_k = U[:, :k] and V_k = V[:, :k] as non-persistent buffers (zero extra
  trainable parameters, zero checkpoint overhead, zero inference cost).

  During training, for each LoRA / FA-MoLR layer with low-rank factors (A, B), we
  penalize the scale-invariant bi-directional principal-subspace energy leakage:
      L_orth = (1 / L) sum_l 0.5 * (
          ||U_k^T B_l||_F^2 / (||B_l||_F^2 + eps)
        + ||A_l V_k||_F^2 / (||A_l||_F^2 + eps)
      )

  Why factor-level bi-directional orthogonality is strictly stronger for FA-MoLR:
    1. For linear LoRA (dW = s B A), U_k^T B -> 0 and A V_k -> 0 directly drive
       SICA Eq. (7)-(8) outside energy ratios r_k^L -> 1 and r_k^R -> 1.
    2. For nonlinear T-step recursive FA-MoLR (dh = s B Phi_T(A x)), U_k^T B -> 0
       guarantees step-invariant orthogonality to CLIP's output semantic subspace across
       every recursion step t = 0..T, while A V_k -> 0 prevents input semantic directions
       from dominating the conflict router and 2D spatial recursion.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn


class SpectralOrthogonalRegularizer(nn.Module):
    """Non-persistent top-k SVD basis cache & fast O(k*r*(m+n)) orthogonality penalty."""

    def __init__(
        self,
        weight_records: Sequence[Tuple[str, torch.Tensor]],
        top_k: int = 64,
        eps: float = 1e-6,
    ):
        super().__init__()
        if top_k <= 0:
            raise ValueError(f"spectral_orth_k must be positive, got {top_k}")
        self.top_k = int(top_k)
        self.eps = float(eps)
        self.layer_tags: List[str] = []

        for idx, (tag, w0) in enumerate(weight_records):
            w0_f = w0.detach().to(dtype=torch.float32, device="cpu")
            if w0_f.ndim != 2:
                raise ValueError(f"Expected 2D weight matrix for {tag}, got {tuple(w0_f.shape)}")
            u, _s, vh = torch.linalg.svd(w0_f, full_matrices=False)
            k_eff = min(self.top_k, u.shape[1], vh.shape[0])
            u_k = u[:, :k_eff].contiguous()  # (m, k_eff)
            v_k = vh[:k_eff, :].transpose(0, 1).contiguous()  # (n, k_eff)
            # Non-persistent buffers: move with .to(device) automatically, zero checkpoint bloat.
            self.register_buffer(f"u_{idx}", u_k, persistent=False)
            self.register_buffer(f"v_{idx}", v_k, persistent=False)
            self.layer_tags.append(tag)

    @property
    def num_layers(self) -> int:
        return len(self.layer_tags)

    def forward(
        self,
        factor_pairs: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        if len(factor_pairs) != self.num_layers:
            raise ValueError(
                f"Expected {self.num_layers} (A, B) factor pairs, got {len(factor_pairs)}"
            )
        if self.num_layers == 0:
            zero = torch.tensor(0.0)
            return zero, {"leak_L": 0.0, "leak_R": 0.0, "r_L_est": 1.0, "r_R_est": 1.0}

        dev_type = factor_pairs[0][0].device.type
        amp_off = (
            torch.amp.autocast(device_type=dev_type, enabled=False)
            if dev_type == "cuda" and hasattr(torch, "amp")
            else nullcontext()
        )

        with amp_off:
            total_l = factor_pairs[0][0].new_zeros((), dtype=torch.float32)
            total_r = factor_pairs[0][0].new_zeros((), dtype=torch.float32)

            for idx, (a_mat, b_mat) in enumerate(factor_pairs):
                u_k = getattr(self, f"u_{idx}").float()
                v_k = getattr(self, f"v_{idx}").float()

                a_f = a_mat.float()
                b_f = b_mat.float()

                # Right subspace leakage: ||A V_k||_F^2 / max(||A||_F^2, eps)
                a_proj = a_f @ v_k
                a_norm_sq = (a_f * a_f).sum().clamp_min(self.eps)
                leak_r = (a_proj * a_proj).sum() / a_norm_sq

                # Left subspace leakage: ||U_k^T B||_F^2 / max(||B||_F^2, eps)
                b_proj = u_k.transpose(0, 1) @ b_f
                b_norm_sq = (b_f * b_f).sum().clamp_min(self.eps)
                leak_l = (b_proj * b_proj).sum() / b_norm_sq

                total_l = total_l + leak_l
                total_r = total_r + leak_r

            n = float(self.num_layers)
            mean_l = total_l / n
            mean_r = total_r / n
            loss = 0.5 * (mean_l + mean_r)

        l_val = float(mean_l.detach().item())
        r_val = float(mean_r.detach().item())
        stats = {
            "leak_L": l_val,
            "leak_R": r_val,
            "r_L_est": max(0.0, 1.0 - l_val),
            "r_R_est": max(0.0, 1.0 - r_val),
        }
        return loss, stats
