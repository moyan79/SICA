"""LoRA and State-Looped LoRA (Plan A) modules for SICA.

1. Standard SICA LoRA (`LoRAParametrization`, Section 4.2):
     h_out = W_0 h_in + (alpha / r) B A h_in
   Implemented via `torch.nn.utils.parametrize` for 100% state_dict parity with
   official `CLIP_LORA_PURE` checkpoints.

2. State-Looped LoRA (`LoopedLoRABranch`, Plan A):
   Moves the Transformer-Loop paradigm into the r-dimensional LoRA bottleneck
   while keeping the frozen CLIP backbone W_0 completely intact and non-looped:
     z^(0) = A x                                                     [in R^r]
     z^(t) = z^(t-1) + gamma_t * act(M * LN(z^(t-1)) + z^(0)), t=1..T
     y     = W_0 x + (alpha / r) B z^(T)
   Properties:
     - B=0 zero-init guarantees exact identity with frozen CLIP at step 0.
     - T=0 reduces strictly to standard linear LoRA.
     - Rank of output subspace remains <= r regardless of loop depth T.
     - Shared r x r loop operator M adds negligible parameters (~4.4K total for ViT-L/14 r=8).
"""

from __future__ import annotations

from typing import Optional, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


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


def sample_flat_weight_perturbation(
    weight: torch.Tensor,
    rho: float,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Filter-wise normalized random full-space perturbation (Flat-LoRA, ICML 2025).

    For each output filter row w_i of W_eff = W_0 + ΔW, draws isotropic Gaussian direction
    z_i ~ N(0, I) and rescales it so ||eps_i||_2 = rho * ||w_i||_2 (pure FP32 for AMP safety).
    Returned tensor is detached so autograd computes exact grad_{A,B} L(W_0 + ΔW + eps_W).
    """
    w_f = weight.detach().float()
    z = torch.randn_like(w_f)
    if w_f.ndim >= 2:
        reduce_dims = tuple(range(1, w_f.ndim))
        w_norm = w_f.norm(dim=reduce_dims, keepdim=True)
        z_norm = z.norm(dim=reduce_dims, keepdim=True).clamp_min(eps)
    else:
        w_norm = w_f.norm()
        z_norm = z.norm().clamp_min(eps)
    pert = (float(rho) * w_norm) * (z / z_norm)
    return pert.to(device=weight.device, dtype=weight.dtype)


class LoRAParametrization(nn.Module):
    """Standard low-rank weight parametrization: W_eff = W_0 + (alpha / r) * (B @ A) [* row_mask].

    When `flat_rho > 0.0`, applies Flat-LoRA (ICML 2025) filter-wise random weight perturbation
    in the full parameter space during training only (zero inference overhead / exact eval parity).
    """

    def __init__(
        self,
        out_features: int,
        in_features: int,
        r: int = 8,
        alpha: float = 16.0,
        row_mask: Optional[torch.Tensor] = None,
        flat_rho: float = 0.0,
        flat_prob: float = 1.0,
    ):
        super().__init__()
        if r <= 0:
            raise ValueError(f"LoRA rank r must be positive, got {r}")
        if float(flat_rho) < 0.0:
            raise ValueError(f"flat_rho must be >= 0, got {flat_rho}")
        if not (0.0 <= float(flat_prob) <= 1.0):
            raise ValueError(f"flat_prob must be in [0, 1], got {flat_prob}")
        self.out_features = int(out_features)
        self.in_features = int(in_features)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(r)
        self.flat_rho = float(flat_rho)
        self.flat_prob = float(flat_prob)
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
        W_eff = W + dW
        if self.training and self.flat_rho > 0.0:
            if self.flat_prob >= 1.0 or float(torch.rand((), device=W.device).item()) < self.flat_prob:
                W_eff = W_eff + sample_flat_weight_perturbation(W_eff, rho=self.flat_rho)
        return W_eff


class SharedLoRABasis(nn.Module):
    """Shared low-rank basis (A_g, B_g) looped/reused across multiple transformer layers (Plan B)."""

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

        self.A = nn.Parameter(torch.zeros(self.r, self.in_features))
        self.B = nn.Parameter(torch.zeros(self.out_features, self.r))
        nn.init.kaiming_uniform_(self.A, a=5 ** 0.5)
        nn.init.zeros_(self.B)

        if row_mask is not None:
            self.register_buffer("row_mask", row_mask.float())
        else:
            self.row_mask = None


class LayerLoopedLoRAParametrization(nn.Module):
    """Per-layer parametrization referencing a shared LoRA basis + lightweight layer scale s_l in R^r.

    Formula (Plan B, inspired by Relaxed Recursive Transformers):
        ΔW_l = (alpha / r) * (B_{g(l)} * diag(s_l) * A_{g(l)}) [* row_mask]

    Note: The shared basis is stored inside a plain Python 1-tuple `self._basis_ref`
    so PyTorch registers A/B ONLY ONCE on the parent `CLIP_LORA_PURE.shared_lora_bases`
    (clean state_dict, zero parameter duplication in optimizer/DDP).
    """

    def __init__(self, shared_basis: SharedLoRABasis, use_layer_scale: bool = True):
        super().__init__()
        self._basis_ref = (shared_basis,)
        self.r = shared_basis.r
        self.scaling = shared_basis.scaling
        self.use_layer_scale = bool(use_layer_scale)
        self.enabled = True
        if self.use_layer_scale:
            self.layer_scale = nn.Parameter(torch.ones(self.r))
        else:
            self.layer_scale = None

    @property
    def basis(self) -> SharedLoRABasis:
        return self._basis_ref[0]

    def delta_weight(self) -> torch.Tensor:
        b = self.basis
        if self.layer_scale is not None:
            scaled_A = self.layer_scale.to(dtype=b.A.dtype, device=b.A.device).view(-1, 1) * b.A
        else:
            scaled_A = b.A
        dW = (b.B @ scaled_A) * b.scaling
        if b.row_mask is not None:
            dW = dW * b.row_mask.to(dtype=dW.dtype, device=dW.device)
        return dW

    def forward(self, W: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return W
        dW = self.delta_weight().to(dtype=W.dtype, device=W.device)
        return W + dW


def _build_activation(name: str) -> nn.Module:
    key = name.lower().strip()
    if key == "gelu":
        return nn.GELU()
    if key == "silu":
        return nn.SiLU()
    if key == "relu":
        return nn.ReLU()
    if key == "tanh":
        return nn.Tanh()
    raise ValueError(f"Unsupported loop_activation={name!r}; expected gelu|silu|relu|tanh.")


class LoopedLoRABranch(nn.Module):
    """State-Looped LoRA branch performing T-step iterative refinement in the r-dim bottleneck.

    Formula:
      z^(0) = A x
      z^(t) = z^(t-1) + gamma_t * act(M * LN(z^(t-1)) + z^(0)),   t = 1..T
      delta_y = (alpha / r) * B z^(T)  [* row_mask]
    """

    def __init__(
        self,
        out_features: int,
        in_features: int,
        r: int = 8,
        alpha: float = 16.0,
        loop_steps: int = 3,
        loop_init_gamma: float = 0.1,
        loop_activation: str = "gelu",
        loop_input_injection: bool = True,
        loop_use_norm: bool = True,
        loop_gated: bool = False,
        row_mask: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        if r <= 0:
            raise ValueError(f"LoRA rank r must be positive, got {r}")
        if loop_steps < 0:
            raise ValueError(f"loop_steps must be >= 0, got {loop_steps}")

        self.out_features = int(out_features)
        self.in_features = int(in_features)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(r)
        self.loop_steps = int(loop_steps)
        self.loop_input_injection = bool(loop_input_injection)
        self.loop_use_norm = bool(loop_use_norm)
        self.loop_gated = bool(loop_gated)
        self.enabled = True

        self.A = nn.Parameter(torch.zeros(self.r, self.in_features))
        self.B = nn.Parameter(torch.zeros(self.out_features, self.r))
        nn.init.kaiming_uniform_(self.A, a=5 ** 0.5)
        nn.init.zeros_(self.B)

        if self.loop_steps > 0:
            self.loop_norm = nn.LayerNorm(self.r) if self.loop_use_norm else nn.Identity()
            self.loop_proj = nn.Linear(self.r, self.r, bias=True)
            nn.init.normal_(self.loop_proj.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.loop_proj.bias)
            self.act = _build_activation(loop_activation)
            self.gammas = nn.Parameter(torch.full((self.loop_steps,), float(loop_init_gamma)))
            if self.loop_gated:
                # Input- & step-adaptive sigmoid gate: g^(t) = sigmoid(W_g [LN(z^(t-1)); z^(0)] + b_g^(t))
                self.gate_proj = nn.Linear(2 * self.r, self.r, bias=False)
                nn.init.normal_(self.gate_proj.weight, mean=0.0, std=0.02)
                self.gate_bias = nn.Parameter(torch.zeros(self.loop_steps, self.r))
            else:
                self.gate_proj = None
                self.gate_bias = None
        else:
            self.loop_norm = None
            self.loop_proj = None
            self.act = None
            self.gammas = None
            self.gate_proj = None
            self.gate_bias = None

        if row_mask is not None:
            self.register_buffer("row_mask", row_mask.float().view(-1))
        else:
            self.row_mask = None

    def set_trainable(self, flag: bool) -> None:
        for p in self.parameters():
            p.requires_grad_(flag)

    def linear_delta_weight(self) -> torch.Tensor:
        """Linearized rank-r component (alpha/r) * (B @ A) for spectral inspection."""
        dW = (self.B @ self.A) * self.scaling
        if self.row_mask is not None:
            dW = dW * self.row_mask.view(-1, 1)
        return dW

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return torch.zeros(
                (*x.shape[:-1], self.out_features),
                dtype=x.dtype,
                device=x.device,
            )

        z0 = F.linear(x, self.A.to(dtype=x.dtype))
        z = z0
        if self.loop_steps > 0:
            for t in range(self.loop_steps):
                z_norm = self.loop_norm(z)
                h = F.linear(
                    z_norm,
                    self.loop_proj.weight.to(dtype=z_norm.dtype),
                    self.loop_proj.bias.to(dtype=z_norm.dtype),
                )
                if self.loop_input_injection:
                    h = h + z0
                h = self.act(h)
                if self.loop_gated and self.gate_proj is not None and self.gate_bias is not None:
                    gate_in = torch.cat([z_norm, z0], dim=-1)
                    g_logit = F.linear(gate_in, self.gate_proj.weight.to(dtype=gate_in.dtype))
                    g = torch.sigmoid(g_logit + self.gate_bias[t].to(dtype=g_logit.dtype))
                    z = z + self.gammas[t].to(dtype=z.dtype) * (g * h)
                else:
                    z = z + self.gammas[t].to(dtype=z.dtype) * h

        out = F.linear(z, self.B.to(dtype=z.dtype)) * self.scaling
        if self.row_mask is not None:
            out = out * self.row_mask.to(dtype=out.dtype)
        return out


class LoopedLoRALinear(nn.Module):
    """Wraps an nn.Linear with a frozen base weight + State-Looped LoRA side branch."""

    def __init__(self, base_linear: nn.Linear, lora_branch: LoopedLoRABranch):
        super().__init__()
        self.base = base_linear
        self.lora = lora_branch

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora(x)


class LoopedLoRAMultiheadAttention(nn.Module):
    """Wraps nn.MultiheadAttention (OpenAI CLIP ViT) with State-Looped LoRA on QKV & out_proj.

    Preserves the exact frozen `base_attn` weights (`in_proj_weight`, `in_proj_bias`,
    `out_proj.weight`, `out_proj.bias`) and matches `nn.MultiheadAttention` outputs
    identically when LoRA is disabled or at B=0 initialization.
    """

    def __init__(
        self,
        base_attn: nn.MultiheadAttention,
        in_proj_lora: Optional[LoopedLoRABranch] = None,
        out_proj_lora: Optional[LoopedLoRABranch] = None,
    ):
        super().__init__()
        self.base_attn = base_attn
        self.embed_dim = int(base_attn.embed_dim)
        self.num_heads = int(base_attn.num_heads)
        self.head_dim = self.embed_dim // self.num_heads
        self.in_proj_lora = in_proj_lora
        self.out_proj_lora = out_proj_lora

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        need_weights: bool = False,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # Fallback to base_attn if called for cross-attention or requesting weights
        if need_weights or (query is not key) or (key is not value):
            return self.base_attn(query, key, value, need_weights=need_weights, attn_mask=attn_mask)

        # OpenAI CLIP VisionTransformer uses LND layout: [seq_len, batch, embed_dim]
        seq_len, batch_size, embed_dim = query.shape

        w_in = self.base_attn.in_proj_weight
        b_in = self.base_attn.in_proj_bias
        qkv = F.linear(
            query,
            w_in.to(dtype=query.dtype),
            b_in.to(dtype=query.dtype) if b_in is not None else None,
        )
        if self.in_proj_lora is not None:
            qkv = qkv + self.in_proj_lora(query)

        q, k, v = qkv.chunk(3, dim=-1)
        # Reshape [L, B, D] -> [B, H, L, head_dim]
        q = q.reshape(seq_len, batch_size, self.num_heads, self.head_dim).permute(1, 2, 0, 3)
        k = k.reshape(seq_len, batch_size, self.num_heads, self.head_dim).permute(1, 2, 0, 3)
        v = v.reshape(seq_len, batch_size, self.num_heads, self.head_dim).permute(1, 2, 0, 3)

        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0)
        # Reshape [B, H, L, head_dim] -> [L, B, D]
        attn_out = attn_out.permute(2, 0, 1, 3).reshape(seq_len, batch_size, embed_dim)

        w_out = self.base_attn.out_proj.weight
        b_out = self.base_attn.out_proj.bias
        out = F.linear(
            attn_out,
            w_out.to(dtype=attn_out.dtype),
            b_out.to(dtype=attn_out.dtype) if b_out is not None else None,
        )
        if self.out_proj_lora is not None:
            out = out + self.out_proj_lora(attn_out)

        return out, None
