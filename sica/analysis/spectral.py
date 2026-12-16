"""Section 4.3 Spectral Analysis of Low-Rank Adaptation Dynamics (Equations 2–8).

Given pretrained weight W_0 ∈ R^{m×n} and learned weight update ΔW ∈ R^{m×n}:
  1. W_0 = U Σ V^T                                      (Eq. 2)
  2. U_k = U[:, :k],  V_k = V[:, :k]                    (Eq. 3)
  3. Π_k^L(ΔW) = U_k U_k^T ΔW,  R_k^L = ΔW - Π_k^L     (Eq. 6)
     Π_k^R(ΔW) = ΔW V_k V_k^T,  R_k^R = ΔW - Π_k^R     (Eq. 6)
  4. Outside Energy Ratio:
     r_k^L = ||R_k^L(ΔW)||_F^2 / ||ΔW||_F^2            (Eq. 7)
     r_k^R = ||R_k^R(ΔW)||_F^2 / ||ΔW||_F^2            (Eq. 7)
  5. Cosine Similarity:
     sim_k^L = cos(vec(ΔW), vec(Π_k^L(ΔW)))            (Eq. 8)
     sim_k^R = cos(vec(ΔW), vec(Π_k^R(ΔW)))            (Eq. 8)

Supports extracting (W_0, ΔW) directly from:
  - SICA checkpoint: ΔW_sica = (alpha / r) * (B @ A) [* row_mask]
  - FFT checkpoint:  ΔW_fft = W_fft - W_0
"""

from __future__ import annotations

import warnings
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch


def compute_layer_spectral_metrics(
    W0: torch.Tensor,
    dW: torch.Tensor,
    k_values: Sequence[int],
    eps: float = 1e-12,
) -> Dict[int, Dict[str, float]]:
    """Compute Equations (2)-(8) for a single attention weight matrix pair (W0, dW)."""
    W0_f = W0.detach().to(dtype=torch.float64, device="cpu")
    dW_f = dW.detach().to(dtype=torch.float64, device="cpu")
    if W0_f.shape != dW_f.shape or W0_f.ndim != 2:
        raise ValueError(f"Expected 2D matrices of identical shape, got {W0_f.shape} vs {dW_f.shape}")

    U, _S, Vh = torch.linalg.svd(W0_f, full_matrices=False)
    V = Vh.transpose(0, 1)  # [n, d]
    max_d = int(min(W0_f.shape))

    dW_norm_sq = float(torch.sum(dW_f * dW_f).item())
    dW_norm = float(dW_norm_sq ** 0.5)

    # Precompute coordinates in singular bases:
    # ||U_k U_k^T dW||_F^2 = ||U_k^T dW||_F^2 (since U_k has orthonormal columns)
    # ||dW V_k V_k^T||_F^2 = ||dW V_k||_F^2   (since V_k has orthonormal columns)
    # Also <dW, P_k^L dW>_F = ||P_k^L dW||_F^2, so cos(dW, P_k^L dW) = ||P_k^L dW||_F / ||dW||_F!
    # We compute directly via projections to verify exact numerical identity with Eq. (7) and Eq. (8).
    Ut_dW = U.transpose(0, 1) @ dW_f  # [d, n]
    dW_V = dW_f @ V  # [m, d]
    row_energy_L = torch.cumsum(torch.sum(Ut_dW * Ut_dW, dim=1), dim=0)  # [d]
    col_energy_R = torch.cumsum(torch.sum(dW_V * dW_V, dim=0), dim=0)  # [d]

    results: Dict[int, Dict[str, float]] = {}
    for k in k_values:
        k_eff = min(max(int(k), 1), max_d)
        if dW_norm_sq <= eps:
            results[int(k)] = {
                "k_eff": k_eff,
                "r_L": 1.0,
                "r_R": 1.0,
                "sim_L": 0.0,
                "sim_R": 0.0,
            }
            continue

        proj_L_sq = float(row_energy_L[k_eff - 1].item())
        proj_R_sq = float(col_energy_R[k_eff - 1].item())

        # Clamp tiny floating-point drift to [0, dW_norm_sq]
        proj_L_sq = min(max(proj_L_sq, 0.0), dW_norm_sq)
        proj_R_sq = min(max(proj_R_sq, 0.0), dW_norm_sq)

        r_L = (dW_norm_sq - proj_L_sq) / dW_norm_sq
        r_R = (dW_norm_sq - proj_R_sq) / dW_norm_sq

        # Exact cosine similarity: <dW, P dW> / (||dW|| ||P dW||) = ||P dW|| / ||dW||
        # (since P is an orthogonal projection matrix: P^T = P, P^2 = P).
        proj_L_norm = proj_L_sq ** 0.5
        proj_R_norm = proj_R_sq ** 0.5
        sim_L = proj_L_norm / dW_norm if proj_L_norm > eps else 0.0
        sim_R = proj_R_norm / dW_norm if proj_R_norm > eps else 0.0

        results[int(k)] = {
            "k_eff": k_eff,
            "r_L": float(r_L),
            "r_R": float(r_R),
            "sim_L": float(sim_L),
            "sim_R": float(sim_R),
        }

    return results


def extract_attention_deltas_from_sica_state(
    state_dict: Dict[str, torch.Tensor],
    lora_alpha: float = 16.0,
    lora_r: int = 8,
) -> List[Tuple[str, torch.Tensor, torch.Tensor]]:
    """Extract (layer_tag, W0, dW_sica) pairs from a saved `CLIP_LORA_PURE` state_dict."""
    if any(key.endswith(".router_weight") for key in state_dict):
        warnings.warn(
            "MoLR spectral analysis uses only the depth-zero (alpha/r) * B @ A component. "
            "The routed adapter has an input-dependent update.",
            UserWarning,
            stacklevel=2,
        )
    scaling = float(lora_alpha) / float(lora_r)
    pairs: List[Tuple[str, torch.Tensor, torch.Tensor]] = []

    for key, orig_w in state_dict.items():
        # Case 1: standard LoRA or shallow shared-basis parametrization (*.parametrizations.<attr>.original)
        if key.endswith(".original") and ".parametrizations." in key:
            prefix = key[: -len(".original")]
            key_A = f"{prefix}.0.A"
            key_B = f"{prefix}.0.B"
            if key_A in state_dict and key_B in state_dict:
                A = state_dict[key_A].detach().float()
                B = state_dict[key_B].detach().float()
                r_actual = int(A.shape[0])
                scale = float(lora_alpha) / float(r_actual) if r_actual > 0 else scaling
                dW = (B @ A) * scale
                mask_key = f"{prefix}.0.row_mask"
                if mask_key in state_dict and state_dict[mask_key] is not None:
                    dW = dW * state_dict[mask_key].detach().float()
                pairs.append((prefix, orig_w.detach().float(), dW))
                continue

            # Case 1a: EffortSVDParametrization (*.parametrizations.<attr>.0.blocks.{i}.{U_res,S_res,Vh_res})
            effort_b0_u = f"{prefix}.0.blocks.0.U_res"
            if effort_b0_u in state_dict:
                blk_deltas = []
                bi = 0
                while f"{prefix}.0.blocks.{bi}.U_res0" in state_dict:
                    u0 = state_dict[f"{prefix}.0.blocks.{bi}.U_res0"].detach().float()
                    s0 = state_dict[f"{prefix}.0.blocks.{bi}.S_res0"].detach().float()
                    vh0 = state_dict[f"{prefix}.0.blocks.{bi}.Vh_res0"].detach().float()
                    uk = f"{prefix}.0.blocks.{bi}.U_res"
                    if uk in state_dict:
                        u = state_dict[uk].detach().float()
                        s = state_dict[f"{prefix}.0.blocks.{bi}.S_res"].detach().float()
                        vh = state_dict[f"{prefix}.0.blocks.{bi}.Vh_res"].detach().float()
                        blk_deltas.append((u * s.unsqueeze(0)) @ vh - (u0 * s0.unsqueeze(0)) @ vh0)
                    else:
                        blk_deltas.append(torch.zeros((u0.shape[0], vh0.shape[1]), dtype=torch.float32))
                    bi += 1
                if blk_deltas:
                    dW = blk_deltas[0] if len(blk_deltas) == 1 else torch.cat(blk_deltas, dim=0)
                    pairs.append((prefix, orig_w.detach().float(), dW))
                    continue

            # Case 1b: LayerLoopedLoRAParametrization backed by shared_lora_bases
            # Extract block index & projection type from key (e.g. ...resblocks.0.attn.parametrizations.in_proj_weight.original)
            if ".resblocks." in key:
                try:
                    blk_idx = int(key.split(".resblocks.")[1].split(".")[0])
                except ValueError:
                    continue
                is_out = ".out_proj." in key
                proj_tag = "out_proj" if is_out else "in_proj"
                # Count shallow groups from shared_lora_bases keys
                shallow_keys = sorted(
                    k for k in state_dict if k.startswith("shared_lora_bases.shallow_g") and k.endswith(f"_{proj_tag}.A")
                )
                if shallow_keys:
                    n_groups = len(shallow_keys)
                    # Determine number of shallow blocks by counting parametrized resblocks of this proj
                    shallow_blks = sorted(
                        {
                            int(k.split(".resblocks.")[1].split(".")[0])
                            for k in state_dict
                            if ".resblocks." in k
                            and k.endswith(".original")
                            and (".out_proj." in k) == is_out
                        }
                    )
                    n_shallow = max(len(shallow_blks), 1)
                    sg = (blk_idx * n_groups) // n_shallow
                    b_pfx = f"shared_lora_bases.shallow_g{sg}_{proj_tag}"
                    if f"{b_pfx}.A" in state_dict and f"{b_pfx}.B" in state_dict:
                        A = state_dict[f"{b_pfx}.A"].detach().float()
                        B = state_dict[f"{b_pfx}.B"].detach().float()
                        ls_key = f"{prefix}.0.layer_scale"
                        if ls_key in state_dict:
                            A = state_dict[ls_key].detach().float().view(-1, 1) * A
                        r_actual = int(A.shape[0])
                        scale = float(lora_alpha) / float(r_actual) if r_actual > 0 else scaling
                        dW = (B @ A) * scale
                        if f"{b_pfx}.row_mask" in state_dict:
                            dW = dW * state_dict[f"{b_pfx}.row_mask"].detach().float().view(-1, 1)
                        pairs.append((prefix, orig_w.detach().float(), dW))
                        continue
            continue

        # Case 2: Plan A State-Looped LoRA (base_attn + in_proj_lora/out_proj_lora)
        if key.endswith(".base_attn.in_proj_weight"):
            prefix = key[: -len(".base_attn.in_proj_weight")]
            lora_prefix = f"{prefix}.in_proj_lora"
            if f"{prefix}.in_proj_molr.A" in state_dict:
                lora_prefix = f"{prefix}.in_proj_molr"
            if f"{lora_prefix}.A" in state_dict and f"{lora_prefix}.B" in state_dict:
                A = state_dict[f"{lora_prefix}.A"].detach().float()
                B = state_dict[f"{lora_prefix}.B"].detach().float()
                r_actual = int(A.shape[0])
                scale = float(lora_alpha) / float(r_actual) if r_actual > 0 else scaling
                dW = (B @ A) * scale
                if f"{lora_prefix}.row_mask" in state_dict:
                    dW = dW * state_dict[f"{lora_prefix}.row_mask"].detach().float().view(-1, 1)
                pairs.append((lora_prefix, orig_w.detach().float(), dW))
        elif key.endswith(".base_attn.out_proj.weight"):
            prefix = key[: -len(".base_attn.out_proj.weight")]
            lora_prefix = f"{prefix}.out_proj_lora"
            if f"{prefix}.out_proj_molr.A" in state_dict:
                lora_prefix = f"{prefix}.out_proj_molr"
            if f"{lora_prefix}.A" in state_dict and f"{lora_prefix}.B" in state_dict:
                A = state_dict[f"{lora_prefix}.A"].detach().float()
                B = state_dict[f"{lora_prefix}.B"].detach().float()
                r_actual = int(A.shape[0])
                scale = float(lora_alpha) / float(r_actual) if r_actual > 0 else scaling
                dW = (B @ A) * scale
                pairs.append((lora_prefix, orig_w.detach().float(), dW))

        # timm attention uses independent linear wrappers for QKV and output projections.
        elif key.endswith(".base.weight"):
            prefix = key[: -len(".base.weight")]
            molr_prefix = f"{prefix}.molr"
            if f"{molr_prefix}.A" in state_dict and f"{molr_prefix}.B" in state_dict:
                A = state_dict[f"{molr_prefix}.A"].detach().float()
                B = state_dict[f"{molr_prefix}.B"].detach().float()
                dW = (B @ A) * (float(lora_alpha) / A.shape[0])
                mask_key = f"{molr_prefix}.row_mask"
                if mask_key in state_dict:
                    dW = dW * state_dict[mask_key].detach().float().view(-1, 1)
                pairs.append((molr_prefix, orig_w.detach().float(), dW))

    return sorted(pairs, key=lambda item: item[0])


def extract_attention_deltas_from_fft_states(
    base_state_dict: Dict[str, torch.Tensor],
    fft_state_dict: Dict[str, torch.Tensor],
) -> List[Tuple[str, torch.Tensor, torch.Tensor]]:
    """Extract (layer_tag, W0, dW_fft = W_fft - W0) for all visual attention linear weights."""
    pairs: List[Tuple[str, torch.Tensor, torch.Tensor]] = []

    def _lookup(sd: Dict[str, torch.Tensor], k: str) -> Optional[torch.Tensor]:
        if k in sd:
            return sd[k]
        # Handle parametrized original naming or 'model.' prefix mismatch
        if k.startswith("model.") and k[len("model.") :] in sd:
            return sd[k[len("model.") :]]
        if ("model." + k) in sd:
            return sd["model." + k]
        return None

    for k, w_fft in fft_state_dict.items():
        if not ("visual.transformer.resblocks." in k or "blocks." in k):
            continue
        is_attn_weight = (
            k.endswith(".attn.in_proj_weight")
            or k.endswith(".attn.in_proj_weight.original")
            or k.endswith(".attn.out_proj.weight")
            or k.endswith(".attn.out_proj.weight.original")
            or k.endswith(".attn.qkv.weight")
            or k.endswith(".attn.proj.weight")
        )
        if not is_attn_weight:
            continue
        base_key = k.replace(".parametrizations.in_proj_weight.original", ".in_proj_weight")
        base_key = base_key.replace(".parametrizations.weight.original", ".weight")
        w0 = _lookup(base_state_dict, base_key)
        if w0 is None:
            continue
        if w0.shape != w_fft.shape or w0.ndim != 2:
            continue
        dW = w_fft.detach().float() - w0.detach().float()
        pairs.append((base_key, w0.detach().float(), dW))

    return sorted(pairs, key=lambda item: item[0])


def analyze_checkpoint_spectrum(
    layer_pairs: Iterable[Tuple[str, torch.Tensor, torch.Tensor]],
    k_values: Sequence[int] = (1, 4, 8, 16, 32, 64, 128, 256, 512, 768),
) -> Dict[str, object]:
    """Compute per-layer and mean outside energy ratio & cosine similarity across attention matrices."""
    per_layer: Dict[str, Dict[int, Dict[str, float]]] = {}
    agg: Dict[int, Dict[str, List[float]]] = {
        int(k): defaultdict(list) for k in k_values
    }

    for tag, W0, dW in layer_pairs:
        res = compute_layer_spectral_metrics(W0, dW, k_values=k_values)
        per_layer[tag] = res
        for k, vals in res.items():
            for metric_name in ("r_L", "r_R", "sim_L", "sim_R"):
                agg[int(k)][metric_name].append(vals[metric_name])

    mean_over_layers: Dict[int, Dict[str, float]] = {}
    for k in k_values:
        ki = int(k)
        mean_over_layers[ki] = {
            m: float(np.mean(agg[ki][m])) if agg[ki][m] else 0.0
            for m in ("r_L", "r_R", "sim_L", "sim_R")
        }

    return {
        "num_layers": len(per_layer),
        "k_values": [int(k) for k in k_values],
        "mean_over_layers": mean_over_layers,
        "per_layer": per_layer,
    }
