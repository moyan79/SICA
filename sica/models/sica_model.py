"""SICA model (`CLIP_LORA_PURE`) faithfully reproducing arXiv:2602.06676
and extending it with Plan A State-Looped LoRA (`lora_type='loop'`).

Key design (Section 4.2 & Appendix E.1):
  - Frozen CLIP ViT-L/14 visual backbone (W_0) providing the semantic reference manifold.
  - Low-rank adaptation (default r=8, alpha=16) injected into ALL visual self-attention
    linear layers (packed QKV `in_proj` + `out_proj`).
  - `lora_type='standard'`: exact paper/ForensicHub `LoRAParametrization`.
  - `lora_type='loop'` (Plan A): T-step recurrent bottleneck refinement inside each
    LoRA branch while keeping W_0 strictly frozen and non-looped.
  - Linear binary classification head `fc: R^D -> R^1` trained with BCEWithLogitsLoss.
"""

from __future__ import annotations

import contextlib
import math
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parametrize

from .clip_backbone import CLIP_MODEL_FILENAMES, load_clip_backbone
from .lora import (
    LayerLoopedLoRAParametrization,
    LoopedLoRABranch,
    LoopedLoRALinear,
    LoopedLoRAMultiheadAttention,
    LoRAParametrization,
    SharedLoRABasis,
    make_qkv_row_mask,
    parse_qkv_spec,
)
from .effort_svd import EffortSVDParametrization
from .fa_molr import FAMoLRBranch, FAMoLRRoutingState, RecursionGuidedPatchMILHead
from .hydra_lora import HydraCLSRouter, HydraLoRABranch, HydraMultiheadAttention, HydraRoutingState
from .molr import MoLRBranch, MoLRLinear, MoLRMultiheadAttention, MoLRRoutingState
from .multilayer_cls import MultiLayerCLSHead
from .spectral_orth import SpectralOrthogonalRegularizer

CHANNELS: Dict[str, int] = {
    "RN50": 1024,
    "ViT-B/16": 512,
    "ViT-B/32": 512,
    "ViT-L/14": 768,
    "ViT-L/14@336px": 768,
    "ViT-Tiny-Test": 64,
    "vit_large_patch14_dinov2.lvd142m": 1024,
    "vit_large_patch16_siglip_256": 1024,
    "resnet50": 2048,
}


def _set_requires_grad(module: nn.Module, flag: bool) -> None:
    for p in module.parameters():
        p.requires_grad_(flag)


class CLIP_LORA_PURE(nn.Module):
    """SICA model supporting both standard LoRA (exact official parity) and Plan A State-Looped LoRA."""

    def __init__(
        self,
        name: str = "ViT-L/14",
        num_classes: int = 1,
        lora_r: int = 8,
        lora_alpha: float = 16.0,
        lora_qkv: str = "qkv",
        lora_apply_out_proj: bool = True,
        lora_type: str = "standard",  # standard | loop | gated_loop | layer_loop | molr | fa_molr
        loop_steps: int = 3,
        loop_init_gamma: float = 0.1,
        loop_activation: str = "gelu",
        loop_input_injection: bool = True,
        loop_use_norm: bool = True,
        loop_groups: int = 4,
        loop_layer_scale: bool = True,
        tune_mode: str = "lora",
        clip_weight_path: Optional[str] = None,
        clip_cache_dir: Optional[str] = None,
        pretrained: bool = True,
        image_size: int = 224,
        molr_max_steps: int = 2,
        molr_threshold_lr: float = 1e-3,
        fa_shallow_blocks: int = 8,
        fa_shallow_groups: int = 2,
        fa_deep_groups: int = 0,
        fa_conflict_router: bool = True,
        fa_spatial_conv: bool = True,
        fa_anchor_init: float = 0.5,
        fa_global_budget: bool = True,
        fa_shallow_effort: bool = False,
        fa_deep_tail_svd_init: bool = False,
        label_smoothing: float = 0.0,
        use_patch_mil: bool = False,
        patch_mil_topk: int = 16,
        patch_mil_attn_dim: int = 16,
        patch_mil_aux_weight: float = 0.2,
        patch_mil_fusion_init: float = 0.1,
        patch_mil_depth_weight_init: float = 1.0,
        patch_mil_dropout: float = 0.1,
        spectral_orth_weight: float = 0.0,
        spectral_orth_k: int = 64,
        domain_rank_weight: float = 0.0,
        domain_rank_margin: float = 1.5,
        logit_adj_tau: float = 0.0,
        use_multilayer_cls: bool = False,
        multilayer_cls_dropout: float = 0.1,
        hydra_experts: int = 4,
        hydra_shallow_blocks: int = 8,
        hydra_balance_weight: float = 0.01,
        hydra_div_weight: float = 0.05,
        hydra_router_dropout: float = 0.1,
        flat_rho: float = 0.0,
        flat_prob: float = 1.0,
        effort_r: int = 6,
        effort_k_main: int = 256,
        effort_orth_weight: float = 0.1,
        effort_ksv_weight: float = 0.05,
        effort_s_floor: float = 0.05,
        effort_shallow_blocks: int = 0,
        effort_k_main_shallow: int = 0,
        effort_s_floor_shallow: float = 0.0,
        effort_orth_weight_shallow: float = -1.0,
    ):
        super().__init__()
        self.backbone_name = name
        self.num_classes = int(num_classes)
        self.image_size = int(image_size)
        self.is_timm = False

        is_clip_name = (
            name in CLIP_MODEL_FILENAMES
            or name == "ViT-Tiny-Test"
            or (isinstance(name, str) and name.endswith(".pt"))
        )
        if not is_clip_name:
            import timm

            self.is_timm = True
            create_kwargs: Dict[str, Any] = {"pretrained": pretrained, "num_classes": 0}
            if "vit" in name.lower():
                create_kwargs["img_size"] = self.image_size
            self.model = timm.create_model(name, **create_kwargs)
            feat_dim = int(self.model.num_features)
        else:
            self.model = load_clip_backbone(
                name=name,
                clip_weight_path=clip_weight_path,
                clip_cache_dir=clip_cache_dir,
                pretrained=pretrained,
            )
            feat_dim = int(self.model.embed_dim)

        self.feat_dim = feat_dim
        self.fc = nn.Linear(feat_dim, self.num_classes)

        self.lora_r = int(lora_r)
        self.lora_alpha = float(lora_alpha)
        self.lora_apply_out_proj = bool(lora_apply_out_proj)
        self.lora_qkv_str = lora_qkv
        self.lora_qkv_set = parse_qkv_spec(lora_qkv)

        self.lora_type = lora_type.lower().strip()
        if self.lora_type not in {"standard", "loop", "gated_loop", "layer_loop", "molr", "fa_molr", "hydra", "effort"}:
            raise ValueError(
                f"Unknown lora_type={lora_type!r}; expected standard|loop|gated_loop|layer_loop|molr|fa_molr|hydra|effort."
            )
        self.loop_steps = int(loop_steps)
        self.loop_init_gamma = float(loop_init_gamma)
        self.loop_activation = str(loop_activation)
        self.loop_input_injection = bool(loop_input_injection)
        self.loop_use_norm = bool(loop_use_norm)
        self.loop_groups = int(loop_groups)
        self.loop_layer_scale = bool(loop_layer_scale)
        self.molr_max_steps = int(molr_max_steps)
        self.molr_threshold_lr = float(molr_threshold_lr)
        self.fa_shallow_blocks = int(fa_shallow_blocks)
        self.fa_shallow_groups = int(fa_shallow_groups)
        self.fa_deep_groups = int(fa_deep_groups)
        self.fa_conflict_router = bool(fa_conflict_router)
        self.fa_spatial_conv = bool(fa_spatial_conv)
        self.fa_anchor_init = float(fa_anchor_init)
        self.fa_global_budget = bool(fa_global_budget)
        self.fa_shallow_effort = bool(fa_shallow_effort)
        self.fa_deep_tail_svd_init = bool(fa_deep_tail_svd_init)
        if not (0.0 <= float(label_smoothing) < 0.5):
            raise ValueError(f"label_smoothing must be in [0.0, 0.5), got {label_smoothing}")
        self.label_smoothing = float(label_smoothing)
        self.use_patch_mil = bool(use_patch_mil)
        self.patch_mil_topk = int(patch_mil_topk)
        self.patch_mil_attn_dim = int(patch_mil_attn_dim)
        if float(patch_mil_aux_weight) < 0.0:
            raise ValueError(f"patch_mil_aux_weight must be >= 0, got {patch_mil_aux_weight}")
        self.patch_mil_aux_weight = float(patch_mil_aux_weight)
        self.patch_mil_fusion_init = float(patch_mil_fusion_init)
        self.patch_mil_depth_weight_init = float(patch_mil_depth_weight_init)
        self.patch_mil_dropout = float(patch_mil_dropout)
        if float(spectral_orth_weight) < 0.0:
            raise ValueError(f"spectral_orth_weight must be >= 0, got {spectral_orth_weight}")
        self.spectral_orth_weight = float(spectral_orth_weight)
        self.spectral_orth_k = int(spectral_orth_k)
        if float(domain_rank_weight) < 0.0:
            raise ValueError(f"domain_rank_weight must be >= 0, got {domain_rank_weight}")
        self.domain_rank_weight = float(domain_rank_weight)
        self.domain_rank_margin = float(domain_rank_margin)
        self.logit_adj_tau = float(logit_adj_tau)
        self.use_multilayer_cls = bool(use_multilayer_cls)
        self.multilayer_cls_dropout = float(multilayer_cls_dropout)
        self.hydra_experts = int(hydra_experts)
        self.hydra_shallow_blocks = int(hydra_shallow_blocks)
        self.hydra_balance_weight = float(hydra_balance_weight)
        self.hydra_div_weight = float(hydra_div_weight)
        self.hydra_router_dropout = float(hydra_router_dropout)
        if float(flat_rho) < 0.0:
            raise ValueError(f"flat_rho must be >= 0, got {flat_rho}")
        if not (0.0 <= float(flat_prob) <= 1.0):
            raise ValueError(f"flat_prob must be in [0, 1], got {flat_prob}")
        self.flat_rho = float(flat_rho)
        self.flat_prob = float(flat_prob)
        self.effort_r = int(effort_r)
        self.effort_k_main = int(effort_k_main)
        if float(effort_orth_weight) < 0.0:
            raise ValueError(f"effort_orth_weight must be >= 0, got {effort_orth_weight}")
        if float(effort_ksv_weight) < 0.0:
            raise ValueError(f"effort_ksv_weight must be >= 0, got {effort_ksv_weight}")
        self.effort_orth_weight = float(effort_orth_weight)
        self.effort_ksv_weight = float(effort_ksv_weight)
        self.effort_s_floor = float(effort_s_floor)
        self.effort_shallow_blocks = int(effort_shallow_blocks)
        self.effort_k_main_shallow = int(effort_k_main_shallow)
        self.effort_s_floor_shallow = float(effort_s_floor_shallow)
        self.effort_orth_weight_shallow = float(effort_orth_weight_shallow)
        self._last_effort_stats: Optional[Dict[str, Any]] = None
        self.hydra_routing: Optional[HydraRoutingState] = (
            HydraRoutingState(self.hydra_experts) if self.lora_type == "hydra" else None
        )
        self._hydra_routers: List[HydraCLSRouter] = []
        self._last_hydra_stats: Optional[Dict[str, Any]] = None
        if self.use_multilayer_cls:
            blocks = self._find_transformer_blocks()
            n_layers = len(blocks) if blocks is not None else 1
            self.multilayer_cls_head: Optional[MultiLayerCLSHead] = MultiLayerCLSHead(
                feat_dim=self.feat_dim,
                num_layers=n_layers,
                dropout=self.multilayer_cls_dropout,
            )
        else:
            self.multilayer_cls_head = None
        self.spectral_orth_reg: Optional[SpectralOrthogonalRegularizer] = None
        self._last_orth_stats: Optional[Dict[str, float]] = None

        if self.use_patch_mil:
            self.patch_mil_head: Optional[RecursionGuidedPatchMILHead] = RecursionGuidedPatchMILHead(
                feat_dim=self.feat_dim,
                num_classes=self.num_classes,
                top_k=self.patch_mil_topk,
                attn_dim=self.patch_mil_attn_dim,
                depth_weight_init=self.patch_mil_depth_weight_init,
                fusion_init=self.patch_mil_fusion_init,
                dropout=self.patch_mil_dropout,
            )
        else:
            self.patch_mil_head = None

        if self.lora_type == "molr":
            self.molr_routing: Optional[Union[MoLRRoutingState, FAMoLRRoutingState]] = MoLRRoutingState(
                self.molr_max_steps, self.molr_threshold_lr
            )
        elif self.lora_type == "fa_molr":
            self.molr_routing = FAMoLRRoutingState(
                self.molr_max_steps, self.molr_threshold_lr, global_budget=self.fa_global_budget
            )
            self.molr_routing.collect_patch_depth = self.use_patch_mil
        else:
            self.molr_routing = None

        self.shared_lora_bases = nn.ModuleDict()
        self._lora_params: List[
            Union[LoRAParametrization, LayerLoopedLoRAParametrization, LoopedLoRABranch, MoLRBranch, FAMoLRBranch]
        ] = []
        self._lora_records: List[
            Tuple[
                str,
                nn.Module,
                str,
                Union[LoRAParametrization, LayerLoopedLoRAParametrization, LoopedLoRABranch, MoLRBranch, FAMoLRBranch],
            ]
        ] = []
        if tune_mode.lower().strip() == "lora" or self.lora_r > 0:
            if self.lora_type == "standard":
                self._inject_standard_lora_into_visual_attention()
            elif self.lora_type == "layer_loop":
                self._inject_layer_loop_lora_into_visual_attention()
            elif self.lora_type == "molr":
                self._inject_molr_into_visual_attention()
            elif self.lora_type == "fa_molr":
                self._inject_fa_molr_into_visual_attention()
            elif self.lora_type == "hydra":
                self._inject_hydra_into_visual_attention()
            elif self.lora_type == "effort":
                self._inject_effort_into_visual_attention()
            else:
                self._inject_looped_lora_into_visual_attention()

        self._has_effort_modules = any(
            isinstance(lp, EffortSVDParametrization) for lp in self._lora_params
        )

        self.tune_mode: str = ""
        self.set_tune_mode(tune_mode)

        if self.spectral_orth_weight > 0.0 and len(self._lora_records) > 0:
            self._init_spectral_orth_regularizer()

    def _find_transformer_blocks(self) -> Optional[nn.ModuleList | nn.Sequential]:
        if hasattr(self.model, "visual"):
            visual = getattr(self.model, "visual", None)
            if hasattr(visual, "transformer") and hasattr(visual.transformer, "resblocks"):
                return visual.transformer.resblocks
        elif hasattr(self.model, "blocks"):
            return self.model.blocks
        return None

    def _make_loop_branch(
        self,
        out_features: int,
        in_features: int,
        row_mask: Optional[torch.Tensor],
    ) -> LoopedLoRABranch:
        return LoopedLoRABranch(
            out_features=out_features,
            in_features=in_features,
            r=self.lora_r,
            alpha=self.lora_alpha,
            loop_steps=self.loop_steps,
            loop_init_gamma=self.loop_init_gamma,
            loop_activation=self.loop_activation,
            loop_input_injection=self.loop_input_injection,
            loop_use_norm=self.loop_use_norm,
            loop_gated=(self.lora_type == "gated_loop"),
            row_mask=row_mask,
        )

    def _inject_standard_lora_into_visual_attention(self) -> None:
        blocks = self._find_transformer_blocks()
        if blocks is None:
            return

        for li, blk in enumerate(blocks):
            layer_id = li + 1
            attn_layer = getattr(blk, "attn", None)
            if attn_layer is None:
                continue

            if isinstance(attn_layer, nn.MultiheadAttention):
                if hasattr(attn_layer, "in_proj_weight") and attn_layer.in_proj_weight is not None:
                    out_features, in_features = attn_layer.in_proj_weight.shape
                    row_mask = make_qkv_row_mask(out_features, self.lora_qkv_set)
                    lp = LoRAParametrization(
                        out_features=out_features,
                        in_features=in_features,
                        r=self.lora_r,
                        alpha=self.lora_alpha,
                        row_mask=row_mask,
                        flat_rho=self.flat_rho,
                        flat_prob=self.flat_prob,
                    )
                    lp.layer_id = layer_id
                    lp.lora_name = "in_proj_weight"
                    parametrize.register_parametrization(attn_layer, "in_proj_weight", lp)
                    self._lora_params.append(lp)
                    self._lora_records.append(
                        (f"block{layer_id:02d}.in_proj_weight", attn_layer, "in_proj_weight", lp)
                    )

                if self.lora_apply_out_proj and hasattr(attn_layer, "out_proj"):
                    target_out = attn_layer.out_proj
                    lp_out = LoRAParametrization(
                        out_features=target_out.out_features,
                        in_features=target_out.in_features,
                        r=self.lora_r,
                        alpha=self.lora_alpha,
                        row_mask=None,
                        flat_rho=self.flat_rho,
                        flat_prob=self.flat_prob,
                    )
                    lp_out.layer_id = layer_id
                    lp_out.lora_name = "out_proj.weight"
                    parametrize.register_parametrization(target_out, "weight", lp_out)
                    self._lora_params.append(lp_out)
                    self._lora_records.append(
                        (f"block{layer_id:02d}.out_proj.weight", target_out, "weight", lp_out)
                    )

            elif hasattr(attn_layer, "qkv") and isinstance(attn_layer.qkv, nn.Linear):
                target_linear = attn_layer.qkv
                row_mask = make_qkv_row_mask(target_linear.out_features, self.lora_qkv_set)
                lp = LoRAParametrization(
                    out_features=target_linear.out_features,
                    in_features=target_linear.in_features,
                    r=self.lora_r,
                    alpha=self.lora_alpha,
                    row_mask=row_mask,
                    flat_rho=self.flat_rho,
                    flat_prob=self.flat_prob,
                )
                lp.layer_id = layer_id
                lp.lora_name = "qkv.weight"
                parametrize.register_parametrization(target_linear, "weight", lp)
                self._lora_params.append(lp)
                self._lora_records.append(
                    (f"block{layer_id:02d}.qkv.weight", target_linear, "weight", lp)
                )

                if self.lora_apply_out_proj and hasattr(attn_layer, "proj") and isinstance(attn_layer.proj, nn.Linear):
                    target_proj = attn_layer.proj
                    lp_proj = LoRAParametrization(
                        out_features=target_proj.out_features,
                        in_features=target_proj.in_features,
                        r=self.lora_r,
                        alpha=self.lora_alpha,
                        row_mask=None,
                        flat_rho=self.flat_rho,
                        flat_prob=self.flat_prob,
                    )
                    lp_proj.layer_id = layer_id
                    lp_proj.lora_name = "proj.weight"
                    parametrize.register_parametrization(target_proj, "weight", lp_proj)
                    self._lora_params.append(lp_proj)
                    self._lora_records.append(
                        (f"block{layer_id:02d}.proj.weight", target_proj, "weight", lp_proj)
                    )

    def _inject_effort_into_visual_attention(self) -> None:
        """Inject Effort (ICML 2025 Oral) SVD residual subspace orthogonal parametrization.

        Supports optional Hierarchical Spectral-Stiffness (`effort_shallow_blocks > 0`):
          - Shallow blocks (1..effort_shallow_blocks) use lighter spectral stiffness
            (`effort_k_main_shallow`, `effort_s_floor_shallow`, `effort_orth_weight_shallow`)
            for low-level Doc/Deepfake adaptation.
          - Mid-deep blocks use stronger principal-subspace protection (`effort_k_main`,
            `effort_s_floor`, `effort_orth_weight`) to preserve CLIP's global semantic manifold
            for IMDL and unseen AIGC/Other OOD generalization.
        """
        blocks = self._find_transformer_blocks()
        if blocks is None:
            return

        for li, blk in enumerate(blocks):
            layer_id = li + 1
            attn_layer = getattr(blk, "attn", None)
            if attn_layer is None:
                continue

            is_shallow = self.effort_shallow_blocks > 0 and layer_id <= self.effort_shallow_blocks
            k_main_l = (
                self.effort_k_main_shallow
                if (is_shallow and self.effort_k_main_shallow > 0)
                else self.effort_k_main
            )
            s_floor_l = (
                self.effort_s_floor_shallow
                if (is_shallow and self.effort_s_floor_shallow > 0.0)
                else self.effort_s_floor
            )
            orth_w_l = (
                self.effort_orth_weight_shallow
                if (is_shallow and self.effort_orth_weight_shallow >= 0.0)
                else self.effort_orth_weight
            )

            if isinstance(attn_layer, nn.MultiheadAttention):
                if hasattr(attn_layer, "in_proj_weight") and attn_layer.in_proj_weight is not None:
                    ep = EffortSVDParametrization(
                        weight_init=attn_layer.in_proj_weight.detach(),
                        r_res=self.effort_r,
                        k_main=k_main_l,
                        s_floor=s_floor_l,
                        split_qkv=True,
                        qkv_set=self.lora_qkv_set,
                    )
                    ep.layer_id = layer_id
                    ep.lora_name = "in_proj_weight"
                    ep.effort_orth_weight = orth_w_l
                    parametrize.register_parametrization(attn_layer, "in_proj_weight", ep)
                    self._lora_params.append(ep)
                    self._lora_records.append(
                        (f"block{layer_id:02d}.in_proj_weight", attn_layer, "in_proj_weight", ep)
                    )

                if self.lora_apply_out_proj and hasattr(attn_layer, "out_proj"):
                    target_out = attn_layer.out_proj
                    ep_out = EffortSVDParametrization(
                        weight_init=target_out.weight.detach(),
                        r_res=self.effort_r,
                        k_main=k_main_l,
                        s_floor=s_floor_l,
                        split_qkv=False,
                    )
                    ep_out.layer_id = layer_id
                    ep_out.lora_name = "out_proj.weight"
                    ep_out.effort_orth_weight = orth_w_l
                    parametrize.register_parametrization(target_out, "weight", ep_out)
                    self._lora_params.append(ep_out)
                    self._lora_records.append(
                        (f"block{layer_id:02d}.out_proj.weight", target_out, "weight", ep_out)
                    )

            elif hasattr(attn_layer, "qkv") and isinstance(attn_layer.qkv, nn.Linear):
                target_linear = attn_layer.qkv
                ep = EffortSVDParametrization(
                    weight_init=target_linear.weight.detach(),
                    r_res=self.effort_r,
                    k_main=k_main_l,
                    s_floor=s_floor_l,
                    split_qkv=True,
                    qkv_set=self.lora_qkv_set,
                )
                ep.layer_id = layer_id
                ep.lora_name = "qkv.weight"
                ep.effort_orth_weight = orth_w_l
                parametrize.register_parametrization(target_linear, "weight", ep)
                self._lora_params.append(ep)
                self._lora_records.append(
                    (f"block{layer_id:02d}.qkv.weight", target_linear, "weight", ep)
                )

                if self.lora_apply_out_proj and hasattr(attn_layer, "proj") and isinstance(attn_layer.proj, nn.Linear):
                    target_proj = attn_layer.proj
                    ep_proj = EffortSVDParametrization(
                        weight_init=target_proj.weight.detach(),
                        r_res=self.effort_r,
                        k_main=k_main_l,
                        s_floor=s_floor_l,
                        split_qkv=False,
                    )
                    ep_proj.layer_id = layer_id
                    ep_proj.lora_name = "proj.weight"
                    ep_proj.effort_orth_weight = orth_w_l
                    parametrize.register_parametrization(target_proj, "weight", ep_proj)
                    self._lora_params.append(ep_proj)
                    self._lora_records.append(
                        (f"block{layer_id:02d}.proj.weight", target_proj, "weight", ep_proj)
                    )

    def _inject_layer_loop_lora_into_visual_attention(self) -> None:
        """Inject Plan B Weight-Tied Layer-Looped LoRA across `loop_groups` depth stages."""
        blocks = self._find_transformer_blocks()
        if blocks is None:
            return
        num_blocks = len(blocks)
        num_groups = min(max(self.loop_groups, 1), max(num_blocks, 1))

        def _get_or_create_basis(key: str, out_f: int, in_f: int, row_mask: Optional[torch.Tensor]) -> SharedLoRABasis:
            if key not in self.shared_lora_bases:
                self.shared_lora_bases[key] = SharedLoRABasis(
                    out_features=out_f,
                    in_features=in_f,
                    r=self.lora_r,
                    alpha=self.lora_alpha,
                    row_mask=row_mask,
                )
            return self.shared_lora_bases[key]

        for li, blk in enumerate(blocks):
            layer_id = li + 1
            group_id = (li * num_groups) // num_blocks
            attn_layer = getattr(blk, "attn", None)
            if attn_layer is None:
                continue

            if isinstance(attn_layer, nn.MultiheadAttention):
                if hasattr(attn_layer, "in_proj_weight") and attn_layer.in_proj_weight is not None:
                    out_f, in_f = attn_layer.in_proj_weight.shape
                    row_mask = make_qkv_row_mask(out_f, self.lora_qkv_set)
                    basis = _get_or_create_basis(f"g{group_id}_in_proj", out_f, in_f, row_mask)
                    lp = LayerLoopedLoRAParametrization(basis, use_layer_scale=self.loop_layer_scale)
                    lp.layer_id = layer_id
                    lp.group_id = group_id
                    lp.lora_name = "in_proj_weight"
                    parametrize.register_parametrization(attn_layer, "in_proj_weight", lp)
                    self._lora_params.append(lp)
                    self._lora_records.append(
                        (f"block{layer_id:02d}.in_proj_weight", attn_layer, "in_proj_weight", lp)
                    )

                if self.lora_apply_out_proj and hasattr(attn_layer, "out_proj"):
                    target_out = attn_layer.out_proj
                    basis_out = _get_or_create_basis(
                        f"g{group_id}_out_proj", target_out.out_features, target_out.in_features, None
                    )
                    lp_out = LayerLoopedLoRAParametrization(basis_out, use_layer_scale=self.loop_layer_scale)
                    lp_out.layer_id = layer_id
                    lp_out.group_id = group_id
                    lp_out.lora_name = "out_proj.weight"
                    parametrize.register_parametrization(target_out, "weight", lp_out)
                    self._lora_params.append(lp_out)
                    self._lora_records.append(
                        (f"block{layer_id:02d}.out_proj.weight", target_out, "weight", lp_out)
                    )

            elif hasattr(attn_layer, "qkv") and isinstance(attn_layer.qkv, nn.Linear):
                target_linear = attn_layer.qkv
                row_mask = make_qkv_row_mask(target_linear.out_features, self.lora_qkv_set)
                basis = _get_or_create_basis(
                    f"g{group_id}_qkv", target_linear.out_features, target_linear.in_features, row_mask
                )
                lp = LayerLoopedLoRAParametrization(basis, use_layer_scale=self.loop_layer_scale)
                lp.layer_id = layer_id
                lp.group_id = group_id
                lp.lora_name = "qkv.weight"
                parametrize.register_parametrization(target_linear, "weight", lp)
                self._lora_params.append(lp)
                self._lora_records.append(
                    (f"block{layer_id:02d}.qkv.weight", target_linear, "weight", lp)
                )

                if self.lora_apply_out_proj and hasattr(attn_layer, "proj") and isinstance(attn_layer.proj, nn.Linear):
                    target_proj = attn_layer.proj
                    basis_p = _get_or_create_basis(
                        f"g{group_id}_proj", target_proj.out_features, target_proj.in_features, None
                    )
                    lp_proj = LayerLoopedLoRAParametrization(basis_p, use_layer_scale=self.loop_layer_scale)
                    lp_proj.layer_id = layer_id
                    lp_proj.group_id = group_id
                    lp_proj.lora_name = "proj.weight"
                    parametrize.register_parametrization(target_proj, "weight", lp_proj)
                    self._lora_params.append(lp_proj)
                    self._lora_records.append(
                        (f"block{layer_id:02d}.proj.weight", target_proj, "weight", lp_proj)
                    )

    def _inject_effort_into_visual_attention(self) -> None:
        """Inject Effort (ICML 2025 Oral) SVD residual subspace orthogonal parametrization.

        Supports optional Hierarchical Spectral-Stiffness (`effort_shallow_blocks > 0`):
          - Shallow blocks (1..effort_shallow_blocks) use lighter spectral stiffness
            (`effort_k_main_shallow`, `effort_s_floor_shallow`, `effort_orth_weight_shallow`)
            for low-level Doc/Deepfake adaptation.
          - Mid-deep blocks use stronger principal-subspace protection (`effort_k_main`,
            `effort_s_floor`, `effort_orth_weight`) to preserve CLIP's global semantic manifold
            for IMDL and unseen AIGC/Other OOD generalization.
        """
        blocks = self._find_transformer_blocks()
        if blocks is None:
            return

        for li, blk in enumerate(blocks):
            layer_id = li + 1
            attn_layer = getattr(blk, "attn", None)
            if attn_layer is None:
                continue

            is_shallow = self.effort_shallow_blocks > 0 and layer_id <= self.effort_shallow_blocks
            k_main_l = (
                self.effort_k_main_shallow
                if (is_shallow and self.effort_k_main_shallow > 0)
                else self.effort_k_main
            )
            s_floor_l = (
                self.effort_s_floor_shallow
                if (is_shallow and self.effort_s_floor_shallow > 0.0)
                else self.effort_s_floor
            )
            orth_w_l = (
                self.effort_orth_weight_shallow
                if (is_shallow and self.effort_orth_weight_shallow >= 0.0)
                else self.effort_orth_weight
            )

            if isinstance(attn_layer, nn.MultiheadAttention):
                if hasattr(attn_layer, "in_proj_weight") and attn_layer.in_proj_weight is not None:
                    ep = EffortSVDParametrization(
                        weight_init=attn_layer.in_proj_weight.detach(),
                        r_res=self.effort_r,
                        k_main=k_main_l,
                        s_floor=s_floor_l,
                        split_qkv=True,
                        qkv_set=self.lora_qkv_set,
                    )
                    ep.layer_id = layer_id
                    ep.lora_name = "in_proj_weight"
                    ep.effort_orth_weight = orth_w_l
                    parametrize.register_parametrization(attn_layer, "in_proj_weight", ep)
                    self._lora_params.append(ep)
                    self._lora_records.append(
                        (f"block{layer_id:02d}.in_proj_weight", attn_layer, "in_proj_weight", ep)
                    )

                if self.lora_apply_out_proj and hasattr(attn_layer, "out_proj"):
                    target_out = attn_layer.out_proj
                    ep_out = EffortSVDParametrization(
                        weight_init=target_out.weight.detach(),
                        r_res=self.effort_r,
                        k_main=k_main_l,
                        s_floor=s_floor_l,
                        split_qkv=False,
                    )
                    ep_out.layer_id = layer_id
                    ep_out.lora_name = "out_proj.weight"
                    ep_out.effort_orth_weight = orth_w_l
                    parametrize.register_parametrization(target_out, "weight", ep_out)
                    self._lora_params.append(ep_out)
                    self._lora_records.append(
                        (f"block{layer_id:02d}.out_proj.weight", target_out, "weight", ep_out)
                    )

            elif hasattr(attn_layer, "qkv") and isinstance(attn_layer.qkv, nn.Linear):
                target_linear = attn_layer.qkv
                ep = EffortSVDParametrization(
                    weight_init=target_linear.weight.detach(),
                    r_res=self.effort_r,
                    k_main=k_main_l,
                    s_floor=s_floor_l,
                    split_qkv=True,
                    qkv_set=self.lora_qkv_set,
                )
                ep.layer_id = layer_id
                ep.lora_name = "qkv.weight"
                ep.effort_orth_weight = orth_w_l
                parametrize.register_parametrization(target_linear, "weight", ep)
                self._lora_params.append(ep)
                self._lora_records.append(
                    (f"block{layer_id:02d}.qkv.weight", target_linear, "weight", ep)
                )

                if self.lora_apply_out_proj and hasattr(attn_layer, "proj") and isinstance(attn_layer.proj, nn.Linear):
                    target_proj = attn_layer.proj
                    ep_proj = EffortSVDParametrization(
                        weight_init=target_proj.weight.detach(),
                        r_res=self.effort_r,
                        k_main=k_main_l,
                        s_floor=s_floor_l,
                        split_qkv=False,
                    )
                    ep_proj.layer_id = layer_id
                    ep_proj.lora_name = "proj.weight"
                    ep_proj.effort_orth_weight = orth_w_l
                    parametrize.register_parametrization(target_proj, "weight", ep_proj)
                    self._lora_params.append(ep_proj)
                    self._lora_records.append(
                        (f"block{layer_id:02d}.proj.weight", target_proj, "weight", ep_proj)
                    )

    def _inject_looped_lora_into_visual_attention(self) -> None:
        """Inject Plan A State-Looped LoRA into every visual attention QKV and out_proj."""
        blocks = self._find_transformer_blocks()
        if blocks is None:
            return

        for li, blk in enumerate(blocks):
            layer_id = li + 1
            attn_layer = getattr(blk, "attn", None)
            if attn_layer is None:
                continue

            if isinstance(attn_layer, nn.MultiheadAttention):
                in_lora = None
                out_lora = None
                if hasattr(attn_layer, "in_proj_weight") and attn_layer.in_proj_weight is not None:
                    out_f, in_f = attn_layer.in_proj_weight.shape
                    row_mask = make_qkv_row_mask(out_f, self.lora_qkv_set)
                    in_lora = self._make_loop_branch(out_f, in_f, row_mask)
                    in_lora.layer_id = layer_id
                    in_lora.lora_name = "in_proj_weight"
                    self._lora_params.append(in_lora)
                    self._lora_records.append(
                        (f"block{layer_id:02d}.in_proj_weight", attn_layer, "in_proj_weight", in_lora)
                    )

                if self.lora_apply_out_proj and hasattr(attn_layer, "out_proj"):
                    target_out = attn_layer.out_proj
                    out_lora = self._make_loop_branch(target_out.out_features, target_out.in_features, None)
                    out_lora.layer_id = layer_id
                    out_lora.lora_name = "out_proj.weight"
                    self._lora_params.append(out_lora)
                    self._lora_records.append(
                        (f"block{layer_id:02d}.out_proj.weight", target_out, "weight", out_lora)
                    )

                blk.attn = LoopedLoRAMultiheadAttention(
                    base_attn=attn_layer,
                    in_proj_lora=in_lora,
                    out_proj_lora=out_lora,
                )

            elif hasattr(attn_layer, "qkv") and isinstance(attn_layer.qkv, nn.Linear):
                target_linear = attn_layer.qkv
                row_mask = make_qkv_row_mask(target_linear.out_features, self.lora_qkv_set)
                qkv_lora = self._make_loop_branch(target_linear.out_features, target_linear.in_features, row_mask)
                qkv_lora.layer_id = layer_id
                qkv_lora.lora_name = "qkv.weight"
                attn_layer.qkv = LoopedLoRALinear(target_linear, qkv_lora)
                self._lora_params.append(qkv_lora)
                self._lora_records.append(
                    (f"block{layer_id:02d}.qkv.weight", target_linear, "weight", qkv_lora)
                )

                if self.lora_apply_out_proj and hasattr(attn_layer, "proj") and isinstance(attn_layer.proj, nn.Linear):
                    target_proj = attn_layer.proj
                    proj_lora = self._make_loop_branch(target_proj.out_features, target_proj.in_features, None)
                    proj_lora.layer_id = layer_id
                    proj_lora.lora_name = "proj.weight"
                    attn_layer.proj = LoopedLoRALinear(target_proj, proj_lora)
                    self._lora_params.append(proj_lora)
                    self._lora_records.append(
                        (f"block{layer_id:02d}.proj.weight", target_proj, "weight", proj_lora)
                    )

    def _inject_molr_into_visual_attention(self) -> None:
        """Add independent MoLR branches to visual attention projections."""
        blocks = self._find_transformer_blocks()
        if blocks is None:
            raise ValueError(f"MoLR requires a transformer backbone, got {self.backbone_name!r}.")

        targets = []
        for index, block in enumerate(blocks):
            attn = getattr(block, "attn", None)
            if isinstance(attn, nn.MultiheadAttention):
                targets.append((index + 1, block, attn))
            elif hasattr(attn, "qkv") and isinstance(attn.qkv, nn.Linear):
                targets.append((index + 1, block, attn))
            else:
                raise ValueError(f"Unsupported MoLR attention in visual block {index + 1}.")

        num_routes = len(targets) * (2 if self.lora_apply_out_proj else 1)
        self.molr_routing.configure_routes(num_routes)

        def make_branch(layer_id, out_features, in_features, row_mask, module, attr, name):
            branch = MoLRBranch(
                out_features=out_features,
                in_features=in_features,
                routing_state=self.molr_routing,
                route_index=len(self._lora_params),
                r=self.lora_r,
                alpha=self.lora_alpha,
                row_mask=row_mask,
            )
            branch.layer_id = layer_id
            branch.lora_name = name
            self._lora_params.append(branch)
            self._lora_records.append((f"block{layer_id:02d}.{name}", module, attr, branch))
            return branch

        for layer_id, block, attn in targets:
            if isinstance(attn, nn.MultiheadAttention):
                out_features, in_features = attn.in_proj_weight.shape
                in_branch = make_branch(
                    layer_id, out_features, in_features,
                    make_qkv_row_mask(out_features, self.lora_qkv_set),
                    attn, "in_proj_weight", "in_proj_weight",
                )
                out_branch = None
                if self.lora_apply_out_proj:
                    projection = attn.out_proj
                    out_branch = make_branch(
                        layer_id, projection.out_features, projection.in_features,
                        None, projection, "weight", "out_proj.weight",
                    )
                block.attn = MoLRMultiheadAttention(attn, in_branch, out_branch)
            else:
                projection = attn.qkv
                branch = make_branch(
                    layer_id, projection.out_features, projection.in_features,
                    make_qkv_row_mask(projection.out_features, self.lora_qkv_set),
                    projection, "weight", "qkv.weight",
                )
                attn.qkv = MoLRLinear(projection, branch)
                if self.lora_apply_out_proj:
                    projection = attn.proj
                    branch = make_branch(
                        layer_id, projection.out_features, projection.in_features,
                        None, projection, "weight", "proj.weight",
                    )
                    attn.proj = MoLRLinear(projection, branch)

    def _inject_fa_molr_into_visual_attention(self) -> None:
        """Inject FA-MoLR: shallow weight-tied linear LoRA bases + mid-deep forensics-aware recursive branches."""
        blocks = self._find_transformer_blocks()
        if blocks is None:
            raise ValueError(f"FA-MoLR requires a transformer backbone, got {self.backbone_name!r}.")

        targets = []
        for index, block in enumerate(blocks):
            attn = getattr(block, "attn", None)
            if isinstance(attn, nn.MultiheadAttention) or (hasattr(attn, "qkv") and isinstance(attn.qkv, nn.Linear)):
                targets.append((index, index + 1, block, attn))
            else:
                raise ValueError(f"Unsupported FA-MoLR attention in visual block {index + 1}.")

        num_blocks = len(targets)
        n_shallow = min(max(self.fa_shallow_blocks, 0), max(num_blocks - 1, 0))
        n_deep = num_blocks - n_shallow
        per_block_routes = 2 if self.lora_apply_out_proj else 1
        self.molr_routing.configure_routes(n_deep * per_block_routes)

        def _get_or_create_basis(key: str, out_f: int, in_f: int, row_mask: Optional[torch.Tensor]) -> SharedLoRABasis:
            if key not in self.shared_lora_bases:
                self.shared_lora_bases[key] = SharedLoRABasis(
                    out_features=out_f,
                    in_features=in_f,
                    r=self.lora_r,
                    alpha=self.lora_alpha,
                    row_mask=row_mask,
                )
            return self.shared_lora_bases[key]

        route_cursor = 0

        def _init_branch_tail_svd(branch: FAMoLRBranch, w0: torch.Tensor) -> None:
            if not self.fa_deep_tail_svd_init or branch.A is None:
                return
            with torch.no_grad():
                _u, _s, vh = torch.linalg.svd(w0.detach().to(dtype=torch.float32, device="cpu"), full_matrices=False)
                r_eff = min(int(branch.r), int(vh.shape[0]))
                tail = vh[-r_eff:, :].contiguous()
                # Match Kaiming-uniform(a=sqrt(5)) row L2 norm (1 / sqrt(3)) while starting 100%
                # orthogonal to CLIP's top principal right singular subspace.
                tail = tail / math.sqrt(3.0)
                if r_eff < branch.r:
                    branch.A[:r_eff].copy_(tail.to(device=branch.A.device, dtype=branch.A.dtype))
                else:
                    branch.A.copy_(tail.to(device=branch.A.device, dtype=branch.A.dtype))

        def _make_fa_branch(
            layer_id: int,
            out_f: int,
            in_f: int,
            row_mask: Optional[torch.Tensor],
            module: nn.Module,
            attr: str,
            name: str,
            shared_basis: Optional[SharedLoRABasis],
            w0_init: Optional[torch.Tensor] = None,
        ) -> FAMoLRBranch:
            nonlocal route_cursor
            branch = FAMoLRBranch(
                out_features=out_f,
                in_features=in_f,
                routing_state=self.molr_routing,
                route_index=route_cursor,
                r=self.lora_r,
                alpha=self.lora_alpha,
                row_mask=None if shared_basis is not None else row_mask,
                shared_basis=shared_basis,
                use_conflict_router=self.fa_conflict_router,
                use_spatial_conv=self.fa_spatial_conv,
                anchor_init=self.fa_anchor_init,
            )
            if w0_init is not None:
                _init_branch_tail_svd(branch, w0_init)
            route_cursor += 1
            branch.layer_id = layer_id
            branch.lora_name = name
            self._lora_params.append(branch)
            self._lora_records.append((f"block{layer_id:02d}.{name}", module, attr, branch))
            return branch

        shallow_groups = min(max(self.fa_shallow_groups, 1), max(n_shallow, 1)) if n_shallow > 0 else 0
        deep_groups = min(self.fa_deep_groups, max(n_deep, 1)) if self.fa_deep_groups > 0 else 0

        for idx, layer_id, block, attn in targets:
            if idx < n_shallow:
                if self.fa_shallow_effort:
                    # Shallow stage: high-stiffness Effort SVD residual subspace protecting low-level CLIP invariance
                    if isinstance(attn, nn.MultiheadAttention):
                        ep = EffortSVDParametrization(
                            weight_init=attn.in_proj_weight.detach(),
                            r_res=self.effort_r,
                            k_main=self.effort_k_main,
                            s_floor=self.effort_s_floor,
                            split_qkv=True,
                            qkv_set=self.lora_qkv_set,
                        )
                        ep.layer_id = layer_id
                        ep.lora_name = "in_proj_weight"
                        ep.effort_orth_weight = self.effort_orth_weight
                        parametrize.register_parametrization(attn, "in_proj_weight", ep)
                        self._lora_params.append(ep)
                        self._lora_records.append((f"block{layer_id:02d}.in_proj_weight", attn, "in_proj_weight", ep))

                        if self.lora_apply_out_proj and hasattr(attn, "out_proj"):
                            target_out = attn.out_proj
                            ep_out = EffortSVDParametrization(
                                weight_init=target_out.weight.detach(),
                                r_res=self.effort_r,
                                k_main=self.effort_k_main,
                                s_floor=self.effort_s_floor,
                                split_qkv=False,
                            )
                            ep_out.layer_id = layer_id
                            ep_out.lora_name = "out_proj.weight"
                            ep_out.effort_orth_weight = self.effort_orth_weight
                            parametrize.register_parametrization(target_out, "weight", ep_out)
                            self._lora_params.append(ep_out)
                            self._lora_records.append(
                                (f"block{layer_id:02d}.out_proj.weight", target_out, "weight", ep_out)
                            )
                    else:
                        target_qkv = attn.qkv
                        ep = EffortSVDParametrization(
                            weight_init=target_qkv.weight.detach(),
                            r_res=self.effort_r,
                            k_main=self.effort_k_main,
                            s_floor=self.effort_s_floor,
                            split_qkv=True,
                            qkv_set=self.lora_qkv_set,
                        )
                        ep.layer_id = layer_id
                        ep.lora_name = "qkv.weight"
                        ep.effort_orth_weight = self.effort_orth_weight
                        parametrize.register_parametrization(target_qkv, "weight", ep)
                        self._lora_params.append(ep)
                        self._lora_records.append((f"block{layer_id:02d}.qkv.weight", target_qkv, "weight", ep))

                        if self.lora_apply_out_proj and hasattr(attn, "proj") and isinstance(attn.proj, nn.Linear):
                            target_proj = attn.proj
                            ep_proj = EffortSVDParametrization(
                                weight_init=target_proj.weight.detach(),
                                r_res=self.effort_r,
                                k_main=self.effort_k_main,
                                s_floor=self.effort_s_floor,
                                split_qkv=False,
                            )
                            ep_proj.layer_id = layer_id
                            ep_proj.lora_name = "proj.weight"
                            ep_proj.effort_orth_weight = self.effort_orth_weight
                            parametrize.register_parametrization(target_proj, "weight", ep_proj)
                            self._lora_params.append(ep_proj)
                            self._lora_records.append(
                                (f"block{layer_id:02d}.proj.weight", target_proj, "weight", ep_proj)
                            )
                else:
                    # Shallow stage: weight-tied linear LoRA (no hard early exit, protects IMDL boundaries)
                    sg = (idx * shallow_groups) // n_shallow
                    if isinstance(attn, nn.MultiheadAttention):
                        out_f, in_f = attn.in_proj_weight.shape
                        row_mask = make_qkv_row_mask(out_f, self.lora_qkv_set)
                        basis = _get_or_create_basis(f"shallow_g{sg}_in_proj", out_f, in_f, row_mask)
                        lp = LayerLoopedLoRAParametrization(basis, use_layer_scale=True)
                        lp.layer_id = layer_id
                        lp.group_id = sg
                        lp.lora_name = "in_proj_weight"
                        parametrize.register_parametrization(attn, "in_proj_weight", lp)
                        self._lora_params.append(lp)
                        self._lora_records.append((f"block{layer_id:02d}.in_proj_weight", attn, "in_proj_weight", lp))

                        if self.lora_apply_out_proj and hasattr(attn, "out_proj"):
                            target_out = attn.out_proj
                            basis_out = _get_or_create_basis(
                                f"shallow_g{sg}_out_proj", target_out.out_features, target_out.in_features, None
                            )
                            lp_out = LayerLoopedLoRAParametrization(basis_out, use_layer_scale=True)
                            lp_out.layer_id = layer_id
                            lp_out.group_id = sg
                            lp_out.lora_name = "out_proj.weight"
                            parametrize.register_parametrization(target_out, "weight", lp_out)
                            self._lora_params.append(lp_out)
                            self._lora_records.append(
                                (f"block{layer_id:02d}.out_proj.weight", target_out, "weight", lp_out)
                            )
                    else:
                        target_qkv = attn.qkv
                        row_mask = make_qkv_row_mask(target_qkv.out_features, self.lora_qkv_set)
                        basis = _get_or_create_basis(
                            f"shallow_g{sg}_qkv", target_qkv.out_features, target_qkv.in_features, row_mask
                        )
                        lp = LayerLoopedLoRAParametrization(basis, use_layer_scale=True)
                        lp.layer_id = layer_id
                        lp.group_id = sg
                        lp.lora_name = "qkv.weight"
                        parametrize.register_parametrization(target_qkv, "weight", lp)
                        self._lora_params.append(lp)
                        self._lora_records.append((f"block{layer_id:02d}.qkv.weight", target_qkv, "weight", lp))

                        if self.lora_apply_out_proj and hasattr(attn, "proj") and isinstance(attn.proj, nn.Linear):
                            target_proj = attn.proj
                            basis_p = _get_or_create_basis(
                                f"shallow_g{sg}_proj", target_proj.out_features, target_proj.in_features, None
                            )
                            lp_proj = LayerLoopedLoRAParametrization(basis_p, use_layer_scale=True)
                            lp_proj.layer_id = layer_id
                            lp_proj.group_id = sg
                            lp_proj.lora_name = "proj.weight"
                            parametrize.register_parametrization(target_proj, "weight", lp_proj)
                            self._lora_params.append(lp_proj)
                            self._lora_records.append(
                                (f"block{layer_id:02d}.proj.weight", target_proj, "weight", lp_proj)
                            )
            else:
                # Mid-deep stage: Forensics-Aware MoLR branches
                deep_idx = idx - n_shallow
                dg = (deep_idx * deep_groups) // n_deep if deep_groups > 0 else -1
                if isinstance(attn, nn.MultiheadAttention):
                    out_f, in_f = attn.in_proj_weight.shape
                    row_mask = make_qkv_row_mask(out_f, self.lora_qkv_set)
                    in_basis = (
                        _get_or_create_basis(f"deep_g{dg}_in_proj", out_f, in_f, row_mask)
                        if dg >= 0
                        else None
                    )
                    in_branch = _make_fa_branch(
                        layer_id,
                        out_f,
                        in_f,
                        row_mask,
                        attn,
                        "in_proj_weight",
                        "in_proj_weight",
                        in_basis,
                        w0_init=attn.in_proj_weight.detach(),
                    )
                    out_branch = None
                    if self.lora_apply_out_proj:
                        proj = attn.out_proj
                        out_basis = (
                            _get_or_create_basis(f"deep_g{dg}_out_proj", proj.out_features, proj.in_features, None)
                            if dg >= 0
                            else None
                        )
                        out_branch = _make_fa_branch(
                            layer_id,
                            proj.out_features,
                            proj.in_features,
                            None,
                            proj,
                            "weight",
                            "out_proj.weight",
                            out_basis,
                            w0_init=proj.weight.detach(),
                        )
                    block.attn = MoLRMultiheadAttention(attn, in_branch, out_branch)
                else:
                    proj = attn.qkv
                    row_mask = make_qkv_row_mask(proj.out_features, self.lora_qkv_set)
                    qkv_basis = (
                        _get_or_create_basis(f"deep_g{dg}_qkv", proj.out_features, proj.in_features, row_mask)
                        if dg >= 0
                        else None
                    )
                    branch = _make_fa_branch(
                        layer_id,
                        proj.out_features,
                        proj.in_features,
                        row_mask,
                        proj,
                        "weight",
                        "qkv.weight",
                        qkv_basis,
                        w0_init=proj.weight.detach(),
                    )
                    attn.qkv = MoLRLinear(proj, branch)
                    if self.lora_apply_out_proj:
                        proj_out = attn.proj
                        out_basis = (
                            _get_or_create_basis(
                                f"deep_g{dg}_proj", proj_out.out_features, proj_out.in_features, None
                            )
                            if dg >= 0
                            else None
                        )
                        branch_out = _make_fa_branch(
                            layer_id,
                            proj_out.out_features,
                            proj_out.in_features,
                            None,
                            proj_out,
                            "weight",
                            "proj.weight",
                            out_basis,
                            w0_init=proj_out.weight.detach(),
                        )
                        attn.proj = MoLRLinear(proj_out, branch_out)

    def _inject_hydra_into_visual_attention(self) -> None:
        """Inject Semantic-Routed HydraLoRA: shallow linear LoRA + mid-deep [CLS]-routed multi-B experts."""
        blocks = self._find_transformer_blocks()
        if blocks is None:
            raise ValueError(f"HydraLoRA requires a transformer backbone, got {self.backbone_name!r}.")

        num_blocks = len(blocks)
        n_shallow = min(max(self.hydra_shallow_blocks, 0), max(num_blocks - 1, 0))

        for idx, block in enumerate(blocks):
            layer_id = idx + 1
            attn = getattr(block, "attn", None)
            if not isinstance(attn, nn.MultiheadAttention):
                raise ValueError(
                    f"HydraLoRA currently requires OpenAI CLIP nn.MultiheadAttention in block {layer_id}."
                )

            if idx < n_shallow:
                # Shallow stage: standard linear LoRA (r=self.lora_r) protecting low-level spatial continuity
                out_f, in_f = attn.in_proj_weight.shape
                row_mask = make_qkv_row_mask(out_f, self.lora_qkv_set)
                lp = LoRAParametrization(
                    out_features=out_f,
                    in_features=in_f,
                    r=self.lora_r,
                    alpha=self.lora_alpha,
                    row_mask=row_mask,
                )
                lp.layer_id = layer_id
                lp.lora_name = "in_proj_weight"
                parametrize.register_parametrization(attn, "in_proj_weight", lp)
                self._lora_params.append(lp)
                self._lora_records.append((f"block{layer_id:02d}.in_proj_weight", attn, "in_proj_weight", lp))

                if self.lora_apply_out_proj and hasattr(attn, "out_proj"):
                    target_out = attn.out_proj
                    lp_out = LoRAParametrization(
                        out_features=target_out.out_features,
                        in_features=target_out.in_features,
                        r=self.lora_r,
                        alpha=self.lora_alpha,
                        row_mask=None,
                        flat_rho=self.flat_rho,
                        flat_prob=self.flat_prob,
                    )
                    lp_out.layer_id = layer_id
                    lp_out.lora_name = "out_proj.weight"
                    parametrize.register_parametrization(target_out, "weight", lp_out)
                    self._lora_params.append(lp_out)
                    self._lora_records.append(
                        (f"block{layer_id:02d}.out_proj.weight", target_out, "weight", lp_out)
                    )
            else:
                # Mid-deep stage: block-level [CLS] semantic router + shared A + E expert B_e
                out_f, in_f = attn.in_proj_weight.shape
                row_mask = make_qkv_row_mask(out_f, self.lora_qkv_set)
                router = HydraCLSRouter(
                    d_model=in_f,
                    num_experts=self.hydra_experts,
                    dropout=self.hydra_router_dropout,
                )
                self._hydra_routers.append(router)

                in_branch = HydraLoRABranch(
                    out_features=out_f,
                    in_features=in_f,
                    r=self.lora_r,
                    alpha=self.lora_alpha,
                    num_experts=self.hydra_experts,
                    row_mask=row_mask,
                )
                in_branch.layer_id = layer_id
                in_branch.lora_name = "in_proj_weight"
                self._lora_params.append(in_branch)
                self._lora_records.append((f"block{layer_id:02d}.in_proj_weight", attn, "in_proj_weight", in_branch))

                out_branch = None
                if self.lora_apply_out_proj and hasattr(attn, "out_proj"):
                    proj = attn.out_proj
                    out_branch = HydraLoRABranch(
                        out_features=proj.out_features,
                        in_features=proj.in_features,
                        r=self.lora_r,
                        alpha=self.lora_alpha,
                        num_experts=self.hydra_experts,
                        row_mask=None,
                    )
                    out_branch.layer_id = layer_id
                    out_branch.lora_name = "out_proj.weight"
                    self._lora_params.append(out_branch)
                    self._lora_records.append(
                        (f"block{layer_id:02d}.out_proj.weight", proj, "weight", out_branch)
                    )

                block.attn = HydraMultiheadAttention(
                    base_attn=attn,
                    router=router,
                    routing_state=self.hydra_routing,
                    in_branch=in_branch,
                    out_branch=out_branch,
                )

    def update_molr_thresholds(self, distributed: bool = False) -> Optional[Dict[str, Any]]:
        if self.molr_routing is None or self.tune_mode != "lora" or not self.training:
            return None
        return self.molr_routing.update_thresholds(distributed=distributed)

    def set_molr_inference_steps(self, steps: int) -> None:
        if self.lora_type not in {"molr", "fa_molr"}:
            raise ValueError("MoLR inference steps require lora_type='molr' or 'fa_molr'.")
        if steps < 0 or steps > self.molr_max_steps:
            raise ValueError(f"MoLR inference steps must be in [0, {self.molr_max_steps}], got {steps}.")
        for branch in self._lora_params:
            if isinstance(branch, (MoLRBranch, FAMoLRBranch)):
                branch.inference_steps = int(steps)

    def _set_lora_forward_enabled(self, enabled: bool) -> None:
        for lp in self._lora_params:
            lp.enabled = bool(enabled)

    def _set_lora_trainable(self, flag: bool) -> None:
        _set_requires_grad(self.shared_lora_bases, flag)
        for lp in self._lora_params:
            _set_requires_grad(lp, flag)
        for router in self._hydra_routers:
            _set_requires_grad(router, flag)

    @contextlib.contextmanager
    def lora_disabled(self):
        old = [lp.enabled for lp in self._lora_params]
        self._set_lora_forward_enabled(False)
        try:
            yield
        finally:
            for lp, val in zip(self._lora_params, old):
                lp.enabled = val

    @contextlib.contextmanager
    def lora_enabled(self):
        old = [lp.enabled for lp in self._lora_params]
        self._set_lora_forward_enabled(True)
        try:
            yield
        finally:
            for lp, val in zip(self._lora_params, old):
                lp.enabled = val

    def set_tune_mode(self, mode: str) -> None:
        mode = mode.lower().strip()
        if mode not in {"lp", "lora", "fft"}:
            raise ValueError(f"Unknown tune_mode={mode!r}; expected one of 'lp', 'lora', 'fft'.")
        self.tune_mode = mode

        if mode == "lp":
            _set_requires_grad(self.model, False)
            self._set_lora_forward_enabled(False)
            self._set_lora_trainable(False)

        elif mode == "lora":
            _set_requires_grad(self.model, False)
            self._set_lora_forward_enabled(True)
            if len(self._lora_params) == 0:
                raise ValueError(
                    f"tune_mode='lora' but no LoRA modules were injected into backbone {self.backbone_name!r}."
                )
            self._set_lora_trainable(True)

        elif mode == "fft":
            _set_requires_grad(self.model, False)
            if hasattr(self.model, "visual"):
                _set_requires_grad(self.model.visual, True)
            else:
                _set_requires_grad(self.model, True)
            self._set_lora_forward_enabled(False)
            self._set_lora_trainable(False)

        _set_requires_grad(self.fc, True)
        if self.patch_mil_head is not None:
            _set_requires_grad(self.patch_mil_head, True)
        if self.multilayer_cls_head is not None:
            _set_requires_grad(self.multilayer_cls_head, True)

    def _init_spectral_orth_regularizer(self) -> None:
        weight_records: List[Tuple[str, torch.Tensor]] = []
        for tag, mod, attr, lp in self._lora_records:
            if isinstance(lp, EffortSVDParametrization):
                continue
            if isinstance(lp, (LoRAParametrization, LayerLoopedLoRAParametrization)):
                w0 = getattr(mod.parametrizations, attr).original
            else:
                w0 = getattr(mod, attr)
            weight_records.append((tag, w0))
        if weight_records:
            self.spectral_orth_reg = SpectralOrthogonalRegularizer(
                weight_records=weight_records,
                top_k=self.spectral_orth_k,
            )

    def _extract_lora_factor_pairs(self) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for _tag, _mod, _attr, lp in self._lora_records:
            if isinstance(lp, EffortSVDParametrization):
                continue
            if isinstance(lp, LayerLoopedLoRAParametrization):
                a_mat = lp.basis.A
                b_mat = lp.basis.B
                if lp.layer_scale is not None:
                    a_mat = lp.layer_scale.to(dtype=a_mat.dtype, device=a_mat.device).view(-1, 1) * a_mat
                if lp.basis.row_mask is not None:
                    b_mat = b_mat * lp.basis.row_mask.to(dtype=b_mat.dtype, device=b_mat.device).view(-1, 1)
            elif isinstance(lp, FAMoLRBranch):
                a_mat, b_mat = lp._get_AB()
                if lp.layer_scale is not None:
                    a_mat = lp.layer_scale.to(dtype=a_mat.dtype, device=a_mat.device).view(-1, 1) * a_mat
                if lp.row_mask is not None:
                    b_mat = b_mat * lp.row_mask.to(dtype=b_mat.dtype, device=b_mat.device).view(-1, 1)
                elif lp.shared_basis is not None and lp.shared_basis.row_mask is not None:
                    b_mat = b_mat * lp.shared_basis.row_mask.to(dtype=b_mat.dtype, device=b_mat.device).view(-1, 1)
            else:
                a_mat = lp.A
                b_mat = lp.B
                if getattr(lp, "row_mask", None) is not None:
                    b_mat = b_mat * lp.row_mask.to(dtype=b_mat.dtype, device=b_mat.device).view(-1, 1)
            pairs.append((a_mat, b_mat))
        return pairs

    def iter_attention_weights(self):
        """Yield (tag, W0_original, delta_W) for every visual attention linear layer."""
        for tag, mod, attr, lp in self._lora_records:
            if isinstance(lp, (LoRAParametrization, LayerLoopedLoRAParametrization, EffortSVDParametrization)):
                orig_param = getattr(mod.parametrizations, attr).original
                W0 = orig_param.detach().float()
                dW = lp.delta_weight().detach().float()
            else:
                orig_param = getattr(mod, attr)
                W0 = orig_param.detach().float()
                dW = lp.linear_delta_weight().detach().float()
            yield tag, W0, dW

    def extract_features(self, image: torch.Tensor) -> torch.Tensor:
        if isinstance(self.molr_routing, FAMoLRRoutingState):
            self.molr_routing.reset_patch_depth()
        if self.hydra_routing is not None:
            self.hydra_routing.reset_step()
        if self.is_timm:
            feat = self.model.forward_features(image)
            if feat.ndim == 3:
                feat = feat[:, 0, :]
            elif feat.ndim == 4:
                feat = feat.mean(dim=(2, 3))
        else:
            feat = self.model.encode_image(image)
        if isinstance(self.molr_routing, FAMoLRRoutingState):
            self.molr_routing.consume_patch_depth()
        return feat

    def extract_features_and_tokens(
        self, image: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        if isinstance(self.molr_routing, FAMoLRRoutingState):
            self.molr_routing.reset_patch_depth()
        if self.is_timm:
            feat_all = self.model.forward_features(image)
            if feat_all.ndim == 3:
                cls_feat, patch_feats = feat_all[:, 0, :], feat_all[:, 1:, :]
            elif feat_all.ndim == 4:
                cls_feat, patch_feats = feat_all.mean(dim=(2, 3)), None
            else:
                cls_feat, patch_feats = feat_all, None
        else:
            cls_feat, patch_feats = self.model.encode_image_tokens(image)
        patch_depth = (
            self.molr_routing.consume_patch_depth()
            if isinstance(self.molr_routing, FAMoLRRoutingState)
            else None
        )
        return cls_feat, patch_feats, patch_depth

    def parameter_summary(self) -> Dict[str, Any]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total": int(total),
            "trainable": int(trainable),
            "frozen": int(total - trainable),
            "num_lora_modules": len(self._lora_params),
            "num_shared_bases": len(self.shared_lora_bases),
            "lora_type": self.lora_type,
            "loop_steps": self.loop_steps if self.lora_type in {"loop", "gated_loop"} else 0,
            "loop_groups": self.loop_groups if self.lora_type == "layer_loop" else 0,
            "molr_max_steps": self.molr_max_steps if self.lora_type in {"molr", "fa_molr"} else 0,
            "fa_shallow_blocks": self.fa_shallow_blocks if self.lora_type == "fa_molr" else 0,
            "fa_deep_groups": self.fa_deep_groups if self.lora_type == "fa_molr" else 0,
            "fa_shallow_effort": self.fa_shallow_effort if self.lora_type == "fa_molr" else False,
            "fa_deep_tail_svd_init": self.fa_deep_tail_svd_init if self.lora_type == "fa_molr" else False,
            "use_patch_mil": self.use_patch_mil,
            "patch_mil_topk": self.patch_mil_topk if self.use_patch_mil else 0,
            "spectral_orth_weight": self.spectral_orth_weight,
            "spectral_orth_k": self.spectral_orth_k if self.spectral_orth_weight > 0.0 else 0,
            "domain_rank_weight": self.domain_rank_weight,
            "domain_rank_margin": self.domain_rank_margin if self.domain_rank_weight > 0.0 else 0.0,
            "logit_adj_tau": self.logit_adj_tau,
            "use_multilayer_cls": self.use_multilayer_cls,
            "hydra_experts": self.hydra_experts if self.lora_type == "hydra" else 0,
            "hydra_shallow_blocks": self.hydra_shallow_blocks if self.lora_type == "hydra" else 0,
            "flat_rho": self.flat_rho,
            "flat_prob": self.flat_prob if self.flat_rho > 0.0 else 0.0,
            "effort_r": self.effort_r if self._has_effort_modules else 0,
            "effort_k_main": self.effort_k_main if self._has_effort_modules else 0,
            "effort_shallow_blocks": self.effort_shallow_blocks if self.lora_type == "effort" else 0,
        }

    @staticmethod
    def _compute_domain_pairwise_rank_loss(
        logit: torch.Tensor,
        y: torch.Tensor,
        domain_ids: Optional[torch.Tensor],
        margin: float,
    ) -> torch.Tensor:
        """Within-domain macro-averaged pairwise logistic AUC-margin loss.

        In DDP, all-gathers detached remote logits/labels/domains across ranks while keeping
        exact local autograd gradients on the current rank, ensuring underrepresented domains
        (e.g., Doc Real) get dense within-domain pairs on virtually every global step.
        """
        logit_f = logit.float().reshape(-1)
        y_f = y.float().reshape(-1)
        dom_t = domain_ids.long().reshape(-1) if domain_ids is not None else None

        if torch.distributed.is_available() and torch.distributed.is_initialized():
            world_size = torch.distributed.get_world_size()
            if world_size > 1:
                rank = torch.distributed.get_rank()
                gathered_logits = [torch.zeros_like(logit_f) for _ in range(world_size)]
                gathered_y = [torch.zeros_like(y_f) for _ in range(world_size)]
                torch.distributed.all_gather(gathered_logits, logit_f.detach())
                torch.distributed.all_gather(gathered_y, y_f.detach())
                # Keep autograd graph strictly on local rank's slice
                gathered_logits[rank] = logit_f
                all_logits = torch.cat(gathered_logits, dim=0)
                all_y = torch.cat(gathered_y, dim=0)
                if dom_t is not None:
                    gathered_dom = [torch.zeros_like(dom_t) for _ in range(world_size)]
                    torch.distributed.all_gather(gathered_dom, dom_t.detach())
                    all_dom: Optional[torch.Tensor] = torch.cat(gathered_dom, dim=0)
                else:
                    all_dom = None
                # Scale by world_size so per-rank gradient matches mean over global batch
                grad_scale = float(world_size)
            else:
                all_logits, all_y, all_dom, grad_scale = logit_f, y_f, dom_t, 1.0
        else:
            all_logits, all_y, all_dom, grad_scale = logit_f, y_f, dom_t, 1.0

        per_dom_losses: List[torch.Tensor] = []
        if all_dom is not None:
            for d in torch.unique(all_dom):
                d_mask = all_dom == d
                pos = all_logits[d_mask & (all_y > 0.5)]
                neg = all_logits[d_mask & (all_y <= 0.5)]
                if pos.numel() > 0 and neg.numel() > 0:
                    diff = pos.unsqueeze(1) - neg.unsqueeze(0)
                    per_dom_losses.append(F.softplus(float(margin) - diff).mean())

        if per_dom_losses:
            rank_loss = torch.stack(per_dom_losses).mean()
        else:
            pos = all_logits[all_y > 0.5]
            neg = all_logits[all_y <= 0.5]
            if pos.numel() > 0 and neg.numel() > 0:
                diff = pos.unsqueeze(1) - neg.unsqueeze(0)
                rank_loss = F.softplus(float(margin) - diff).mean()
            else:
                rank_loss = logit_f.sum() * 0.0

        # Preserve exact loss value while correcting gradient scale across DDP ranks
        if grad_scale != 1.0:
            rank_loss = rank_loss * grad_scale + rank_loss.detach() * (1.0 - grad_scale)
        return rank_loss

    def extract_multilayer_cls(self, image: torch.Tensor) -> torch.Tensor:
        if isinstance(self.molr_routing, FAMoLRRoutingState):
            self.molr_routing.reset_patch_depth()
        if self.is_timm:
            feat = self.extract_features(image)
            cls_stack = feat.unsqueeze(1)
        else:
            cls_stack = self.model.encode_image_multilayer_cls(image)
        if isinstance(self.molr_routing, FAMoLRRoutingState):
            self.molr_routing.consume_patch_depth()
        return cls_stack

    def forward(
        self,
        image: torch.Tensor,
        label: Optional[torch.Tensor] = None,
        return_features: bool = False,
        return_patch_map: bool = False,
        return_layer_weights: bool = False,
        domain_ids: Optional[torch.Tensor] = None,
        logit_prior_offset: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        patch_feats: Optional[torch.Tensor] = None
        patch_depth: Optional[torch.Tensor] = None
        layer_weights: Optional[torch.Tensor] = None
        cache_ctx = (
            parametrize.cached()
            if (self.training and self.flat_rho > 0.0)
            else contextlib.nullcontext()
        )
        with cache_ctx:
            if self.patch_mil_head is not None:
                feat, patch_feats, patch_depth = self.extract_features_and_tokens(image)
            elif self.multilayer_cls_head is not None:
                cls_stack = self.extract_multilayer_cls(image)
                feat, layer_weights = self.multilayer_cls_head(cls_stack)
            else:
                feat = self.extract_features(image)

        cls_logit = self.fc(feat)
        if cls_logit.ndim == 2 and cls_logit.shape[1] == 1:
            cls_logit = cls_logit.squeeze(dim=1)

        patch_logit: Optional[torch.Tensor] = None
        patch_info: Optional[Dict[str, torch.Tensor]] = None
        if self.patch_mil_head is not None and patch_feats is not None:
            patch_logit_raw, patch_info = self.patch_mil_head(
                cls_feat=feat,
                patch_feats=patch_feats,
                patch_depth=patch_depth,
            )
            if patch_logit_raw.ndim == 2 and patch_logit_raw.shape[1] == 1:
                patch_logit = patch_logit_raw.squeeze(dim=1)
            else:
                patch_logit = patch_logit_raw
            fusion_scale = self.patch_mil_head.fusion_scale.to(dtype=cls_logit.dtype)
            logit = cls_logit + fusion_scale * patch_logit
        else:
            logit = cls_logit

        pred_label = torch.sigmoid(logit)

        out: Dict[str, Any] = {
            "logit": logit,
            "pred_label": pred_label,
        }
        if patch_logit is not None:
            out["cls_logit"] = cls_logit
            out["patch_logit"] = patch_logit
        if return_features:
            out["features"] = feat
        if return_layer_weights and layer_weights is not None:
            out["layer_weights"] = layer_weights
        if return_patch_map and patch_info is not None and patch_feats is not None:
            with torch.no_grad():
                per_patch_logits = self.patch_mil_head.fc_patch(patch_feats).squeeze(-1)
            patch_info["patch_logits"] = per_patch_logits
            out["patch_map"] = patch_info

        if label is not None:
            y = label.float()
            if self.training and self.label_smoothing > 0.0:
                y_target = y * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing
            else:
                y_target = y
            bce_logit = logit
            if self.training and self.logit_adj_tau != 0.0 and logit_prior_offset is not None:
                bce_logit = logit + self.logit_adj_tau * logit_prior_offset.to(
                    dtype=logit.dtype, device=logit.device
                )
            bce_main = F.binary_cross_entropy_with_logits(bce_logit, y_target)
            total_loss = bce_main
            visual_loss: Dict[str, torch.Tensor] = {
                "total_loss": bce_main.detach(),
                "bce_main": bce_main.detach(),
            }
            if patch_logit is not None and self.patch_mil_aux_weight > 0.0:
                bce_patch = F.binary_cross_entropy_with_logits(patch_logit, y_target)
                total_loss = total_loss + self.patch_mil_aux_weight * bce_patch
                visual_loss["bce_patch"] = bce_patch.detach()
            if self.training and self.domain_rank_weight > 0.0:
                rank_loss = self._compute_domain_pairwise_rank_loss(
                    logit=logit,
                    y=y,
                    domain_ids=domain_ids,
                    margin=self.domain_rank_margin,
                )
                total_loss = total_loss + self.domain_rank_weight * rank_loss.to(dtype=total_loss.dtype)
                visual_loss["rank_loss"] = rank_loss.detach()
            if (
                self.spectral_orth_reg is not None
                and self.spectral_orth_weight > 0.0
                and self.training
                and self.tune_mode == "lora"
            ):
                orth_loss, orth_stats = self.spectral_orth_reg(self._extract_lora_factor_pairs())
                self._last_orth_stats = orth_stats
                total_loss = total_loss + self.spectral_orth_weight * orth_loss.to(dtype=total_loss.dtype)
                visual_loss["orth_loss"] = orth_loss.detach()
            if self.hydra_routing is not None and self.training and self.tune_mode == "lora":
                bal_loss, hydra_stats = self.hydra_routing.consume_balance_loss(device=total_loss.device)
                if self.hydra_balance_weight > 0.0:
                    total_loss = total_loss + self.hydra_balance_weight * bal_loss.to(dtype=total_loss.dtype)
                    visual_loss["hydra_bal_loss"] = bal_loss.detach()
                if self.hydra_div_weight > 0.0:
                    div_terms = [
                        lp.expert_diversity_loss()
                        for lp in self._lora_params
                        if isinstance(lp, HydraLoRABranch)
                    ]
                    if div_terms:
                        div_loss = torch.stack(div_terms).mean()
                        total_loss = total_loss + self.hydra_div_weight * div_loss.to(dtype=total_loss.dtype)
                        visual_loss["hydra_div_loss"] = div_loss.detach()
                        hydra_stats["div_loss"] = round(float(div_loss.detach().item()), 5)
                self._last_hydra_stats = hydra_stats
            if self._has_effort_modules and self.training and self.tune_mode == "lora":
                orth_terms = []
                weighted_orth_terms = []
                ksv_terms = []
                for _tag, mod, attr, lp in self._lora_records:
                    if isinstance(lp, EffortSVDParametrization):
                        w0 = getattr(mod.parametrizations, attr).original
                        o_l, k_l = lp.regularization_losses(w0)
                        orth_terms.append(o_l)
                        ow = float(getattr(lp, "effort_orth_weight", self.effort_orth_weight))
                        if ow > 0.0:
                            weighted_orth_terms.append(ow * o_l)
                        ksv_terms.append(k_l)
                if orth_terms:
                    eff_orth = torch.stack(orth_terms).mean()
                    eff_ksv = torch.stack(ksv_terms).mean()
                    if weighted_orth_terms:
                        eff_orth_weighted = torch.stack(weighted_orth_terms).mean()
                        total_loss = total_loss + eff_orth_weighted.to(dtype=total_loss.dtype)
                    if self.effort_ksv_weight > 0.0:
                        total_loss = total_loss + self.effort_ksv_weight * eff_ksv.to(dtype=total_loss.dtype)
                    visual_loss["effort_orth_loss"] = eff_orth.detach()
                    visual_loss["effort_ksv_loss"] = eff_ksv.detach()
                    self._last_effort_stats = {
                        "orth_loss": round(float(eff_orth.detach().item()), 6),
                        "ksv_loss": round(float(eff_ksv.detach().item()), 6),
                    }
            visual_loss["total_loss"] = total_loss.detach()
            out["backward_loss"] = total_loss
            out["loss"] = total_loss
            out["visual_loss"] = visual_loss
        else:
            out["visual_loss"] = {}

        return out


# Friendly alias
SICAModel = CLIP_LORA_PURE
