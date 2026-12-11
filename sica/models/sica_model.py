"""SICA model (`CLIP_LORA_PURE`) faithfully reproducing arXiv:2602.06676.

Key design (Section 4.2 & Appendix E.1):
  - Frozen CLIP ViT-L/14 visual backbone (W_0) providing the semantic reference manifold.
  - Low-rank adaptation (LoRA, default r=8, alpha=16) injected into ALL visual
    self-attention linear layers (packed QKV `in_proj_weight` + `out_proj.weight`).
  - Linear binary classification head `fc: R^D -> R^1` trained with BCEWithLogitsLoss.
  - Also supports `tune_mode` in {'lora', 'fft', 'lp'} and ablation backbones
    (CLIP RN50, DINOv2 ViT-L/14, SigLIP ViT-L/16, ImageNet ResNet-50) for Table 4.
"""

from __future__ import annotations

import contextlib
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parametrize

from .clip_backbone import CLIP_MODEL_FILENAMES, load_clip_backbone
from .lora import LoRAParametrization, make_qkv_row_mask, parse_qkv_spec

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
    """Exact SICA model architecture compatible with official `CLIP_LORA_PURE` checkpoints."""

    def __init__(
        self,
        name: str = "ViT-L/14",
        num_classes: int = 1,
        lora_r: int = 8,
        lora_alpha: float = 16.0,
        lora_qkv: str = "qkv",
        lora_apply_out_proj: bool = True,
        tune_mode: str = "lora",
        clip_weight_path: Optional[str] = None,
        clip_cache_dir: Optional[str] = None,
        pretrained: bool = True,
        image_size: int = 224,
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

        self._lora_params: List[LoRAParametrization] = []
        self._lora_records: List[Tuple[str, nn.Module, str, LoRAParametrization]] = []
        if tune_mode.lower().strip() == "lora" or self.lora_r > 0:
            self._inject_lora_into_visual_attention()

        self.tune_mode: str = ""
        self.set_tune_mode(tune_mode)

    def _find_transformer_blocks(self) -> Optional[nn.ModuleList | nn.Sequential]:
        if hasattr(self.model, "visual"):
            visual = getattr(self.model, "visual", None)
            if hasattr(visual, "transformer") and hasattr(visual.transformer, "resblocks"):
                return visual.transformer.resblocks
        elif hasattr(self.model, "blocks"):
            return self.model.blocks
        return None

    def _inject_lora_into_visual_attention(self) -> None:
        blocks = self._find_transformer_blocks()
        if blocks is None:
            return

        for li, blk in enumerate(blocks):
            layer_id = li + 1
            attn_layer = getattr(blk, "attn", None)
            if attn_layer is None:
                continue

            # Branch 1: OpenAI CLIP style (nn.MultiheadAttention)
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
                    )
                    lp_out.layer_id = layer_id
                    lp_out.lora_name = "out_proj.weight"
                    parametrize.register_parametrization(target_out, "weight", lp_out)
                    self._lora_params.append(lp_out)
                    self._lora_records.append(
                        (f"block{layer_id:02d}.out_proj.weight", target_out, "weight", lp_out)
                    )

            # Branch 2: timm ViT style (qkv + proj Linear layers)
            elif hasattr(attn_layer, "qkv") and isinstance(attn_layer.qkv, nn.Linear):
                target_linear = attn_layer.qkv
                row_mask = make_qkv_row_mask(target_linear.out_features, self.lora_qkv_set)
                lp = LoRAParametrization(
                    out_features=target_linear.out_features,
                    in_features=target_linear.in_features,
                    r=self.lora_r,
                    alpha=self.lora_alpha,
                    row_mask=row_mask,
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
                    )
                    lp_proj.layer_id = layer_id
                    lp_proj.lora_name = "proj.weight"
                    parametrize.register_parametrization(target_proj, "weight", lp_proj)
                    self._lora_params.append(lp_proj)
                    self._lora_records.append(
                        (f"block{layer_id:02d}.proj.weight", target_proj, "weight", lp_proj)
                    )

    def _set_lora_forward_enabled(self, enabled: bool) -> None:
        for lp in self._lora_params:
            lp.enabled = bool(enabled)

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
            for lp in self._lora_params:
                lp.A.requires_grad_(False)
                lp.B.requires_grad_(False)

        elif mode == "lora":
            _set_requires_grad(self.model, False)
            self._set_lora_forward_enabled(True)
            if len(self._lora_params) == 0:
                raise ValueError(
                    f"tune_mode='lora' but no LoRA modules were injected into backbone {self.backbone_name!r}."
                )
            for lp in self._lora_params:
                lp.A.requires_grad_(True)
                lp.B.requires_grad_(True)

        elif mode == "fft":
            # Freeze everything first, then unfreeze ONLY the visual encoder (avoids unused text params in DDP)
            _set_requires_grad(self.model, False)
            if hasattr(self.model, "visual"):
                _set_requires_grad(self.model.visual, True)
            else:
                _set_requires_grad(self.model, True)
            self._set_lora_forward_enabled(False)
            for lp in self._lora_params:
                lp.A.requires_grad_(False)
                lp.B.requires_grad_(False)

        _set_requires_grad(self.fc, True)

    def iter_attention_weights(self):
        """Yield (tag, W0_original, delta_W) for every visual attention linear layer.

        Used by Section 4.3 SVD spectral analysis.
        """
        for tag, mod, attr, lp in self._lora_records:
            orig_param = getattr(mod.parametrizations, attr).original
            W0 = orig_param.detach().float()
            dW = lp.delta_weight().detach().float()
            yield tag, W0, dW

    def extract_features(self, image: torch.Tensor) -> torch.Tensor:
        if self.is_timm:
            feat = self.model.forward_features(image)
            if feat.ndim == 3:
                feat = feat[:, 0, :]
            elif feat.ndim == 4:
                feat = feat.mean(dim=(2, 3))
            return feat
        return self.model.encode_image(image)

    def parameter_summary(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total": int(total),
            "trainable": int(trainable),
            "frozen": int(total - trainable),
            "num_lora_modules": len(self._lora_params),
        }

    def forward(
        self,
        image: torch.Tensor,
        label: Optional[torch.Tensor] = None,
        return_features: bool = False,
    ) -> Dict[str, Any]:
        feat = self.extract_features(image)
        logit = self.fc(feat)
        if logit.ndim == 2 and logit.shape[1] == 1:
            logit = logit.squeeze(dim=1)
        pred_label = torch.sigmoid(logit)

        out: Dict[str, Any] = {
            "logit": logit,
            "pred_label": pred_label,
        }
        if return_features:
            out["features"] = feat

        if label is not None:
            y = label.float()
            bce_main = F.binary_cross_entropy_with_logits(logit, y)
            out["backward_loss"] = bce_main
            out["loss"] = bce_main
            out["visual_loss"] = {
                "total_loss": bce_main.detach(),
                "bce_main": bce_main.detach(),
            }
        else:
            out["visual_loss"] = {}

        return out


# Friendly alias
SICAModel = CLIP_LORA_PURE
