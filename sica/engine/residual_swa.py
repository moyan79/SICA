"""Orthogonal Residual-Space Trajectory Averaging (OR-SWA) + ID-Only Bias Calibration.

Why OR-SWA works where standard LoRA factor-space EMA fails:
  - In standard LoRA (dW_t = s B_t A_t), averaging factors (A, B) separately creates
    bilinear cross-terms B_i A_j (i != j) and does NOT equal the weight-space average.
  - Under Effort SVD residual parameterization, every epoch update dW_t resides inside
    the shared linear orthogonal complement S_perp = {dW : U_main^T dW ~ 0, dW V_main ~ 0}.
  - Averaging directly in residual weight space:
        dW_bar = (1 / K) sum_{t in T} dW_t
    preserves orthogonality to CLIP's principal semantic subspace by linearity, eliminates
    bilinear cross-terms, naturally lifts effective residual rank inside S_perp by fusing
    early-epoch domain-invariant directions with late-epoch fine-grained boundaries, and
    folds 100% losslessly into standard CLIP weights (W_merged = W_0 + dW_bar) with ZERO
    extra training cost (1x) and ZERO inference overhead (0x).
  - A 1-scalar ID-only bias calibration (strictly on id_test, zero OOD leakage) corrects
    the minor deep-ViT feature-mean shift introduced by weight-space averaging without
    overfitting the 768-D classification hyperplane fc.weight.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from sica.engine.evaluator import compute_binary_metrics
from sica.models.sica_model import CLIP_LORA_PURE


def fit_id_bias_offset(
    logits: np.ndarray,
    labels: np.ndarray,
    low: float = -1.5,
    high: float = 1.5,
    steps: int = 301,
) -> Tuple[float, Dict[str, Any]]:
    """Find the exact 1-scalar bias offset db maximizing ID BACC (tie-broken by ID BCE).

    Strictly operates on ID validation logits/labels (zero OOD access).
    """
    z0 = np.asarray(logits, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    if z0.size == 0 or np.unique(y).size < 2:
        return 0.0, {"raw": {}, "calibrated": {}, "bias_offset": 0.0}

    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))

    p_raw = _sigmoid(z0)
    raw_metrics = compute_binary_metrics(y, p_raw, threshold=0.5)
    raw_metrics["TNR"] = float((p_raw[y == 0] < 0.5).mean())
    raw_metrics["TPR"] = float((p_raw[y == 1] >= 0.5).mean())

    best_db = 0.0
    best_key = (-1.0, -1e9)  # (maximize BACC, minimize BCE -> maximize -BCE)
    yf = y.astype(np.float64)
    for db in np.linspace(low, high, steps):
        z = z0 + float(db)
        p = _sigmoid(z)
        tnr = float((z[y == 0] < 0.0).mean())
        tpr = float((z[y == 1] >= 0.0).mean())
        bacc = 0.5 * (tnr + tpr)
        bce = float(-(yf * np.log(np.clip(p, 1e-9, 1.0)) + (1.0 - yf) * np.log(np.clip(1.0 - p, 1e-9, 1.0))).mean())
        key = (round(bacc, 6), -bce)
        if key > best_key:
            best_key = key
            best_db = float(db)

    p_cal = _sigmoid(z0 + best_db)
    cal_metrics = compute_binary_metrics(y, p_cal, threshold=0.5)
    cal_metrics["TNR"] = float((p_cal[y == 0] < 0.5).mean())
    cal_metrics["TPR"] = float((p_cal[y == 1] >= 0.5).mean())

    return best_db, {
        "bias_offset": round(best_db, 6),
        "equiv_threshold": round(1.0 / (1.0 + math.exp(best_db)), 6),
        "id_raw": raw_metrics,
        "id_calibrated": cal_metrics,
    }


def _collect_attention_key_deltas(
    raw_model: CLIP_LORA_PURE,
) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
    """Map exact `*.parametrizations.<attr>.original` state_dict keys to CPU FP32 (W0, dW)."""
    mod_to_name = {id(m): n for n, m in raw_model.named_modules()}
    records = raw_model._lora_records
    deltas: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    for (_tag, W0, dW), (_rtag, mod, attr, _lp) in zip(raw_model.iter_attention_weights(), records):
        mod_name = mod_to_name[id(mod)]
        orig_key = f"{mod_name}.parametrizations.{attr}.original"
        deltas[orig_key] = (W0.detach().float().cpu(), dW.detach().float().cpu())
    return deltas


class OrthogonalResidualSWA:
    """Online residual weight-space trajectory averager for SICA / Effort models."""

    def __init__(
        self,
        start_epoch: int = 1,
        end_epoch: int = -1,
        save_snapshots_dir: Optional[Path] = None,
    ):
        self.start_epoch = int(start_epoch)
        self.end_epoch = int(end_epoch)
        self.save_snapshots_dir = Path(save_snapshots_dir) if save_snapshots_dir is not None else None
        self.epochs_included: List[int] = []
        self.num_snapshots: int = 0
        self._w0_map: Dict[str, torch.Tensor] = {}
        self._avg_dw: Dict[str, torch.Tensor] = {}
        self._avg_fc_w: Optional[torch.Tensor] = None
        self._avg_fc_b: Optional[torch.Tensor] = None

    @torch.no_grad()
    def update(self, raw_model: CLIP_LORA_PURE, epoch: int, save_snapshot: bool = False) -> bool:
        """Accumulate exact attention residual deltas dW_t and fc weights at end of `epoch`."""
        if save_snapshot and self.save_snapshots_dir is not None:
            self.save_snapshots_dir.mkdir(parents=True, exist_ok=True)
            trainable_sd = {
                k: v.detach().float().cpu().clone()
                for k, v in raw_model.named_parameters()
                if v.requires_grad
            }
            torch.save(
                {"epoch": int(epoch), "trainable_params": trainable_sd},
                self.save_snapshots_dir / f"epoch_{int(epoch)}.pt",
            )

        if epoch < self.start_epoch:
            return False
        if self.end_epoch >= 0 and epoch > self.end_epoch:
            return False

        key_deltas = _collect_attention_key_deltas(raw_model)
        fc_w = raw_model.fc.weight.detach().float().cpu()
        fc_b = raw_model.fc.bias.detach().float().cpu()

        self.num_snapshots += 1
        self.epochs_included.append(int(epoch))
        n = float(self.num_snapshots)

        if self.num_snapshots == 1:
            for k, (w0, dw) in key_deltas.items():
                self._w0_map[k] = w0.clone()
                self._avg_dw[k] = dw.clone()
            self._avg_fc_w = fc_w.clone()
            self._avg_fc_b = fc_b.clone()
        else:
            for k, (_w0, dw) in key_deltas.items():
                self._avg_dw[k].add_(dw - self._avg_dw[k], alpha=1.0 / n)
            assert self._avg_fc_w is not None and self._avg_fc_b is not None
            self._avg_fc_w.add_(fc_w - self._avg_fc_w, alpha=1.0 / n)
            self._avg_fc_b.add_(fc_b - self._avg_fc_b, alpha=1.0 / n)

        return True

    @torch.no_grad()
    def build_merged_model(
        self,
        raw_model: CLIP_LORA_PURE,
        bias_offset: float = 0.0,
    ) -> Tuple[CLIP_LORA_PURE, Dict[str, Any]]:
        """Construct a standalone zero-overhead `CLIP_LORA_PURE(tune_mode='fft')` with W_0 + avg_dW."""
        if self.num_snapshots == 0 or self._avg_fc_w is None or self._avg_fc_b is None:
            raise RuntimeError("OrthogonalResidualSWA has no accumulated snapshots.")

        tpl = CLIP_LORA_PURE(
            name=raw_model.backbone_name,
            num_classes=raw_model.num_classes,
            lora_r=raw_model.lora_r,
            lora_alpha=raw_model.lora_alpha,
            lora_qkv=raw_model.lora_qkv_str,
            lora_apply_out_proj=raw_model.lora_apply_out_proj,
            lora_type="standard",
            tune_mode="fft",
            pretrained=False,
            image_size=raw_model.image_size,
        )
        raw_sd = raw_model.state_dict()
        merged_sd = {k: v.detach().cpu().clone() for k, v in tpl.state_dict().items()}

        # Copy all shared backbone buffers/weights (conv1, ln, mlp, text tower, etc.)
        for k in list(merged_sd.keys()):
            if k in raw_sd and k not in self._avg_dw and k not in {"fc.weight", "fc.bias"}:
                if merged_sd[k].shape == raw_sd[k].shape:
                    merged_sd[k] = raw_sd[k].detach().cpu().to(dtype=merged_sd[k].dtype).clone()

        # Fold exact merged orthogonal residual deltas W_0 + avg_dW into attention weights
        replaced = 0
        for orig_key, avg_dw in self._avg_dw.items():
            if orig_key not in merged_sd:
                raise KeyError(f"Expected merged attention key {orig_key!r} not found in template state_dict.")
            w_merged = self._w0_map[orig_key] + avg_dw
            merged_sd[orig_key] = w_merged.to(dtype=merged_sd[orig_key].dtype).clone()
            replaced += 1

        if replaced != len(self._avg_dw):
            raise RuntimeError(f"Merged {replaced} attention matrices, expected {len(self._avg_dw)}.")

        merged_sd["fc.weight"] = self._avg_fc_w.to(dtype=merged_sd["fc.weight"].dtype).clone()
        merged_sd["fc.bias"] = (self._avg_fc_b + float(bias_offset)).to(dtype=merged_sd["fc.bias"].dtype).clone()

        tpl.load_state_dict(merged_sd, strict=True)
        tpl.eval()

        merged_cfg: Dict[str, Any] = {
            "model_name": raw_model.backbone_name,
            "num_classes": raw_model.num_classes,
            "lora_r": raw_model.lora_r,
            "lora_alpha": raw_model.lora_alpha,
            "lora_qkv": raw_model.lora_qkv_str,
            "lora_apply_out_proj": raw_model.lora_apply_out_proj,
            "lora_type": "standard",
            "tune_mode": "fft",
            "orswa_source_lora_type": raw_model.lora_type,
            "orswa_num_snapshots": int(self.num_snapshots),
            "orswa_epochs": list(self.epochs_included),
            "orswa_bias_offset": float(bias_offset),
        }
        return tpl, merged_cfg
