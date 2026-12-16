#!/usr/bin/env python3
"""Pre-training preflight check: offline weight check, forward/backward, grad audit & peak VRAM."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sica.models.sica_model import CLIP_LORA_PURE


def main() -> None:
    p = argparse.ArgumentParser(description="Run SICA preflight verification before launching full training.")
    p.add_argument("--model-name", default="ViT-L/14")
    p.add_argument("--lora-r", type=int, default=8)
    p.add_argument("--lora-alpha", type=float, default=16.0)
    p.add_argument(
        "--lora-type",
        default="standard",
        choices=["standard", "loop", "gated_loop", "layer_loop", "molr", "fa_molr", "hydra", "effort"],
    )
    p.add_argument("--molr-max-steps", type=int, default=2)
    p.add_argument("--molr-threshold-lr", type=float, default=1e-3)
    p.add_argument("--fa-shallow-blocks", type=int, default=8)
    p.add_argument("--fa-shallow-groups", type=int, default=2)
    p.add_argument("--fa-deep-groups", type=int, default=0)
    p.add_argument("--no-fa-conflict-router", action="store_true", default=False)
    p.add_argument("--no-fa-spatial-conv", action="store_true", default=False)
    p.add_argument("--fa-anchor-init", type=float, default=0.5)
    p.add_argument("--no-fa-global-budget", action="store_true", default=False)
    p.add_argument("--fa-shallow-effort", action="store_true", default=False)
    p.add_argument("--fa-deep-tail-svd-init", action="store_true", default=False)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--use-patch-mil", action="store_true", default=False)
    p.add_argument("--patch-mil-topk", type=int, default=16)
    p.add_argument("--patch-mil-attn-dim", type=int, default=16)
    p.add_argument("--patch-mil-aux-weight", type=float, default=0.2)
    p.add_argument("--patch-mil-fusion-init", type=float, default=0.1)
    p.add_argument("--patch-mil-depth-weight-init", type=float, default=1.0)
    p.add_argument("--patch-mil-dropout", type=float, default=0.1)
    p.add_argument("--spectral-orth-weight", type=float, default=0.0)
    p.add_argument("--spectral-orth-k", type=int, default=64)
    p.add_argument("--domain-rank-weight", type=float, default=0.0)
    p.add_argument("--domain-rank-margin", type=float, default=1.5)
    p.add_argument("--logit-adj-tau", type=float, default=0.0)
    p.add_argument("--use-multilayer-cls", action="store_true", default=False)
    p.add_argument("--multilayer-cls-dropout", type=float, default=0.1)
    p.add_argument("--hydra-experts", type=int, default=4)
    p.add_argument("--hydra-shallow-blocks", type=int, default=8)
    p.add_argument("--hydra-balance-weight", type=float, default=0.01)
    p.add_argument("--hydra-div-weight", type=float, default=0.05)
    p.add_argument("--hydra-router-dropout", type=float, default=0.1)
    p.add_argument("--flat-rho", type=float, default=0.0)
    p.add_argument("--flat-prob", type=float, default=1.0)
    p.add_argument("--effort-r", type=int, default=6)
    p.add_argument("--effort-k-main", type=int, default=256)
    p.add_argument("--effort-orth-weight", type=float, default=0.1)
    p.add_argument("--effort-ksv-weight", type=float, default=0.05)
    p.add_argument("--effort-s-floor", type=float, default=0.05)
    p.add_argument("--effort-shallow-blocks", type=int, default=0)
    p.add_argument("--effort-k-main-shallow", type=int, default=0)
    p.add_argument("--effort-s-floor-shallow", type=float, default=0.0)
    p.add_argument("--effort-orth-weight-shallow", type=float, default=-1.0)
    p.add_argument("--loop-steps", type=int, default=3)
    p.add_argument("--loop-init-gamma", type=float, default=0.1)
    p.add_argument("--loop-activation", default="gelu", choices=["gelu", "silu", "relu", "tanh"])
    p.add_argument("--loop-groups", type=int, default=4)
    p.add_argument("--no-loop-layer-scale", action="store_true", default=False)
    p.add_argument("--tune-mode", default="lora", choices=["lora", "fft", "lp"])
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--clip-weight-path", default=os.environ.get("CLIP_WEIGHT_PATH", ""))
    p.add_argument("--clip-cache-dir", default=os.environ.get("CLIP_CACHE_DIR", ""))
    p.add_argument("--no-pretrained", action="store_true", default=False)
    p.add_argument("--no-amp", action="store_true", default=False)
    p.add_argument("--out-json", default="")
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    model = CLIP_LORA_PURE(
        name=args.model_name,
        num_classes=1,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_qkv="qkv",
        lora_apply_out_proj=True,
        lora_type=args.lora_type,
        molr_max_steps=args.molr_max_steps,
        molr_threshold_lr=args.molr_threshold_lr,
        fa_shallow_blocks=args.fa_shallow_blocks,
        fa_shallow_groups=args.fa_shallow_groups,
        fa_deep_groups=args.fa_deep_groups,
        fa_conflict_router=not args.no_fa_conflict_router,
        fa_spatial_conv=not args.no_fa_spatial_conv,
        fa_anchor_init=args.fa_anchor_init,
        fa_global_budget=not args.no_fa_global_budget,
        fa_shallow_effort=args.fa_shallow_effort,
        fa_deep_tail_svd_init=args.fa_deep_tail_svd_init,
        label_smoothing=args.label_smoothing,
        use_patch_mil=args.use_patch_mil,
        patch_mil_topk=args.patch_mil_topk,
        patch_mil_attn_dim=args.patch_mil_attn_dim,
        patch_mil_aux_weight=args.patch_mil_aux_weight,
        patch_mil_fusion_init=args.patch_mil_fusion_init,
        patch_mil_depth_weight_init=args.patch_mil_depth_weight_init,
        patch_mil_dropout=args.patch_mil_dropout,
        spectral_orth_weight=args.spectral_orth_weight,
        spectral_orth_k=args.spectral_orth_k,
        domain_rank_weight=args.domain_rank_weight,
        domain_rank_margin=args.domain_rank_margin,
        logit_adj_tau=args.logit_adj_tau,
        use_multilayer_cls=args.use_multilayer_cls,
        multilayer_cls_dropout=args.multilayer_cls_dropout,
        hydra_experts=args.hydra_experts,
        hydra_shallow_blocks=args.hydra_shallow_blocks,
        hydra_balance_weight=args.hydra_balance_weight,
        hydra_div_weight=args.hydra_div_weight,
        hydra_router_dropout=args.hydra_router_dropout,
        flat_rho=args.flat_rho,
        flat_prob=args.flat_prob,
        effort_r=args.effort_r,
        effort_k_main=args.effort_k_main,
        effort_orth_weight=args.effort_orth_weight,
        effort_ksv_weight=args.effort_ksv_weight,
        effort_s_floor=args.effort_s_floor,
        effort_shallow_blocks=args.effort_shallow_blocks,
        effort_k_main_shallow=args.effort_k_main_shallow,
        effort_s_floor_shallow=args.effort_s_floor_shallow,
        effort_orth_weight_shallow=args.effort_orth_weight_shallow,
        loop_steps=args.loop_steps,
        loop_init_gamma=args.loop_init_gamma,
        loop_activation=args.loop_activation,
        loop_groups=args.loop_groups,
        loop_layer_scale=not args.no_loop_layer_scale,
        tune_mode=args.tune_mode,
        clip_weight_path=args.clip_weight_path or None,
        clip_cache_dir=args.clip_cache_dir or None,
        pretrained=not args.no_pretrained,
        image_size=args.image_size,
    ).to(device)

    param_summary = model.parameter_summary()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    x = torch.randn(args.batch_size, 3, args.image_size, args.image_size, device=device)
    y = torch.randint(0, 2, (args.batch_size,), device=device).float()

    use_amp = (not args.no_amp) and device.type == "cuda"
    amp_ctx = torch.amp.autocast(device_type="cuda", enabled=True) if use_amp else nullcontext()

    model.train()
    fwd_kwargs = {}
    if args.domain_rank_weight > 0.0:
        fwd_kwargs["domain_ids"] = torch.arange(args.batch_size, device=device) % 4
    if args.logit_adj_tau != 0.0:
        fwd_kwargs["logit_prior_offset"] = torch.zeros(args.batch_size, device=device)
    with amp_ctx:
        out = model(image=x, label=y, return_features=True, **fwd_kwargs)
        loss = out["backward_loss"]

    loss.backward()
    routing_summary = model.update_molr_thresholds()

    # Audit gradient flow: every trainable param should receive a finite grad; no frozen param may have grad
    grad_trainable_ok = 0
    grad_trainable_missing = []
    grad_frozen_leak = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            if param.grad is None or not torch.isfinite(param.grad).all():
                grad_trainable_missing.append(name)
            else:
                grad_trainable_ok += 1
        else:
            if param.grad is not None:
                grad_frozen_leak.append(name)

    peak_vram_mib = (
        round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
        if device.type == "cuda"
        else 0.0
    )

    report = {
        "device": str(device),
        "model_name": args.model_name,
        "tune_mode": args.tune_mode,
        "lora_type": args.lora_type,
        "molr_max_steps": args.molr_max_steps if args.lora_type in {"molr", "fa_molr"} else 0,
        "molr_routing": routing_summary,
        "loop_steps": args.loop_steps if args.lora_type in {"loop", "gated_loop"} else 0,
        "loop_groups": args.loop_groups if args.lora_type == "layer_loop" else 0,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "batch_size": args.batch_size,
        "feature_shape": list(out["features"].shape),
        "loss": float(loss.detach().float().item()),
        "param_summary": param_summary,
        "grad_trainable_ok": grad_trainable_ok,
        "grad_trainable_missing": grad_trainable_missing[:10],
        "grad_frozen_leak": grad_frozen_leak[:10],
        "peak_vram_mib": peak_vram_mib,
        "elapsed_s": round(time.time() - t0, 2),
        "passed": (len(grad_trainable_missing) == 0 and len(grad_frozen_leak) == 0 and torch.isfinite(loss).item()),
    }

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
