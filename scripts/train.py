#!/usr/bin/env python3
"""Unified SICA training entry point (supports single-GPU and torchrun DDP)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sica.engine.trainer import TrainConfig, run_training


def _load_yaml_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return data


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train SICA (CLIP_LORA_PURE) on OpenMMSecV2.")
    p.add_argument("--config", type=str, default="", help="Optional YAML config file.")

    # Model
    p.add_argument("--model-name", type=str, default=None)
    p.add_argument("--lora-r", type=int, default=None)
    p.add_argument("--lora-alpha", type=float, default=None)
    p.add_argument("--lora-qkv", type=str, default=None)
    p.add_argument("--no-out-proj-lora", action="store_true", default=False)
    p.add_argument(
        "--lora-type",
        type=str,
        choices=["standard", "loop", "gated_loop", "layer_loop", "molr", "fa_molr", "hydra", "effort"],
        default=None,
    )
    p.add_argument("--molr-max-steps", type=int, default=None)
    p.add_argument("--molr-threshold-lr", type=float, default=None)
    p.add_argument("--fa-shallow-blocks", type=int, default=None)
    p.add_argument("--fa-shallow-groups", type=int, default=None)
    p.add_argument("--fa-deep-groups", type=int, default=None)
    p.add_argument("--no-fa-conflict-router", action="store_true", default=False)
    p.add_argument("--no-fa-spatial-conv", action="store_true", default=False)
    p.add_argument("--fa-anchor-init", type=float, default=None)
    p.add_argument("--no-fa-global-budget", action="store_true", default=False)
    p.add_argument("--fa-shallow-effort", action="store_true", default=False)
    p.add_argument("--fa-deep-tail-svd-init", action="store_true", default=False)
    p.add_argument("--label-smoothing", type=float, default=None)
    p.add_argument("--use-patch-mil", action="store_true", default=False)
    p.add_argument("--patch-mil-topk", type=int, default=None)
    p.add_argument("--patch-mil-attn-dim", type=int, default=None)
    p.add_argument("--patch-mil-aux-weight", type=float, default=None)
    p.add_argument("--patch-mil-fusion-init", type=float, default=None)
    p.add_argument("--patch-mil-depth-weight-init", type=float, default=None)
    p.add_argument("--patch-mil-dropout", type=float, default=None)
    p.add_argument("--spectral-orth-weight", type=float, default=None)
    p.add_argument("--spectral-orth-k", type=int, default=None)
    p.add_argument("--domain-rank-weight", type=float, default=None)
    p.add_argument("--domain-rank-margin", type=float, default=None)
    p.add_argument("--logit-adj-tau", type=float, default=None)
    p.add_argument("--use-multilayer-cls", action="store_true", default=False)
    p.add_argument("--multilayer-cls-dropout", type=float, default=None)
    p.add_argument("--hydra-experts", type=int, default=None)
    p.add_argument("--hydra-shallow-blocks", type=int, default=None)
    p.add_argument("--hydra-balance-weight", type=float, default=None)
    p.add_argument("--hydra-div-weight", type=float, default=None)
    p.add_argument("--hydra-router-dropout", type=float, default=None)
    p.add_argument("--flat-rho", type=float, default=None)
    p.add_argument("--flat-prob", type=float, default=None)
    p.add_argument("--ema-decay", type=float, default=None)
    p.add_argument("--effort-r", type=int, default=None)
    p.add_argument("--effort-k-main", type=int, default=None)
    p.add_argument("--effort-orth-weight", type=float, default=None)
    p.add_argument("--effort-ksv-weight", type=float, default=None)
    p.add_argument("--effort-s-floor", type=float, default=None)
    p.add_argument("--effort-shallow-blocks", type=int, default=None)
    p.add_argument("--effort-k-main-shallow", type=int, default=None)
    p.add_argument("--effort-s-floor-shallow", type=float, default=None)
    p.add_argument("--effort-orth-weight-shallow", type=float, default=None)
    p.add_argument("--effort-lr-mult", type=float, default=None)
    p.add_argument("--residual-swa", action="store_true", default=False)
    p.add_argument("--residual-swa-start-epoch", type=int, default=None)
    p.add_argument("--residual-swa-end-epoch", type=int, default=None)
    p.add_argument("--no-residual-swa-snapshots", action="store_true", default=False)
    p.add_argument("--loop-steps", type=int, default=None)
    p.add_argument("--loop-init-gamma", type=float, default=None)
    p.add_argument("--loop-activation", type=str, choices=["gelu", "silu", "relu", "tanh"], default=None)
    p.add_argument("--no-loop-input-injection", action="store_true", default=False)
    p.add_argument("--no-loop-norm", action="store_true", default=False)
    p.add_argument("--loop-groups", type=int, default=None)
    p.add_argument("--no-loop-layer-scale", action="store_true", default=False)
    p.add_argument("--tune-mode", type=str, choices=["lora", "fft", "lp"], default=None)
    p.add_argument("--clip-weight-path", type=str, default=None)
    p.add_argument("--clip-cache-dir", type=str, default=None)
    p.add_argument("--no-pretrained", action="store_true", default=False)

    # Data
    p.add_argument("--train-manifest", type=str, default=None)
    p.add_argument("--val-manifest", type=str, default=None)
    p.add_argument("--path-prefix-from", type=str, default=None)
    p.add_argument("--path-prefix-to", type=str, default=None)
    p.add_argument("--image-size", type=int, default=None)
    p.add_argument("--norm-type", type=str, default=None)
    p.add_argument("--domain-mode", type=str, choices=["unified", "sd", "lodo"], default=None)
    p.add_argument("--target-domain", type=str, default=None)
    p.add_argument("--limit-train", type=int, default=None)
    p.add_argument("--limit-val", type=int, default=None)

    # Optimization
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--val-batch-size", type=int, default=None)
    p.add_argument("--accum-iter", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--min-lr", type=float, default=None)
    p.add_argument("--warmup-epochs", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--max-grad-norm", type=float, default=None)

    # Runtime
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--no-amp", action="store_true", default=False)
    p.add_argument("--val-every", type=int, default=None)
    p.add_argument("--log-interval", type=int, default=None)
    p.add_argument("--save-all-epochs", action="store_true", default=False)
    p.add_argument("--save-epoch0", action="store_true", default=False)
    p.add_argument("--select-metric", type=str, choices=["AUC", "AP", "ACC", "F1"], default=None)
    return p.parse_args()


def _expand_env(val: Any) -> Any:
    if isinstance(val, str):
        return os.path.expandvars(val)
    return val


def build_config(args: argparse.Namespace) -> TrainConfig:
    merged: Dict[str, Any] = {}
    if args.config:
        merged.update(_load_yaml_config(args.config))

    # Apply environment defaults if not specified in YAML
    env_defaults = {
        "train_manifest": os.environ.get("TRAIN_MANIFEST", ""),
        "val_manifest": os.environ.get("VAL_MANIFEST", ""),
        "path_prefix_from": os.environ.get("PATH_PREFIX_FROM", ""),
        "path_prefix_to": os.environ.get("PATH_PREFIX_TO", ""),
        "clip_weight_path": os.environ.get("CLIP_WEIGHT_PATH", ""),
        "clip_cache_dir": os.environ.get("CLIP_CACHE_DIR", ""),
    }
    for k, v in env_defaults.items():
        if (k not in merged or not merged[k]) and v:
            merged[k] = v

    # Apply explicit CLI overrides
    cli_map = {
        "model_name": args.model_name,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_qkv": args.lora_qkv,
        "lora_type": args.lora_type,
        "molr_max_steps": args.molr_max_steps,
        "molr_threshold_lr": args.molr_threshold_lr,
        "fa_shallow_blocks": args.fa_shallow_blocks,
        "fa_shallow_groups": args.fa_shallow_groups,
        "fa_deep_groups": args.fa_deep_groups,
        "fa_anchor_init": args.fa_anchor_init,
        "label_smoothing": args.label_smoothing,
        "patch_mil_topk": args.patch_mil_topk,
        "patch_mil_attn_dim": args.patch_mil_attn_dim,
        "patch_mil_aux_weight": args.patch_mil_aux_weight,
        "patch_mil_fusion_init": args.patch_mil_fusion_init,
        "patch_mil_depth_weight_init": args.patch_mil_depth_weight_init,
        "patch_mil_dropout": args.patch_mil_dropout,
        "spectral_orth_weight": args.spectral_orth_weight,
        "spectral_orth_k": args.spectral_orth_k,
        "domain_rank_weight": args.domain_rank_weight,
        "domain_rank_margin": args.domain_rank_margin,
        "logit_adj_tau": args.logit_adj_tau,
        "multilayer_cls_dropout": args.multilayer_cls_dropout,
        "hydra_experts": args.hydra_experts,
        "hydra_shallow_blocks": args.hydra_shallow_blocks,
        "hydra_balance_weight": args.hydra_balance_weight,
        "hydra_div_weight": args.hydra_div_weight,
        "hydra_router_dropout": args.hydra_router_dropout,
        "flat_rho": args.flat_rho,
        "flat_prob": args.flat_prob,
        "ema_decay": args.ema_decay,
        "effort_r": args.effort_r,
        "effort_k_main": args.effort_k_main,
        "effort_orth_weight": args.effort_orth_weight,
        "effort_ksv_weight": args.effort_ksv_weight,
        "effort_s_floor": args.effort_s_floor,
        "effort_shallow_blocks": args.effort_shallow_blocks,
        "effort_k_main_shallow": args.effort_k_main_shallow,
        "effort_s_floor_shallow": args.effort_s_floor_shallow,
        "effort_orth_weight_shallow": args.effort_orth_weight_shallow,
        "effort_lr_mult": args.effort_lr_mult,
        "residual_swa_start_epoch": args.residual_swa_start_epoch,
        "residual_swa_end_epoch": args.residual_swa_end_epoch,
        "loop_steps": args.loop_steps,
        "loop_init_gamma": args.loop_init_gamma,
        "loop_activation": args.loop_activation,
        "loop_groups": args.loop_groups,
        "tune_mode": args.tune_mode,
        "clip_weight_path": args.clip_weight_path,
        "clip_cache_dir": args.clip_cache_dir,
        "train_manifest": args.train_manifest,
        "val_manifest": args.val_manifest,
        "path_prefix_from": args.path_prefix_from,
        "path_prefix_to": args.path_prefix_to,
        "image_size": args.image_size,
        "norm_type": args.norm_type,
        "domain_mode": args.domain_mode,
        "target_domain": args.target_domain,
        "limit_train": args.limit_train,
        "limit_val": args.limit_val,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "val_batch_size": args.val_batch_size,
        "accum_iter": args.accum_iter,
        "lr": args.lr,
        "min_lr": args.min_lr,
        "warmup_epochs": args.warmup_epochs,
        "weight_decay": args.weight_decay,
        "max_grad_norm": args.max_grad_norm,
        "output_dir": args.output_dir,
        "resume": args.resume,
        "seed": args.seed,
        "num_workers": args.num_workers,
        "val_every": args.val_every,
        "log_interval": args.log_interval,
        "select_metric": args.select_metric,
    }
    for k, v in cli_map.items():
        if v is not None:
            merged[k] = v

    if args.no_out_proj_lora:
        merged["lora_apply_out_proj"] = False
    if args.no_loop_input_injection:
        merged["loop_input_injection"] = False
    if args.no_loop_norm:
        merged["loop_use_norm"] = False
    if args.no_loop_layer_scale:
        merged["loop_layer_scale"] = False
    if args.no_fa_conflict_router:
        merged["fa_conflict_router"] = False
    if args.no_fa_spatial_conv:
        merged["fa_spatial_conv"] = False
    if args.no_fa_global_budget:
        merged["fa_global_budget"] = False
    if args.fa_shallow_effort:
        merged["fa_shallow_effort"] = True
    if args.fa_deep_tail_svd_init:
        merged["fa_deep_tail_svd_init"] = True
    if args.residual_swa:
        merged["residual_swa"] = True
    if args.no_residual_swa_snapshots:
        merged["residual_swa_save_snapshots"] = False
    if args.use_patch_mil:
        merged["use_patch_mil"] = True
    if args.use_multilayer_cls:
        merged["use_multilayer_cls"] = True
    if args.no_pretrained:
        merged["pretrained"] = False
    if args.no_amp:
        merged["use_amp"] = False
    if args.save_all_epochs:
        merged["save_all_epochs"] = True
    if args.save_epoch0:
        merged["save_epoch0"] = True

    # Expand environment variables in string fields
    merged = {k: _expand_env(v) for k, v in merged.items()}
    if "betas" in merged and isinstance(merged["betas"], list):
        merged["betas"] = tuple(merged["betas"])

    valid_fields = set(TrainConfig.__dataclass_fields__.keys())
    unknown = set(merged.keys()) - valid_fields
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")

    cfg = TrainConfig(**merged)
    if not cfg.train_manifest:
        raise ValueError("train_manifest is required (set in YAML, --train-manifest, or TRAIN_MANIFEST env).")
    return cfg


def main() -> None:
    args = _parse_args()
    cfg = build_config(args)
    run_training(cfg)


if __name__ == "__main__":
    main()
