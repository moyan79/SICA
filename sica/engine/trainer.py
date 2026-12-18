"""Single-GPU and multi-GPU DDP training engine for SICA (arXiv:2602.06676).

Reproduces every paper-stated hyperparameter in Section 5.1 & Appendix E.1:
  - Backbone: CLIP ViT-L/14 (frozen), LoRA r=8, alpha=16 on all visual attention linear layers
  - Global batch size: 96 (e.g., 4 GPUs x 24 x accum 1, OR 1 GPU x 24 x accum 4)
  - Epochs: 10
  - Optimizer: AdamW (betas=(0.9, 0.999), weight_decay=0.05)
  - LR schedule: per-iteration cosine decay from 1e-4 to 1e-5
  - Loss: BCEWithLogitsLoss
  - Input: 224x224 RGB, CLIP normalization
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from sica.data.dataset import OpenMMSecDataset, eval_collate_fn
from sica.data.manifest import filter_samples_by_domain_mode, load_manifest
from sica.engine.ema import TrainableEMA
from sica.engine.evaluator import compute_binary_metrics
from sica.engine.lr_scheduler import adjust_learning_rate
from sica.engine.residual_swa import OrthogonalResidualSWA, fit_id_bias_offset
from sica.models.sica_model import CLIP_LORA_PURE


@dataclass
class TrainConfig:
    # Model
    model_name: str = "ViT-L/14"
    num_classes: int = 1
    lora_r: int = 8
    lora_alpha: float = 16.0
    lora_qkv: str = "qkv"
    lora_apply_out_proj: bool = True
    lora_type: str = "standard"  # standard | loop | gated_loop | layer_loop | molr | fa_molr | hydra
    loop_steps: int = 3
    loop_init_gamma: float = 0.1
    loop_activation: str = "gelu"
    loop_input_injection: bool = True
    loop_use_norm: bool = True
    loop_groups: int = 4
    loop_layer_scale: bool = True
    molr_max_steps: int = 2
    molr_threshold_lr: float = 1e-3
    fa_shallow_blocks: int = 8
    fa_shallow_groups: int = 2
    fa_deep_groups: int = 0
    fa_conflict_router: bool = True
    fa_spatial_conv: bool = True
    fa_anchor_init: float = 0.5
    fa_global_budget: bool = True
    fa_shallow_effort: bool = False
    fa_deep_tail_svd_init: bool = False
    label_smoothing: float = 0.0
    use_patch_mil: bool = False
    patch_mil_topk: int = 16
    patch_mil_attn_dim: int = 16
    patch_mil_aux_weight: float = 0.2
    patch_mil_fusion_init: float = 0.1
    patch_mil_depth_weight_init: float = 1.0
    patch_mil_dropout: float = 0.1
    spectral_orth_weight: float = 0.0
    spectral_orth_k: int = 64
    domain_rank_weight: float = 0.0
    domain_rank_margin: float = 1.5
    logit_adj_tau: float = 0.0
    use_multilayer_cls: bool = False
    multilayer_cls_dropout: float = 0.1
    hydra_experts: int = 4
    hydra_shallow_blocks: int = 8
    hydra_balance_weight: float = 0.01
    hydra_div_weight: float = 0.05
    hydra_router_dropout: float = 0.1
    flat_rho: float = 0.0
    flat_prob: float = 1.0
    ema_decay: float = 0.0
    effort_r: int = 6
    effort_k_main: int = 256
    effort_orth_weight: float = 0.1
    effort_ksv_weight: float = 0.05
    effort_s_floor: float = 0.05
    effort_shallow_blocks: int = 0
    effort_k_main_shallow: int = 0
    effort_s_floor_shallow: float = 0.0
    effort_orth_weight_shallow: float = -1.0
    effort_lr_mult: float = 1.0
    residual_swa: bool = False
    residual_swa_start_epoch: int = 1
    residual_swa_end_epoch: int = -1
    residual_swa_save_snapshots: bool = True
    tune_mode: str = "lora"  # lora | fft | lp
    clip_weight_path: str = ""
    clip_cache_dir: str = ""
    pretrained: bool = True

    # Data
    train_manifest: str = ""
    val_manifest: str = ""
    path_prefix_from: str = ""
    path_prefix_to: str = ""
    image_size: int = 224
    norm_type: str = "clip"
    domain_mode: str = "unified"  # unified | sd | lodo
    target_domain: str = ""
    limit_train: int = 0
    limit_val: int = 0

    # Optimization (Paper Appendix E.1 defaults)
    epochs: int = 10
    batch_size: int = 24  # per GPU
    val_batch_size: int = 64
    accum_iter: int = 1  # global_batch = batch_size * world_size * accum_iter (paper = 96)
    lr: float = 1e-4
    min_lr: float = 1e-5
    warmup_epochs: float = 0.0
    weight_decay: float = 0.05
    betas: Tuple[float, float] = (0.9, 0.999)
    max_grad_norm: float = 0.0

    # Runtime & Checkpointing
    output_dir: str = "./outputs/sica_default"
    resume: str = ""
    seed: int = 42
    num_workers: int = 4
    use_amp: bool = True
    val_every: int = 1
    log_interval: int = 50
    save_all_epochs: bool = False  # False saves only best + last (+ epoch0 if enabled) to save disk space
    save_epoch0: bool = False
    select_metric: str = "AUC"  # AUC | AP | ACC | F1


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _init_distributed() -> Tuple[bool, int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
        if world_size > 1:
            dist.init_process_group(backend=backend, init_method="env://")
            return True, rank, local_rank, world_size, device
        return False, 0, local_rank, 1, device

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return False, 0, 0, 1, device


def _amp_autocast(device: torch.device, enabled: bool):
    if not enabled or device.type != "cuda":
        return nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type="cuda", enabled=True)
    return torch.cuda.amp.autocast(enabled=True)


def _make_grad_scaler(device: torch.device, enabled: bool):
    active = bool(enabled and device.type == "cuda")
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=active)
    return torch.cuda.amp.GradScaler(enabled=active)


def _log(msg: str, log_file: Optional[Path], is_main: bool) -> None:
    if not is_main:
        return
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    if log_file is not None:
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(line + "\n")


@torch.no_grad()
def _validate(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    is_distributed: bool,
    world_size: int,
) -> Dict[str, Any]:
    model.eval()
    local_labels: List[int] = []
    local_probs: List[float] = []
    local_loss_sum = 0.0
    local_n = 0
    local_skipped = 0

    for batch in val_loader:
        local_skipped += len(batch["skipped"])
        images = batch["images"]
        if images is None:
            continue
        images = images.to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        with _amp_autocast(device, use_amp):
            out = model(image=images, label=labels)
        probs = out["pred_label"].float().reshape(-1).cpu().tolist()
        lbls = labels.long().reshape(-1).cpu().tolist()
        local_probs.extend(probs)
        local_labels.extend(lbls)
        local_loss_sum += float(out["loss"].detach().float().item()) * len(lbls)
        local_n += len(lbls)

    if is_distributed:
        gathered_labels: List[Optional[List[int]]] = [None] * world_size
        gathered_probs: List[Optional[List[float]]] = [None] * world_size
        gathered_stats: List[Optional[Tuple[float, int, int]]] = [None] * world_size
        dist.all_gather_object(gathered_labels, local_labels)
        dist.all_gather_object(gathered_probs, local_probs)
        dist.all_gather_object(gathered_stats, (local_loss_sum, local_n, local_skipped))
        all_labels = [x for sub in gathered_labels if sub for x in sub]
        all_probs = [x for sub in gathered_probs if sub for x in sub]
        total_loss_sum = sum(s[0] for s in gathered_stats if s)
        total_n = sum(s[1] for s in gathered_stats if s)
        total_skipped = sum(s[2] for s in gathered_stats if s)
    else:
        all_labels = local_labels
        all_probs = local_probs
        total_loss_sum = local_loss_sum
        total_n = local_n
        total_skipped = local_skipped

    metrics = compute_binary_metrics(all_labels, all_probs, threshold=0.5)
    metrics["val_loss"] = total_loss_sum / max(total_n, 1)
    metrics["n_skipped"] = int(total_skipped)
    return metrics


@torch.no_grad()
def _collect_val_logits_labels(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    is_distributed: bool,
    world_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    local_logits: List[float] = []
    local_labels: List[int] = []
    for batch in val_loader:
        images = batch["images"]
        if images is None:
            continue
        images = images.to(device, non_blocking=True)
        labels = batch["labels"]
        with _amp_autocast(device, use_amp):
            out = model(image=images)
        local_logits.extend(out["logit"].float().reshape(-1).cpu().tolist())
        local_labels.extend(labels.long().reshape(-1).cpu().tolist())

    if is_distributed:
        gathered_logits: List[Optional[List[float]]] = [None] * world_size
        gathered_labels: List[Optional[List[int]]] = [None] * world_size
        dist.all_gather_object(gathered_logits, local_logits)
        dist.all_gather_object(gathered_labels, local_labels)
        all_logits = [x for sub in gathered_logits if sub for x in sub]
        all_labels = [x for sub in gathered_labels if sub for x in sub]
    else:
        all_logits = local_logits
        all_labels = local_labels

    return np.asarray(all_logits, dtype=np.float64), np.asarray(all_labels, dtype=np.int64)


def _save_checkpoint(
    path: Path,
    raw_model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    epoch: int,
    cfg: TrainConfig,
    val_metrics: Optional[Dict[str, Any]] = None,
    ema: Optional[TrainableEMA] = None,
    use_ema_weights: bool = False,
) -> None:
    ctx = ema.average_parameters(raw_model) if (ema is not None and use_ema_weights) else nullcontext()
    with ctx:
        # Clone tensors BEFORE exiting ctx; state_dict() returns live views that restore() would overwrite.
        model_state = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
    payload = {
        "model": model_state,
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "epoch": int(epoch),
        "config": asdict(cfg),
        "val_metrics": val_metrics or {},
        "is_ema_weights": bool(ema is not None and use_ema_weights),
    }
    if ema is not None:
        payload["ema"] = ema.state_dict()
    tmp_path = path.with_suffix(".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def run_training(cfg: TrainConfig) -> Dict[str, Any]:
    is_distributed, rank, local_rank, world_size, device = _init_distributed()
    is_main = rank == 0
    seed_everything(cfg.seed + rank)

    out_dir = Path(cfg.output_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
    if is_distributed:
        dist.barrier()

    log_file = out_dir / "train.log"
    epoch_csv = out_dir / "epoch_metrics.csv"
    jsonl_log = out_dir / "log.txt"

    eff_batch = cfg.batch_size * world_size * cfg.accum_iter
    _log(
        f"Starting SICA training | mode={cfg.tune_mode} lora_type={cfg.lora_type}"
        f"(T={cfg.loop_steps if cfg.lora_type in {'loop', 'gated_loop'} else 0},"
        f"MoLR_T={cfg.molr_max_steps if cfg.lora_type in {'molr', 'fa_molr'} else 0},"
        f"G={cfg.loop_groups if cfg.lora_type == 'layer_loop' else 0}) backbone={cfg.model_name} "
        f"r={cfg.lora_r} alpha={cfg.lora_alpha} domain_mode={cfg.domain_mode}({cfg.target_domain or 'all'})",
        log_file,
        is_main,
    )
    _log(
        f"Distributed={is_distributed} world_size={world_size} device={device} "
        f"per_gpu_bs={cfg.batch_size} accum={cfg.accum_iter} effective_global_bs={eff_batch}",
        log_file,
        is_main,
    )

    if is_main:
        with open(out_dir / "run_config.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    **asdict(cfg),
                    "world_size": world_size,
                    "effective_global_batch_size": eff_batch,
                },
                f,
                indent=2,
            )

    # 1. Load manifests
    train_samples = load_manifest(
        cfg.train_manifest,
        path_prefix_from=cfg.path_prefix_from,
        path_prefix_to=cfg.path_prefix_to,
        limit=cfg.limit_train,
    )
    train_samples = filter_samples_by_domain_mode(
        train_samples,
        domain_mode=cfg.domain_mode,
        target_domain=cfg.target_domain or None,
    )
    if not train_samples:
        raise RuntimeError(
            f"Empty training set after domain filtering (mode={cfg.domain_mode}, target={cfg.target_domain})."
        )

    val_samples: List[Dict[str, Any]] = []
    if cfg.val_manifest:
        val_samples = load_manifest(
            cfg.val_manifest,
            path_prefix_from=cfg.path_prefix_from,
            path_prefix_to=cfg.path_prefix_to,
            limit=cfg.limit_val,
        )

    _log(f"Loaded train_samples={len(train_samples)}, val_samples={len(val_samples)}", log_file, is_main)

    # Compute deterministic domain IDs and per-domain training log-odds (used only if domain calibration is enabled)
    domain_names = sorted({str(s.get("domain", "Unknown")) for s in train_samples})
    domain_to_id: Dict[str, int] = {d: i for i, d in enumerate(domain_names)}
    domain_prior_logit: Dict[str, float] = {}
    for d in domain_names:
        n_pos = sum(1 for s in train_samples if str(s.get("domain", "Unknown")) == d and int(s["label"]) == 1)
        n_neg = sum(1 for s in train_samples if str(s.get("domain", "Unknown")) == d and int(s["label"]) == 0)
        domain_prior_logit[d] = math.log((n_pos + 1.0) / (n_neg + 1.0))
    if cfg.domain_rank_weight > 0.0 or cfg.logit_adj_tau != 0.0:
        _log(
            f"Domain calibration enabled: rank_w={cfg.domain_rank_weight} margin={cfg.domain_rank_margin} "
            f"logit_adj_tau={cfg.logit_adj_tau} priors={ {k: round(v, 3) for k, v in domain_prior_logit.items()} }",
            log_file,
            is_main,
        )

    train_dataset = OpenMMSecDataset(
        samples=train_samples,
        image_size=cfg.image_size,
        is_train=True,
        norm_type=cfg.norm_type,
        strict_eval=False,
    )
    train_sampler = (
        DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=cfg.seed)
        if is_distributed
        else None
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=(len(train_dataset) >= cfg.batch_size),
    )

    val_loader: Optional[DataLoader] = None
    if val_samples:
        val_dataset = OpenMMSecDataset(
            samples=val_samples,
            image_size=cfg.image_size,
            is_train=False,
            norm_type=cfg.norm_type,
            strict_eval=True,
        )
        val_sampler = (
            DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False)
            if is_distributed
            else None
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=cfg.val_batch_size,
            shuffle=False,
            sampler=val_sampler,
            num_workers=cfg.num_workers,
            pin_memory=(device.type == "cuda"),
            collate_fn=eval_collate_fn,
        )

    # 2. Build model
    raw_model = CLIP_LORA_PURE(
        name=cfg.model_name,
        num_classes=cfg.num_classes,
        lora_r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_qkv=cfg.lora_qkv,
        lora_apply_out_proj=cfg.lora_apply_out_proj,
        lora_type=cfg.lora_type,
        loop_steps=cfg.loop_steps,
        loop_init_gamma=cfg.loop_init_gamma,
        loop_activation=cfg.loop_activation,
        loop_input_injection=cfg.loop_input_injection,
        loop_use_norm=cfg.loop_use_norm,
        loop_groups=cfg.loop_groups,
        loop_layer_scale=cfg.loop_layer_scale,
        molr_max_steps=cfg.molr_max_steps,
        molr_threshold_lr=cfg.molr_threshold_lr,
        fa_shallow_blocks=cfg.fa_shallow_blocks,
        fa_shallow_groups=cfg.fa_shallow_groups,
        fa_deep_groups=cfg.fa_deep_groups,
        fa_conflict_router=cfg.fa_conflict_router,
        fa_spatial_conv=cfg.fa_spatial_conv,
        fa_anchor_init=cfg.fa_anchor_init,
        fa_global_budget=cfg.fa_global_budget,
        fa_shallow_effort=cfg.fa_shallow_effort,
        fa_deep_tail_svd_init=cfg.fa_deep_tail_svd_init,
        label_smoothing=cfg.label_smoothing,
        use_patch_mil=cfg.use_patch_mil,
        patch_mil_topk=cfg.patch_mil_topk,
        patch_mil_attn_dim=cfg.patch_mil_attn_dim,
        patch_mil_aux_weight=cfg.patch_mil_aux_weight,
        patch_mil_fusion_init=cfg.patch_mil_fusion_init,
        patch_mil_depth_weight_init=cfg.patch_mil_depth_weight_init,
        patch_mil_dropout=cfg.patch_mil_dropout,
        spectral_orth_weight=cfg.spectral_orth_weight,
        spectral_orth_k=cfg.spectral_orth_k,
        domain_rank_weight=cfg.domain_rank_weight,
        domain_rank_margin=cfg.domain_rank_margin,
        logit_adj_tau=cfg.logit_adj_tau,
        use_multilayer_cls=cfg.use_multilayer_cls,
        multilayer_cls_dropout=cfg.multilayer_cls_dropout,
        hydra_experts=cfg.hydra_experts,
        hydra_shallow_blocks=cfg.hydra_shallow_blocks,
        hydra_balance_weight=cfg.hydra_balance_weight,
        hydra_div_weight=cfg.hydra_div_weight,
        hydra_router_dropout=cfg.hydra_router_dropout,
        flat_rho=cfg.flat_rho,
        flat_prob=cfg.flat_prob,
        effort_r=cfg.effort_r,
        effort_k_main=cfg.effort_k_main,
        effort_orth_weight=cfg.effort_orth_weight,
        effort_ksv_weight=cfg.effort_ksv_weight,
        effort_s_floor=cfg.effort_s_floor,
        effort_shallow_blocks=cfg.effort_shallow_blocks,
        effort_k_main_shallow=cfg.effort_k_main_shallow,
        effort_s_floor_shallow=cfg.effort_s_floor_shallow,
        effort_orth_weight_shallow=cfg.effort_orth_weight_shallow,
        tune_mode=cfg.tune_mode,
        clip_weight_path=cfg.clip_weight_path or None,
        clip_cache_dir=cfg.clip_cache_dir or None,
        pretrained=cfg.pretrained,
        image_size=cfg.image_size,
    ).to(device)

    param_stats = raw_model.parameter_summary()
    _log(
        f"Model params: total={param_stats['total']:,} trainable={param_stats['trainable']:,} "
        f"frozen={param_stats['frozen']:,} lora_modules={param_stats['num_lora_modules']}",
        log_file,
        is_main,
    )

    model: torch.nn.Module = (
        DDP(raw_model, device_ids=[local_rank] if device.type == "cuda" else None, find_unused_parameters=False)
        if is_distributed
        else raw_model
    )

    decay_params = []
    no_decay_params = []
    effort_no_decay_params = []
    effort_tokens = ("U_res", "Vh_res", "S_res")
    no_decay_tokens = (
        "router_weight",
        "conflict_weight",
        "router_bias",
        "step_scale",
        "anchor_scale",
        "latent_norm",
        "loop_norm",
        "gammas",
        "gate_bias",
        "layer_scale",
        "U_res",
        "Vh_res",
        "S_res",
    )
    use_effort_lr_group = abs(float(cfg.effort_lr_mult) - 1.0) > 1e-9
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if use_effort_lr_group and any(tok in name for tok in effort_tokens):
            effort_no_decay_params.append(p)
        elif p.ndim <= 1 or name.endswith(".bias") or any(tok in name for tok in no_decay_tokens):
            no_decay_params.append(p)
        else:
            decay_params.append(p)
    trainable_params = decay_params + no_decay_params + effort_no_decay_params
    param_groups = [
        {"params": decay_params, "weight_decay": cfg.weight_decay, "lr_scale": 1.0},
        {"params": no_decay_params, "weight_decay": 0.0, "lr_scale": 1.0},
    ]
    if effort_no_decay_params:
        param_groups.append(
            {
                "params": effort_no_decay_params,
                "weight_decay": 0.0,
                "lr_scale": float(cfg.effort_lr_mult),
            }
        )
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=cfg.lr,
        betas=tuple(cfg.betas),
    )
    scaler = _make_grad_scaler(device, cfg.use_amp)
    ema: Optional[TrainableEMA] = (
        TrainableEMA(raw_model, decay=cfg.ema_decay, use_warmup=True)
        if cfg.ema_decay > 0.0
        else None
    )
    orswa: Optional[OrthogonalResidualSWA] = (
        OrthogonalResidualSWA(
            start_epoch=cfg.residual_swa_start_epoch,
            end_epoch=cfg.residual_swa_end_epoch,
            save_snapshots_dir=(out_dir / "epoch_deltas" if cfg.residual_swa_save_snapshots else None),
        )
        if cfg.residual_swa
        else None
    )
    if orswa is not None:
        _log(
            f"OrthogonalResidualSWA enabled: start_epoch={cfg.residual_swa_start_epoch} "
            f"end_epoch={cfg.residual_swa_end_epoch} save_snapshots={cfg.residual_swa_save_snapshots}",
            log_file,
            is_main,
        )
    if ema is not None:
        _log(
            f"TrainableEMA enabled: decay={cfg.ema_decay} tracked_elements={ema.num_tracked_elements:,} "
            f"(flat_rho={cfg.flat_rho} flat_prob={cfg.flat_prob})",
            log_file,
            is_main,
        )

    start_epoch = 0
    best_score = -1.0
    best_epoch = -1

    if cfg.resume:
        ckpt = torch.load(cfg.resume, map_location="cpu", weights_only=False)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        raw_model.load_state_dict(state, strict=True)
        if isinstance(ckpt, dict) and "optimizer" in ckpt and ckpt["optimizer"] is not None:
            optimizer.load_state_dict(ckpt["optimizer"])
        if isinstance(ckpt, dict) and "scaler" in ckpt and ckpt["scaler"] is not None:
            scaler.load_state_dict(ckpt["scaler"])
        if ema is not None and isinstance(ckpt, dict) and "ema" in ckpt and ckpt["ema"] is not None:
            ema.load_state_dict(ckpt["ema"], device=device)
        if isinstance(ckpt, dict) and "epoch" in ckpt:
            start_epoch = int(ckpt["epoch"]) + 1
        _log(f"Resumed from {cfg.resume} at epoch {start_epoch}", log_file, is_main)

    if is_main and not epoch_csv.exists():
        with open(epoch_csv, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [
                    "epoch",
                    "train_loss",
                    "lr_end",
                    "val_loss",
                    "val_ACC",
                    "val_AUC",
                    "val_AP",
                    "val_F1",
                    "epoch_time_s",
                ]
            )

    history: List[Dict[str, Any]] = []
    t_total = time.time()

    try:
        for epoch in range(start_epoch, cfg.epochs):
            t_ep = time.time()
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)

            model.train()
            optimizer.zero_grad(set_to_none=True)

            loss_sum = 0.0
            n_steps = 0
            last_lr = cfg.lr
            routing_summary = None
            total_iters = max(len(train_loader), 1)

            for it, batch in enumerate(train_loader):
                is_update_step = ((it + 1) % cfg.accum_iter == 0) or ((it + 1) == total_iters)
                if it % cfg.accum_iter == 0:
                    epoch_prog = epoch + (it / total_iters)
                    last_lr = adjust_learning_rate(
                        optimizer,
                        epoch_progress=epoch_prog,
                        lr=cfg.lr,
                        min_lr=cfg.min_lr,
                        epochs=cfg.epochs,
                        warmup_epochs=cfg.warmup_epochs,
                    )

                images = batch["image"].to(device, non_blocking=True)
                labels = batch["label"].to(device, non_blocking=True)
                fwd_kwargs: Dict[str, Any] = {}
                if cfg.domain_rank_weight > 0.0 or cfg.logit_adj_tau != 0.0:
                    dom_list = batch.get("domain", [])
                    if dom_list:
                        if cfg.domain_rank_weight > 0.0:
                            fwd_kwargs["domain_ids"] = torch.tensor(
                                [domain_to_id.get(str(d), 0) for d in dom_list],
                                dtype=torch.long,
                                device=device,
                            )
                        if cfg.logit_adj_tau != 0.0:
                            fwd_kwargs["logit_prior_offset"] = torch.tensor(
                                [domain_prior_logit.get(str(d), 0.0) for d in dom_list],
                                dtype=torch.float32,
                                device=device,
                            )

                sync_ctx = (
                    model.no_sync()
                    if (is_distributed and not is_update_step)
                    else nullcontext()
                )
                with sync_ctx:
                    with _amp_autocast(device, cfg.use_amp):
                        out = model(image=images, label=labels, **fwd_kwargs)
                        loss = out["backward_loss"]

                    loss_val = float(loss.detach().float().item())
                    if not math.isfinite(loss_val):
                        raise RuntimeError(
                            f"Non-finite training loss ({loss_val}) at epoch={epoch} iter={it}"
                        )

                    scaled_loss = loss / float(cfg.accum_iter)
                    scaler.scale(scaled_loss).backward()

                loss_sum += loss_val
                n_steps += 1

                if is_update_step:
                    if cfg.max_grad_norm > 0.0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(trainable_params, cfg.max_grad_norm)
                    scale_before = scaler.get_scale() if cfg.use_amp and device.type == "cuda" else 0.0
                    scaler.step(optimizer)
                    scaler.update()
                    step_applied = (
                        True
                        if not (cfg.use_amp and device.type == "cuda")
                        else (scaler.get_scale() >= scale_before)
                    )
                    if ema is not None and step_applied:
                        ema.update(raw_model)
                    routing_summary = raw_model.update_molr_thresholds(distributed=is_distributed)
                    optimizer.zero_grad(set_to_none=True)

                if cfg.log_interval > 0 and ((it + 1) % cfg.log_interval == 0 or (it + 1) == total_iters):
                    if routing_summary is not None:
                        std_str = (
                            f" route_std={routing_summary['route_depth_std']:.3f}"
                            if "route_depth_std" in routing_summary
                            else ""
                        )
                        routing_log = f" molr_mean_depth={routing_summary['mean_depth']:.3f}{std_str}"
                    else:
                        routing_log = ""
                    _log(
                        f"Epoch [{epoch + 1}/{cfg.epochs}] Iter [{it + 1}/{total_iters}] "
                        f"loss={loss_val:.4f} avg_loss={loss_sum / n_steps:.4f} lr={last_lr:.2e}{routing_log}",
                        log_file,
                        is_main,
                    )

            # Reduce average train loss across ranks
            if is_distributed:
                t_stats = torch.tensor([loss_sum, float(n_steps)], device=device, dtype=torch.float64)
                dist.all_reduce(t_stats, op=dist.ReduceOp.SUM)
                train_loss = float((t_stats[0] / torch.clamp(t_stats[1], min=1.0)).item())
            else:
                train_loss = loss_sum / max(n_steps, 1)

            val_metrics: Dict[str, Any] = {}
            raw_val_metrics: Dict[str, Any] = {}
            if val_loader is not None and ((epoch + 1) % cfg.val_every == 0 or (epoch + 1) == cfg.epochs):
                if ema is not None:
                    raw_val_metrics = _validate(
                        model=model,
                        val_loader=val_loader,
                        device=device,
                        use_amp=cfg.use_amp,
                        is_distributed=is_distributed,
                        world_size=world_size,
                    )
                    with ema.average_parameters(raw_model):
                        val_metrics = _validate(
                            model=model,
                            val_loader=val_loader,
                            device=device,
                            use_amp=cfg.use_amp,
                            is_distributed=is_distributed,
                            world_size=world_size,
                        )
                else:
                    val_metrics = _validate(
                        model=model,
                        val_loader=val_loader,
                        device=device,
                        use_amp=cfg.use_amp,
                        is_distributed=is_distributed,
                        world_size=world_size,
                    )

            ep_time = time.time() - t_ep
            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "lr_end": last_lr,
                "val_loss": val_metrics.get("val_loss"),
                "val_ACC": val_metrics.get("ACC"),
                "val_AUC": val_metrics.get("AUC"),
                "val_AP": val_metrics.get("AP"),
                "val_F1": val_metrics.get("F1"),
                "epoch_time_s": round(ep_time, 2),
            }
            if routing_summary is not None:
                row["molr_routing"] = routing_summary
            if raw_model.patch_mil_head is not None:
                row["patch_mil"] = {
                    "fusion_scale": float(raw_model.patch_mil_head.fusion_scale.detach().float().item()),
                    "depth_weight": float(raw_model.patch_mil_head.depth_weight.detach().float().item()),
                }
            if raw_model._last_orth_stats is not None:
                row["spectral_orth"] = dict(raw_model._last_orth_stats)
            if raw_model.multilayer_cls_head is not None:
                prior_w = torch.softmax(raw_model.multilayer_cls_head.layer_logits.detach().float(), dim=-1)
                top_vals, top_idx = torch.topk(prior_w, k=min(3, prior_w.numel()))
                row["multilayer_cls"] = {
                    "prior_top_layers": [
                        {"block": int(i.item()) + 1, "weight": round(float(v.item()), 4)}
                        for v, i in zip(top_vals, top_idx)
                    ],
                    "gate_weight_norm": float(raw_model.multilayer_cls_head.gate_proj.weight.detach().float().norm().item()),
                }
            if raw_model._last_hydra_stats is not None:
                row["hydra"] = dict(raw_model._last_hydra_stats)
            if raw_model._last_effort_stats is not None:
                row["effort"] = dict(raw_model._last_effort_stats)
            if ema is not None:
                row["ema"] = {
                    "decay": round(ema.current_decay(), 6),
                    "num_updates": int(ema.num_updates),
                    "raw_val_ACC": raw_val_metrics.get("ACC"),
                    "raw_val_AUC": raw_val_metrics.get("AUC"),
                    "raw_val_AP": raw_val_metrics.get("AP"),
                    "raw_val_F1": raw_val_metrics.get("F1"),
                }
            history.append(row)

            if is_main:
                mil_log = ""
                if "patch_mil" in row:
                    mil_log = (
                        f" | mil_fusion={row['patch_mil']['fusion_scale']:.4f}"
                        f" mil_depth_w={row['patch_mil']['depth_weight']:.4f}"
                    )
                orth_log = ""
                if "spectral_orth" in row:
                    orth_log = (
                        f" | orth_rL={row['spectral_orth']['r_L_est']:.4f}"
                        f" orth_rR={row['spectral_orth']['r_R_est']:.4f}"
                    )
                ml_log = ""
                if "multilayer_cls" in row:
                    tops = ",".join(
                        f"B{d['block']}:{d['weight']:.2f}" for d in row["multilayer_cls"]["prior_top_layers"]
                    )
                    ml_log = f" | ml_cls=[{tops}] gate_norm={row['multilayer_cls']['gate_weight_norm']:.3f}"
                hydra_log = ""
                if "hydra" in row:
                    u_str = ",".join(f"{v:.2f}" for v in row["hydra"]["expert_usage"])
                    div_s = f" div={row['hydra']['div_loss']:.4f}" if "div_loss" in row["hydra"] else ""
                    hydra_log = f" | hydra_usage=[{u_str}] ent={row['hydra']['router_entropy']:.3f}{div_s}"
                effort_log = ""
                if "effort" in row:
                    effort_log = (
                        f" | eff_orth={row['effort']['orth_loss']:.5f}"
                        f" eff_ksv={row['effort']['ksv_loss']:.5f}"
                    )
                ema_log = ""
                if "ema" in row:
                    r_acc = row["ema"].get("raw_val_ACC")
                    r_auc = row["ema"].get("raw_val_AUC")
                    if r_acc is not None and r_auc is not None:
                        ema_log = f" | ema_d={row['ema']['decay']:.5f} raw_ACC={r_acc:.4f} raw_AUC={r_auc:.5f}"
                    else:
                        ema_log = f" | ema_d={row['ema']['decay']:.5f} updates={row['ema']['num_updates']}"
                _log(
                    f"Epoch {epoch} done in {ep_time:.1f}s | train_loss={train_loss:.4f} "
                    f"val_ACC={row['val_ACC']} val_AUC={row['val_AUC']} "
                    f"val_AP={row['val_AP']} val_F1={row['val_F1']}{mil_log}{orth_log}{ml_log}{hydra_log}{effort_log}{ema_log}",
                    log_file,
                    is_main,
                )
                with open(epoch_csv, "a", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow(
                        [
                            epoch,
                            f"{train_loss:.6f}",
                            f"{last_lr:.8e}",
                            "" if row["val_loss"] is None else f"{row['val_loss']:.6f}",
                            "" if row["val_ACC"] is None else f"{row['val_ACC']:.6f}",
                            "" if row["val_AUC"] is None else f"{row['val_AUC']:.6f}",
                            "" if row["val_AP"] is None else f"{row['val_AP']:.6f}",
                            "" if row["val_F1"] is None else f"{row['val_F1']:.6f}",
                            f"{ep_time:.2f}",
                        ]
                    )
                with open(jsonl_log, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")

                # Save checkpoints carefully (respecting disk budget)
                # Keep raw weights in checkpoint-last.pth for exact resume; save EMA weights in epoch/best checkpoints.
                _save_checkpoint(
                    out_dir / "checkpoint-last.pth",
                    raw_model,
                    optimizer,
                    scaler,
                    epoch,
                    cfg,
                    val_metrics,
                    ema=ema,
                    use_ema_weights=False,
                )
                if cfg.save_all_epochs or (cfg.save_epoch0 and epoch == 0) or (epoch == cfg.epochs - 1):
                    _save_checkpoint(
                        out_dir / f"checkpoint-{epoch}.pth",
                        raw_model,
                        optimizer,
                        scaler,
                        epoch,
                        cfg,
                        val_metrics,
                        ema=ema,
                        use_ema_weights=(ema is not None),
                    )
                score = val_metrics.get(cfg.select_metric)
                if score is not None and float(score) > best_score:
                    best_score = float(score)
                    best_epoch = epoch
                    _save_checkpoint(
                        out_dir / "checkpoint-best.pth",
                        raw_model,
                        optimizer,
                        scaler,
                        epoch,
                        cfg,
                        val_metrics,
                        ema=ema,
                        use_ema_weights=(ema is not None),
                    )

            if orswa is not None:
                added = orswa.update(raw_model, epoch=epoch, save_snapshot=is_main)
                if added and is_main:
                    _log(
                        f"OR-SWA accumulated epoch {epoch} (total snapshots={orswa.num_snapshots})",
                        log_file,
                        is_main,
                    )

            if is_distributed:
                dist.barrier()

        orswa_summary: Optional[Dict[str, Any]] = None
        if orswa is not None and orswa.num_snapshots > 0:
            merged_model, merged_cfg = orswa.build_merged_model(raw_model, bias_offset=0.0)
            merged_model = merged_model.to(device)
            bias_offset = 0.0
            cal_info: Dict[str, Any] = {"bias_offset": 0.0}
            if val_loader is not None:
                id_logits, id_labels = _collect_val_logits_labels(
                    model=merged_model,
                    val_loader=val_loader,
                    device=device,
                    use_amp=cfg.use_amp,
                    is_distributed=is_distributed,
                    world_size=world_size,
                )
                bias_offset, cal_info = fit_id_bias_offset(id_logits, id_labels)
                with torch.no_grad():
                    merged_model.fc.bias.add_(float(bias_offset))
                merged_cfg["orswa_bias_offset"] = float(bias_offset)

            orswa_summary = {
                "num_snapshots": int(orswa.num_snapshots),
                "epochs": list(orswa.epochs_included),
                **cal_info,
            }
            if is_main:
                orswa_ckpt_path = out_dir / "checkpoint-orswa.pth"
                torch.save(
                    {
                        "model": {k: v.detach().cpu().clone() for k, v in merged_model.state_dict().items()},
                        "epoch": int(orswa.epochs_included[-1]),
                        "config": merged_cfg,
                        "orswa": orswa_summary,
                    },
                    orswa_ckpt_path,
                )
                id_c = cal_info.get("id_calibrated", {})
                id_r = cal_info.get("id_raw", {})
                _log(
                    f"Saved OR-SWA merged checkpoint: {orswa_ckpt_path.name} "
                    f"(snapshots={orswa.epochs_included}, id_bias={bias_offset:+.4f}, "
                    f"ID ACC raw={id_r.get('ACC', 0)*100:.2f}%->cal={id_c.get('ACC', 0)*100:.2f}%, "
                    f"ID AUC={id_c.get('AUC', 0)*100:.2f}%, TNR={id_c.get('TNR', 0)*100:.2f}%, TPR={id_c.get('TPR', 0)*100:.2f}%)",
                    log_file,
                    is_main,
                )
            del merged_model
            if is_distributed:
                dist.barrier()

        total_time = time.time() - t_total
        summary = {
            "status": "completed",
            "epochs_completed": len(history),
            "best_epoch": best_epoch,
            "best_metric_name": cfg.select_metric,
            "best_metric_value": None if best_epoch < 0 else best_score,
            "final_epoch": history[-1] if history else None,
            "orswa": orswa_summary,
            "param_summary": param_stats,
            "total_time_s": round(total_time, 2),
        }
        if is_main:
            with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
            _log(f"Training completed in {total_time:.1f}s. Best {cfg.select_metric}={summary['best_metric_value']} @ epoch {best_epoch}", log_file, is_main)
        return summary
    finally:
        if is_distributed and dist.is_initialized():
            dist.destroy_process_group()
