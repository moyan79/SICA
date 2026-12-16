#!/usr/bin/env python3
"""Evaluate a trained SICA checkpoint on single manifest or full OpenMMSecV2 ID + 4 OOD splits."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sica.data.manifest import load_manifest
from sica.engine.evaluator import (
    aggregate_predictions,
    dump_predictions,
    format_metrics_markdown,
    load_predictions_csv,
)
from sica.models.sica_model import CLIP_LORA_PURE

FULL_SPLITS = [
    ("id_test", "id_test.json"),
    ("deepfake_ood", "deepfake_ood.json"),
    ("aigc_ood", "aigc_ood.json"),
    ("iml_ood", "iml_ood.json"),
    ("doc_ood", "doc_ood.json"),
]


def load_model_from_checkpoint(
    checkpoint_path: str,
    model_name: str,
    lora_r: int,
    lora_alpha: float,
    lora_qkv: str,
    lora_apply_out_proj: bool,
    tune_mode: str,
    clip_weight_path: str,
    clip_cache_dir: str,
    pretrained: bool,
    device: torch.device,
    lora_type: str = "",
    loop_steps: int = None,
    molr_inference_steps: int = None,
) -> CLIP_LORA_PURE:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}

    # Prefer checkpoint-recorded architecture parameters unless explicitly overridden
    m_name = model_name or cfg.get("model_name", "ViT-L/14")
    r_val = lora_r if lora_r is not None else int(cfg.get("lora_r", 8))
    alpha_val = lora_alpha if lora_alpha is not None else float(cfg.get("lora_alpha", 16.0))
    qkv_val = lora_qkv or cfg.get("lora_qkv", "qkv")
    out_proj_val = lora_apply_out_proj if lora_apply_out_proj is not None else bool(cfg.get("lora_apply_out_proj", True))
    mode_val = tune_mode or cfg.get("tune_mode", "lora")
    lora_type_val = lora_type or cfg.get("lora_type", "standard")
    loop_steps_val = loop_steps if loop_steps is not None else int(cfg.get("loop_steps", 3))
    loop_init_gamma_val = float(cfg.get("loop_init_gamma", 0.1))
    loop_act_val = str(cfg.get("loop_activation", "gelu"))
    loop_inj_val = bool(cfg.get("loop_input_injection", True))
    loop_norm_val = bool(cfg.get("loop_use_norm", True))
    loop_groups_val = int(cfg.get("loop_groups", 4))
    loop_layer_scale_val = bool(cfg.get("loop_layer_scale", True))

    model = CLIP_LORA_PURE(
        name=m_name,
        num_classes=1,
        lora_r=r_val,
        lora_alpha=alpha_val,
        lora_qkv=qkv_val,
        lora_apply_out_proj=out_proj_val,
        lora_type=lora_type_val,
        loop_steps=loop_steps_val,
        loop_init_gamma=loop_init_gamma_val,
        loop_activation=loop_act_val,
        loop_input_injection=loop_inj_val,
        loop_use_norm=loop_norm_val,
        loop_groups=loop_groups_val,
        loop_layer_scale=loop_layer_scale_val,
        molr_max_steps=int(cfg.get("molr_max_steps", 2)),
        molr_threshold_lr=float(cfg.get("molr_threshold_lr", 1e-3)),
        fa_shallow_blocks=int(cfg.get("fa_shallow_blocks", 8)),
        fa_shallow_groups=int(cfg.get("fa_shallow_groups", 2)),
        fa_deep_groups=int(cfg.get("fa_deep_groups", 0)),
        fa_conflict_router=bool(cfg.get("fa_conflict_router", True)),
        fa_spatial_conv=bool(cfg.get("fa_spatial_conv", True)),
        fa_anchor_init=float(cfg.get("fa_anchor_init", 0.5)),
        fa_global_budget=bool(cfg.get("fa_global_budget", True)),
        fa_shallow_effort=bool(cfg.get("fa_shallow_effort", False)),
        fa_deep_tail_svd_init=bool(cfg.get("fa_deep_tail_svd_init", False)),
        use_patch_mil=bool(cfg.get("use_patch_mil", False)),
        patch_mil_topk=int(cfg.get("patch_mil_topk", 16)),
        patch_mil_attn_dim=int(cfg.get("patch_mil_attn_dim", 16)),
        patch_mil_aux_weight=float(cfg.get("patch_mil_aux_weight", 0.2)),
        patch_mil_fusion_init=float(cfg.get("patch_mil_fusion_init", 0.1)),
        patch_mil_depth_weight_init=float(cfg.get("patch_mil_depth_weight_init", 1.0)),
        patch_mil_dropout=float(cfg.get("patch_mil_dropout", 0.1)),
        use_multilayer_cls=bool(cfg.get("use_multilayer_cls", False)),
        multilayer_cls_dropout=float(cfg.get("multilayer_cls_dropout", 0.1)),
        hydra_experts=int(cfg.get("hydra_experts", 4)),
        hydra_shallow_blocks=int(cfg.get("hydra_shallow_blocks", 8)),
        hydra_balance_weight=float(cfg.get("hydra_balance_weight", 0.01)),
        hydra_div_weight=float(cfg.get("hydra_div_weight", 0.05)),
        hydra_router_dropout=float(cfg.get("hydra_router_dropout", 0.1)),
        effort_r=int(cfg.get("effort_r", 6)),
        effort_k_main=int(cfg.get("effort_k_main", 256)),
        effort_orth_weight=float(cfg.get("effort_orth_weight", 0.1)),
        effort_ksv_weight=float(cfg.get("effort_ksv_weight", 0.05)),
        effort_s_floor=float(cfg.get("effort_s_floor", 0.05)),
        effort_shallow_blocks=int(cfg.get("effort_shallow_blocks", 0)),
        effort_k_main_shallow=int(cfg.get("effort_k_main_shallow", 0)),
        effort_s_floor_shallow=float(cfg.get("effort_s_floor_shallow", 0.0)),
        effort_orth_weight_shallow=float(cfg.get("effort_orth_weight_shallow", -1.0)),
        tune_mode=mode_val,
        clip_weight_path=clip_weight_path or None,
        clip_cache_dir=clip_cache_dir or None,
        pretrained=pretrained,
    )

    if isinstance(ckpt, dict) and "model" in ckpt:
        state_dict = ckpt["model"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
    else:
        state_dict = ckpt

    missing, unexpected = model.load_state_dict(state_dict, strict=(lora_type_val in {"molr", "fa_molr", "hydra", "effort"}))
    if missing:
        print(f"[eval] WARNING missing keys ({len(missing)}): {missing[:5]}", flush=True)
    if unexpected:
        print(f"[eval] WARNING unexpected keys ({len(unexpected)}): {unexpected[:5]}", flush=True)

    if molr_inference_steps is not None:
        model.set_molr_inference_steps(molr_inference_steps)
    return model.to(device).eval()


def _concat_csvs(src_paths: List[Path], dst_path: Path) -> None:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    header_written = False
    with open(dst_path, "w", newline="", encoding="utf-8") as fout:
        writer = None
        for p in src_paths:
            with open(p, "r", newline="", encoding="utf-8") as fin:
                reader = csv.reader(fin)
                header = next(reader)
                if not header_written:
                    writer = csv.writer(fout)
                    writer.writerow(header)
                    header_written = True
                for row in reader:
                    writer.writerow(row)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate SICA checkpoint on OpenMMSecV2.")
    p.add_argument("--checkpoint", required=True, help="Path to trained checkpoint (.pth).")
    p.add_argument("--output-dir", required=True, help="Directory for predictions & metric reports.")
    p.add_argument("--manifest", default="", help="Single manifest JSON to evaluate.")
    p.add_argument("--split-name", default="eval", help="Split name when using --manifest.")
    p.add_argument(
        "--manifest-dir",
        default=os.environ.get("MANIFEST_DIR", ""),
        help="OpenMMSecV2 jsons_v4 directory for full ID + 4 OOD domain evaluation.",
    )
    p.add_argument("--path-prefix-from", default=os.environ.get("PATH_PREFIX_FROM", ""))
    p.add_argument("--path-prefix-to", default=os.environ.get("PATH_PREFIX_TO", ""))

    # Model overrides (inferred from checkpoint config by default)
    p.add_argument("--model-name", default="")
    p.add_argument("--lora-r", type=int, default=None)
    p.add_argument("--lora-alpha", type=float, default=None)
    p.add_argument("--lora-qkv", default="")
    p.add_argument("--lora-type", default="")
    p.add_argument("--loop-steps", type=int, default=None)
    p.add_argument("--molr-inference-steps", type=int, default=None, help="MoLR evaluation depth in [0, trained maximum].")
    p.add_argument("--tune-mode", default="")
    p.add_argument("--clip-weight-path", default=os.environ.get("CLIP_WEIGHT_PATH", ""))
    p.add_argument("--clip-cache-dir", default=os.environ.get("CLIP_CACHE_DIR", ""))
    p.add_argument("--no-pretrained", action="store_true", default=False)

    # Inference settings
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--norm-type", default="clip")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--no-amp", action="store_true", default=False)
    p.add_argument("--limit", type=int, default=0, help="Debug limit per split (0=all).")
    return p.parse_args()


def _write_reports(metrics: Dict[str, Any], out_dir: Path, name: str) -> None:
    (out_dir / "metrics").mkdir(parents=True, exist_ok=True)
    with open(out_dir / "metrics" / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with open(out_dir / "metrics" / f"{name}.md", "w", encoding="utf-8") as f:
        f.write(format_metrics_markdown(metrics))


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = out_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    model = load_model_from_checkpoint(
        checkpoint_path=args.checkpoint,
        model_name=args.model_name,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_qkv=args.lora_qkv,
        lora_apply_out_proj=None,
        tune_mode=args.tune_mode,
        lora_type=args.lora_type,
        loop_steps=args.loop_steps,
        molr_inference_steps=args.molr_inference_steps,
        clip_weight_path=args.clip_weight_path,
        clip_cache_dir=args.clip_cache_dir,
        pretrained=not args.no_pretrained,
        device=device,
    )

    if args.manifest:
        samples = load_manifest(
            args.manifest,
            path_prefix_from=args.path_prefix_from,
            path_prefix_to=args.path_prefix_to,
            limit=args.limit,
        )
        metrics = dump_predictions(
            model=model,
            samples=samples,
            out_csv=pred_dir / f"{args.split_name}.csv",
            device=device,
            image_size=args.image_size,
            norm_type=args.norm_type,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            use_amp=not args.no_amp,
            threshold=args.threshold,
            split_name=args.split_name,
        )
        _write_reports(metrics, out_dir, args.split_name)
        print(json.dumps(metrics["paper_protocol"]["overall_macro_domain"], indent=2))
        return

    if not args.manifest_dir:
        raise ValueError("Provide either --manifest or --manifest-dir (or set MANIFEST_DIR).")

    man_dir = Path(args.manifest_dir)
    all_summaries: Dict[str, Any] = {}
    ood_csvs: List[Path] = []

    for split_name, filename in FULL_SPLITS:
        man_path = man_dir / filename
        if not man_path.is_file():
            print(f"[eval] Skipping missing manifest: {man_path}", flush=True)
            continue
        samples = load_manifest(
            man_path,
            path_prefix_from=args.path_prefix_from,
            path_prefix_to=args.path_prefix_to,
            limit=args.limit,
        )
        csv_path = pred_dir / f"{split_name}.csv"
        metrics = dump_predictions(
            model=model,
            samples=samples,
            out_csv=csv_path,
            device=device,
            image_size=args.image_size,
            norm_type=args.norm_type,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            use_amp=not args.no_amp,
            threshold=args.threshold,
            split_name=split_name,
        )
        _write_reports(metrics, out_dir, split_name)
        all_summaries[split_name] = {
            "global_micro": metrics["global_micro"],
            "paper_domain_avg": metrics["paper_protocol"]["overall_macro_domain"],
            "n_evaluated": metrics["n_evaluated"],
            "n_skipped": metrics["n_skipped"],
        }
        if split_name.endswith("_ood"):
            ood_csvs.append(csv_path)

    # Derive total_ood_test by concatenating the 4 pairwise-disjoint OOD domain CSVs
    if len(ood_csvs) == 4:
        total_csv = pred_dir / "total_ood_test.csv"
        _concat_csvs(ood_csvs, total_csv)
        rows = load_predictions_csv(total_csv)
        total_metrics = aggregate_predictions(rows, threshold=args.threshold, split_name="total_ood_test")
        _write_reports(total_metrics, out_dir, "total_ood_test")
        all_summaries["total_ood_test"] = {
            "global_micro": total_metrics["global_micro"],
            "direct_macro_domain": total_metrics["direct_macro_domain"],
            "paper_overall_macro_domain": total_metrics["paper_protocol"]["overall_macro_domain"],
        }

    with open(out_dir / "metrics" / "summary_all.json", "w", encoding="utf-8") as f:
        json.dump(all_summaries, f, indent=2)
    print(json.dumps(all_summaries, indent=2))


if __name__ == "__main__":
    main()
