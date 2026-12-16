#!/usr/bin/env python3
"""Audit a SICA checkpoint: SHA256, state_dict schema, LoRA keys, and finite tensor check."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict

import torch


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def verify_checkpoint(path: Path) -> Dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "model" in ckpt:
        sd = ckpt["model"]
        top_keys = sorted(ckpt.keys())
        epoch = ckpt.get("epoch")
        config = ckpt.get("config", {})
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        sd = ckpt["state_dict"]
        top_keys = sorted(ckpt.keys())
        epoch = ckpt.get("epoch")
        config = {}
    else:
        sd = ckpt
        top_keys = ["<raw_state_dict>"]
        epoch = None
        config = {}

    lora_a_keys = [
        k for k in sd
        if k.endswith(".0.A") or k.endswith("_lora.A") or k.endswith(".lora.A")
        or k.endswith("_molr.A") or k.endswith(".molr.A")
        or k.endswith("_hydra.A") or k.endswith(".hydra.A")
        or k.endswith(".Vh_res")
        or (k.startswith("shared_lora_bases.") and k.endswith(".A"))
    ]
    lora_b_keys = [
        k for k in sd
        if k.endswith(".0.B") or k.endswith("_lora.B") or k.endswith(".lora.B")
        or k.endswith("_molr.B") or k.endswith(".molr.B")
        or k.endswith("_hydra.B_experts") or k.endswith(".hydra.B_experts")
        or k.endswith(".U_res") or k.endswith(".S_res")
        or (k.startswith("shared_lora_bases.") and k.endswith(".B"))
    ]
    loop_extra_keys = [
        k for k in sd
        if (".loop_proj." in k or ".loop_norm." in k or k.endswith(".gammas")
            or ".gate_proj." in k or k.endswith(".gate_bias")
            or k.endswith(".layer_scale") or ".attn.router." in k)
    ]
    molr_keys = [
        k for k in sd
        if k.endswith(".latent_weight") or k.endswith(".router_weight")
        or k.endswith(".conflict_weight") or k.endswith(".router_bias")
        or k.endswith(".step_scale") or k.endswith(".anchor_scale")
        or ".latent_norm." in k or ".spatial_conv." in k
    ]
    fc_keys = [
        k for k in sd
        if k.startswith("fc.") or k.startswith("patch_mil_head.") or k.startswith("multilayer_cls_head.")
    ]

    total_numel = 0
    non_finite_keys = []
    for k, v in sd.items():
        if isinstance(v, torch.Tensor):
            total_numel += int(v.numel())
            if v.is_floating_point() and not torch.isfinite(v).all():
                non_finite_keys.append(k)

    lora_numel = sum(int(sd[k].numel()) for k in lora_a_keys + lora_b_keys)
    loop_extra_numel = sum(int(sd[k].numel()) for k in loop_extra_keys if isinstance(sd[k], torch.Tensor))
    molr_numel = sum(int(sd[k].numel()) for k in molr_keys)
    fc_numel = sum(int(sd[k].numel()) for k in fc_keys if isinstance(sd[k], torch.Tensor))

    return {
        "checkpoint": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "top_keys": top_keys,
        "epoch": epoch,
        "config": config,
        "num_state_dict_tensors": len(sd),
        "total_elements": total_numel,
        "num_lora_A": len(lora_a_keys),
        "num_lora_B": len(lora_b_keys),
        "lora_elements": lora_numel,
        "loop_extra_elements": loop_extra_numel,
        "molr_extra_elements": molr_numel,
        "fc_elements": fc_numel,
        "trainable_lora_plus_fc_elements": lora_numel + loop_extra_numel + molr_numel + fc_numel,
        "non_finite_keys": non_finite_keys,
        "passed": (len(non_finite_keys) == 0 and len(fc_keys) >= 2),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Verify SICA checkpoint integrity.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out-json", default="")
    args = p.parse_args()

    res = verify_checkpoint(Path(args.checkpoint))
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))
    if not res["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
