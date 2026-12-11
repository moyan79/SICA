#!/usr/bin/env python3
"""Section 4.3 SVD Spectral Analysis CLI (Outside Energy Ratio & Cosine Similarity)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sica.analysis.spectral import (
    analyze_checkpoint_spectrum,
    extract_attention_deltas_from_fft_states,
    extract_attention_deltas_from_sica_state,
)
from sica.models.clip_backbone import load_clip_backbone


def _load_state(path: str) -> Dict[str, torch.Tensor]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "model" in ckpt:
        return ckpt["model"]
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        return ckpt["state_dict"]
    return ckpt


def main() -> None:
    p = argparse.ArgumentParser(description="Run Section 4.3 SVD spectral analysis on SICA / FFT checkpoints.")
    p.add_argument("--sica-ckpt", default="", help="Path to trained SICA (LoRA) checkpoint.")
    p.add_argument("--fft-ckpt", default="", help="Path to trained FFT checkpoint.")
    p.add_argument("--base-clip", default="", help="Local pretrained CLIP .pt path (needed for FFT delta W - W0).")
    p.add_argument("--lora-alpha", type=float, default=16.0)
    p.add_argument("--lora-r", type=int, default=8)
    p.add_argument("--k-values", type=int, nargs="+", default=[1, 4, 8, 16, 32, 64, 128, 256, 512, 768])
    p.add_argument("--out-dir", required=True, help="Output directory for JSON/CSV spectral reports.")
    args = p.parse_args()

    if not args.sica_ckpt and not args.fft_ckpt:
        raise ValueError("Provide at least one of --sica-ckpt or --fft-ckpt.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report: Dict[str, object] = {}

    if args.sica_ckpt:
        sd = _load_state(args.sica_ckpt)
        pairs = extract_attention_deltas_from_sica_state(sd, lora_alpha=args.lora_alpha, lora_r=args.lora_r)
        report["sica"] = analyze_checkpoint_spectrum(pairs, k_values=args.k_values)

    if args.fft_ckpt:
        if not args.base_clip:
            raise ValueError("--fft-ckpt requires --base-clip to compute ΔW = W_fft - W_0.")
        base_clip = load_clip_backbone(name="ViT-L/14", clip_weight_path=args.base_clip, pretrained=True)
        fft_sd = _load_state(args.fft_ckpt)
        pairs = extract_attention_deltas_from_fft_states(base_clip.state_dict(), fft_sd)
        report["fft"] = analyze_checkpoint_spectrum(pairs, k_values=args.k_values)

    with open(out_dir / "spectral_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Also write compact CSV for plotting Fig. 5
    with open(out_dir / "spectral_curves.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "k", "r_L", "r_R", "sim_L", "sim_R"])
        for method, res in report.items():
            for k, vals in res["mean_over_layers"].items():
                w.writerow([method, k, f"{vals['r_L']:.6f}", f"{vals['r_R']:.6f}", f"{vals['sim_L']:.6f}", f"{vals['sim_R']:.6f}"])

    summary = {m: r["mean_over_layers"] for m, r in report.items()}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
