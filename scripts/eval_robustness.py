#!/usr/bin/env python3
"""Section 5.6 Robustness Evaluation CLI (Gaussian Blur / Noise / JPEG / Resize)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate import load_model_from_checkpoint
from sica.analysis.robustness import evaluate_robustness_suite, sample_balanced_subset
from sica.data.manifest import load_manifest


def main() -> None:
    p = argparse.ArgumentParser(description="Run Section 5.6 post-processing robustness evaluation.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--manifest", required=True, help="OpenMMSec OOD manifest (e.g., total_ood_test.json).")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--n-real", type=int, default=2500)
    p.add_argument("--n-fake", type=int, default=2500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--path-prefix-from", default=os.environ.get("PATH_PREFIX_FROM", ""))
    p.add_argument("--path-prefix-to", default=os.environ.get("PATH_PREFIX_TO", ""))
    p.add_argument("--clip-weight-path", default=os.environ.get("CLIP_WEIGHT_PATH", ""))
    p.add_argument("--clip-cache-dir", default=os.environ.get("CLIP_CACHE_DIR", ""))
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--no-amp", action="store_true", default=False)
    args = p.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    model = load_model_from_checkpoint(
        checkpoint_path=args.checkpoint,
        model_name="",
        lora_r=None,
        lora_alpha=None,
        lora_qkv="",
        lora_apply_out_proj=None,
        tune_mode="",
        clip_weight_path=args.clip_weight_path,
        clip_cache_dir=args.clip_cache_dir,
        pretrained=True,
        device=device,
    )

    all_samples = load_manifest(
        args.manifest,
        path_prefix_from=args.path_prefix_from,
        path_prefix_to=args.path_prefix_to,
    )
    subset = sample_balanced_subset(all_samples, n_real=args.n_real, n_fake=args.n_fake, seed=args.seed)

    report = evaluate_robustness_suite(
        model=model,
        samples=subset,
        out_dir=args.output_dir,
        device=device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_amp=not args.no_amp,
        seed=args.seed,
    )
    out_path = Path(args.output_dir) / "robustness_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
