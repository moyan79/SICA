"""Section 5.6 Robustness Evaluation (Figure 10).

Evaluates SICA against four post-processing degradations on a stratified random
sample of 2,500 real + 2,500 fake OpenMMSec images:
  1. Gaussian Blur
  2. Gaussian Noise
  3. JPEG Compression
  4. Resize (downscale + upscale back)
"""

from __future__ import annotations

import io
import random
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence

import numpy as np
import torch
from PIL import Image, ImageFilter

from sica.engine.evaluator import dump_predictions

ROBUSTNESS_PRESETS: Dict[str, List[float]] = {
    "gaussian_blur": [0.5, 1.0, 1.5, 2.0, 3.0],
    "gaussian_noise": [5.0, 10.0, 15.0, 20.0, 25.0],
    "jpeg_compression": [90, 80, 70, 60, 50, 40],
    "resize": [0.9, 0.75, 0.5, 0.35, 0.25],
}


def sample_balanced_subset(
    samples: Sequence[Dict[str, Any]],
    n_real: int = 2500,
    n_fake: int = 2500,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Sample `n_real` real and `n_fake` fake images deterministically (Section 5.6)."""
    rng = random.Random(seed)
    reals = [s for s in samples if int(s["label"]) == 0]
    fakes = [s for s in samples if int(s["label"]) == 1]

    k_real = min(n_real, len(reals))
    k_fake = min(n_fake, len(fakes))
    chosen = rng.sample(reals, k_real) + rng.sample(fakes, k_fake)
    rng.shuffle(chosen)
    return chosen


def apply_perturbation(
    img: Image.Image,
    perturbation: str,
    severity: float,
    noise_seed: int = 0,
) -> Image.Image:
    """Apply a single post-processing perturbation to a PIL RGB image."""
    p = perturbation.lower().strip()
    img = img.convert("RGB")

    if p == "clean":
        return img

    if p == "gaussian_blur":
        return img.filter(ImageFilter.GaussianBlur(radius=float(severity)))

    if p == "gaussian_noise":
        arr = np.asarray(img, dtype=np.float32)
        rng = np.random.default_rng(noise_seed)
        noise = rng.normal(loc=0.0, scale=float(severity), size=arr.shape)
        noisy = np.clip(arr + noise, 0.0, 255.0).astype(np.uint8)
        return Image.fromarray(noisy, mode="RGB")

    if p == "jpeg_compression":
        quality = int(round(severity))
        quality = min(max(quality, 1), 100)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        return Image.open(buf).convert("RGB")

    if p == "resize":
        scale = float(severity)
        w, h = img.size
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        down = img.resize((nw, nh), resample=Image.BILINEAR)
        return down.resize((w, h), resample=Image.BILINEAR)

    raise ValueError(
        f"Unknown perturbation={perturbation!r}; expected clean|gaussian_blur|gaussian_noise|jpeg_compression|resize"
    )


def make_perturbation_fn(perturbation: str, severity: float, seed: int = 42) -> Callable[[Image.Image], Image.Image]:
    def _fn(im: Image.Image) -> Image.Image:
        return apply_perturbation(im, perturbation=perturbation, severity=severity, noise_seed=seed)

    return _fn


def evaluate_robustness_suite(
    model: torch.nn.Module,
    samples: Sequence[Dict[str, Any]],
    out_dir: str | Path,
    device: torch.device,
    perturbations: Dict[str, Sequence[float]] | None = None,
    image_size: int = 224,
    norm_type: str = "clip",
    batch_size: int = 64,
    num_workers: int = 4,
    use_amp: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run clean + all configured perturbations and collect ACC/AUC/AP/F1 curves."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suite = perturbations or ROBUSTNESS_PRESETS

    report: Dict[str, Any] = {"n_samples": len(samples), "seed": seed, "results": {}}

    # Clean baseline
    clean_metrics = dump_predictions(
        model=model,
        samples=samples,
        out_csv=out_dir / "clean.csv",
        device=device,
        image_size=image_size,
        norm_type=norm_type,
        batch_size=batch_size,
        num_workers=num_workers,
        use_amp=use_amp,
        split_name="clean",
        post_process_fn=None,
        log_interval=0,
    )
    report["results"]["clean"] = clean_metrics["global_micro"]

    for pert_name, severities in suite.items():
        report["results"][pert_name] = {}
        for sev in severities:
            tag = f"{pert_name}_{sev}"
            metrics = dump_predictions(
                model=model,
                samples=samples,
                out_csv=out_dir / f"{tag}.csv",
                device=device,
                image_size=image_size,
                norm_type=norm_type,
                batch_size=batch_size,
                num_workers=num_workers,
                use_amp=use_amp,
                split_name=tag,
                post_process_fn=make_perturbation_fn(pert_name, float(sev), seed=seed),
                log_interval=0,
            )
            report["results"][pert_name][str(sev)] = metrics["global_micro"]

    return report
