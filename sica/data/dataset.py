"""OpenMMSecV2 Dataset for SICA training and audit-grade evaluation.

Corrupted/unreadable image policy (matching official SICA baseline protocol):
  - Training (`strict_eval=False`): if an image fails to open/decode, deterministically
    fall back to the next readable sample without crashing the DataLoader.
  - Evaluation (`strict_eval=True`): NEVER substitute an unreadable image; return
    `valid=False` with the exact exception string so the evaluator skips it cleanly
    and records it in `*.skipped.json` with accurate evaluated denominators.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence

import torch
from PIL import Image, ImageFile
from torch.utils.data import Dataset

from .transforms import build_eval_transform, build_train_transform

# Allow truncated JPEGs only if PIL would otherwise fail? Keep strict=False default off
# so corrupted-image behavior aligns with PIL defaults in ForensicHub.
ImageFile.LOAD_TRUNCATED_IMAGES = False


class OpenMMSecDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[Dict[str, Any]],
        image_size: int = 224,
        is_train: bool = True,
        norm_type: str = "clip",
        strict_eval: bool = False,
        transform: Optional[Callable[[Image.Image], torch.Tensor]] = None,
        post_process_fn: Optional[Callable[[Image.Image], Image.Image]] = None,
        max_retry: int = 32,
    ):
        self.samples = list(samples)
        self.image_size = int(image_size)
        self.is_train = bool(is_train)
        self.strict_eval = bool(strict_eval)
        self.post_process_fn = post_process_fn
        self.max_retry = int(max_retry)
        if transform is not None:
            self.transform = transform
        elif is_train:
            self.transform = build_train_transform(image_size=image_size, norm_type=norm_type)
        else:
            self.transform = build_eval_transform(image_size=image_size, norm_type=norm_type)

    def __len__(self) -> int:
        return len(self.samples)

    def _load_one(self, sample: Dict[str, Any]) -> torch.Tensor:
        with Image.open(sample["path"]) as im:
            im = im.convert("RGB")
            if self.post_process_fn is not None:
                im = self.post_process_fn(im)
            return self.transform(im)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if self.strict_eval:
            s = self.samples[idx]
            try:
                tensor = self._load_one(s)
                return {
                    "valid": True,
                    "error": "",
                    "image": tensor,
                    "label": torch.tensor(float(s["label"]), dtype=torch.float32),
                    "meta": s,
                }
            except Exception as exc:
                return {
                    "valid": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "image": None,
                    "label": torch.tensor(float(s["label"]), dtype=torch.float32),
                    "meta": s,
                }

        n = len(self.samples)
        attempts = min(n, max(1, self.max_retry))
        last_err: Optional[Exception] = None
        for offset in range(attempts):
            s = self.samples[(idx + offset) % n]
            try:
                tensor = self._load_one(s)
                return {
                    "image": tensor,
                    "label": torch.tensor(float(s["label"]), dtype=torch.float32),
                    "domain": s["domain"],
                    "path": s["path"],
                }
            except Exception as exc:
                last_err = exc
                continue
        raise RuntimeError(
            f"Failed to load any readable image after {attempts} attempts starting at idx={idx}: {last_err}"
        )


def eval_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Collate function for `strict_eval=True` that separates valid items and skipped items."""
    valid_images = []
    valid_labels = []
    valid_metas = []
    skipped = []

    for item in batch:
        if item["valid"]:
            valid_images.append(item["image"])
            valid_labels.append(item["label"])
            valid_metas.append(item["meta"])
        else:
            meta = item["meta"]
            skipped.append(
                {
                    "path": meta.get("raw_path", meta.get("path", "")),
                    "resolved_path": meta.get("path", ""),
                    "label": meta.get("label"),
                    "domain": meta.get("domain"),
                    "reason": item["error"],
                }
            )

    if valid_images:
        images = torch.stack(valid_images, dim=0)
        labels = torch.stack(valid_labels, dim=0)
    else:
        images = None
        labels = None

    return {
        "images": images,
        "labels": labels,
        "metas": valid_metas,
        "skipped": skipped,
    }
