"""Image preprocessing & augmentation matching SICA / ForensicHub `AIGCTransform`.

Exact pipeline (matching `ForensicHub/tasks/aigc/transforms/aigc_transforms.py` and
`AIGCLabelDataset._make_output`):
  1. PIL RGB conversion + PIL resize to (image_size, image_size) [default 224x224]
  2. Training augmentations (when `is_train=True`):
       - HorizontalFlip(p=0.5)
       - VerticalFlip(p=0.5)
       - RandomBrightnessContrast(brightness_limit=(-0.1, 0.1), contrast_limit=0.1, p=1.0)
       - ImageCompression(quality 70..100, p=0.2)
       - RandomRotate90(p=0.5)
       - GaussianBlur(blur_limit=(3, 7), p=0.2)
  3. Normalization (`clip` by default: mean=(0.48145466, 0.4578275, 0.40821073),
     std=(0.26862954, 0.26130258, 0.27577711)) and CHW float32 Tensor conversion.

Uses `albumentations` when installed (identical to ForensicHub on A40) and falls back
gracefully to an equivalent pure-PIL/PyTorch implementation when albumentations is
unavailable (e.g., lightweight local unit testing).
"""

from __future__ import annotations

import io
import random
from typing import Callable, Tuple

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
STANDARD_MEAN = (0.5, 0.5, 0.5)
STANDARD_STD = (0.5, 0.5, 0.5)


def _get_mean_std(norm_type: str) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    nt = norm_type.lower().strip()
    if nt == "clip":
        return CLIP_MEAN, CLIP_STD
    if nt in ("imagenet", "image_net"):
        return IMAGENET_MEAN, IMAGENET_STD
    if nt == "standard":
        return STANDARD_MEAN, STANDARD_STD
    if nt == "none":
        return (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
    raise ValueError(f"Unsupported norm_type={norm_type!r}; expected clip|imagenet|standard|none")


def _try_build_albu_train():
    try:
        import albumentations as albu
    except ImportError:
        return None

    # Handle albumentations 1.3.x (quality_lower/upper) and 1.4+/2.x (quality_range)
    try:
        comp = albu.ImageCompression(quality_lower=70, quality_upper=100, p=0.2)
    except TypeError:
        comp = albu.ImageCompression(quality_range=(70, 100), p=0.2)

    return albu.Compose(
        [
            albu.HorizontalFlip(p=0.5),
            albu.VerticalFlip(p=0.5),
            albu.RandomBrightnessContrast(brightness_limit=(-0.1, 0.1), contrast_limit=0.1, p=1.0),
            comp,
            albu.RandomRotate90(p=0.5),
            albu.GaussianBlur(blur_limit=(3, 7), p=0.2),
        ]
    )


def _try_build_albu_post(norm_type: str):
    try:
        import albumentations as albu
        from albumentations.pytorch import ToTensorV2
    except ImportError:
        return None

    nt = norm_type.lower().strip()
    if nt == "none":
        return albu.Compose([albu.ToFloat(max_value=255.0), ToTensorV2()])
    mean, std = _get_mean_std(nt)
    return albu.Compose([albu.Normalize(mean=list(mean), std=list(std)), ToTensorV2()])


def _pil_fallback_train_aug(img: Image.Image) -> Image.Image:
    """Equivalent PIL fallback when albumentations is not installed."""
    if random.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    if random.random() < 0.5:
        img = img.transpose(Image.FLIP_TOP_BOTTOM)
    # Brightness / contrast jitter
    b_factor = 1.0 + random.uniform(-0.1, 0.1)
    c_factor = 1.0 + random.uniform(-0.1, 0.1)
    img = ImageEnhance.Brightness(img).enhance(b_factor)
    img = ImageEnhance.Contrast(img).enhance(c_factor)
    if random.random() < 0.2:
        quality = random.randint(70, 100)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        img = Image.open(buf).convert("RGB")
    if random.random() < 0.5:
        k = random.choice([0, 1, 2, 3])
        if k > 0:
            img = img.rotate(90 * k)
    if random.random() < 0.2:
        radius = random.choice([1.0, 1.5, 2.0])
        img = img.filter(ImageFilter.GaussianBlur(radius=radius))
    return img


def _numpy_to_normalized_tensor(arr: np.ndarray, norm_type: str) -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).float() / 255.0
    if norm_type.lower().strip() != "none":
        mean, std = _get_mean_std(norm_type)
        mean_t = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        std_t = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
        t = (t - mean_t) / std_t
    return t


class SICAImageTransform:
    """Callable image transform matching ForensicHub AIGCLabelDataset + AIGCTransform."""

    def __init__(
        self,
        image_size: int = 224,
        is_train: bool = True,
        norm_type: str = "clip",
        use_albumentations: bool = True,
    ):
        self.image_size = int(image_size)
        self.is_train = bool(is_train)
        self.norm_type = norm_type
        self._albu_train = _try_build_albu_train() if (use_albumentations and is_train) else None
        self._albu_post = _try_build_albu_post(norm_type) if use_albumentations else None

    def __call__(self, img: Image.Image) -> torch.Tensor:
        img = img.convert("RGB").resize((self.image_size, self.image_size))
        if self._albu_post is not None:
            arr = np.array(img)
            if self.is_train and self._albu_train is not None:
                arr = self._albu_train(image=arr)["image"]
            return self._albu_post(image=arr)["image"].float()

        if self.is_train:
            img = _pil_fallback_train_aug(img)
        return _numpy_to_normalized_tensor(np.array(img), self.norm_type)


def build_train_transform(
    image_size: int = 224,
    norm_type: str = "clip",
    use_albumentations: bool = True,
) -> Callable[[Image.Image], torch.Tensor]:
    return SICAImageTransform(
        image_size=image_size,
        is_train=True,
        norm_type=norm_type,
        use_albumentations=use_albumentations,
    )


def build_eval_transform(
    image_size: int = 224,
    norm_type: str = "clip",
    use_albumentations: bool = True,
) -> Callable[[Image.Image], torch.Tensor]:
    return SICAImageTransform(
        image_size=image_size,
        is_train=False,
        norm_type=norm_type,
        use_albumentations=use_albumentations,
    )
