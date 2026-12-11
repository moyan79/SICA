"""OpenMMSecV2 manifest loading, path remapping, and SD/LODO domain filtering.

Supports the released OpenMMSecV2 `jsons_v4` schema:
  {
    "domain": "deepfake" | "AIGC" | "IMDL" | "Doc",
    "image": "...",
    "label": 0 | 1,
    "mani_type": str | None,
    "sub_mani_type": str | None,
    "ori_dataset": str | None,
    "real_source": str | None,
    "path": "/mnt/public/public_datasets/OpenMMSecV2/...",
    "mask": str | None
  }
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

CANONICAL_DOMAINS = ("Deepfake", "AIGC", "IMDL", "Doc")

DOMAIN_ALIASES: Dict[str, str] = {
    "deepfake": "Deepfake",
    "df": "Deepfake",
    "aigc": "AIGC",
    "imdl": "IMDL",
    "iml": "IMDL",
    "doc": "Doc",
    "document": "Doc",
}

# Paper Table 2 primary faking type display order per domain
PRIMARY_TYPE_ORDER: Dict[str, List[str]] = {
    "Deepfake": ["EntireFaceSynthesis", "FaceEditing", "FaceReenactment", "FaceSwap"],
    "AIGC": [
        "Gan",
        "Latent Diffusion",
        "Pixel Diffusion",
        "Autoregressive Model",
        "Commercial",
        "Other",
    ],
    "IMDL": ["Generative", "Non-Generative"],
    "Doc": ["AIGC", "non-AIGC"],
}

PRIMARY_TYPE_SHORT: Dict[str, str] = {
    "EntireFaceSynthesis": "EFS",
    "FaceEditing": "FE",
    "FaceReenactment": "FR",
    "FaceSwap": "FS",
    "Gan": "GAN",
    "Latent Diffusion": "Lat-Diff",
    "Pixel Diffusion": "Pix-Diff",
    "Autoregressive Model": "AR",
    "Commercial": "Comm",
    "Other": "Other",
    "Generative": "Gen",
    "Non-Generative": "Non-Gen",
    "AIGC": "AIGC",
    "non-AIGC": "Non-AIGC",
}


def normalize_domain(domain: Optional[str], path_hint: str = "") -> str:
    """Map raw manifest domain string to canonical name in {'Deepfake','AIGC','IMDL','Doc'}."""
    if domain:
        key = str(domain).strip().lower()
        if key in DOMAIN_ALIASES:
            return DOMAIN_ALIASES[key]
        if "deepfake" in key or "face" in key:
            return "Deepfake"
        if "aigc" in key or "genimage" in key or "diffusion" in key:
            return "AIGC"
        if "iml" in key or "manip" in key:
            return "IMDL"
        if "doc" in key or "tamper" in key:
            return "Doc"

    p = str(path_hint).lower()
    if "/deepfake/" in p or "faceforensic" in p:
        return "Deepfake"
    if "/aigc/" in p or "genimage" in p:
        return "AIGC"
    if "/doc/" in p or "doctamper" in p:
        return "Doc"
    return "IMDL"


def rewrite_image_path(
    raw_path: str,
    manifest_dir: Optional[str] = None,
    path_prefix_from: str = "",
    path_prefix_to: str = "",
) -> str:
    """Remap leading path prefix without mutating public manifests."""
    p = str(raw_path)
    if path_prefix_from and p.startswith(path_prefix_from):
        p = path_prefix_to + p[len(path_prefix_from) :]
    if not os.path.isabs(p) and manifest_dir:
        p = os.path.join(str(manifest_dir), p)
    return p


def load_manifest(
    manifest_path: str | Path,
    path_prefix_from: str = "",
    path_prefix_to: str = "",
    limit: int = 0,
) -> List[Dict[str, Any]]:
    """Load an OpenMMSecV2 JSON manifest into normalized sample dicts."""
    if bool(path_prefix_from) != bool(path_prefix_to):
        raise ValueError(
            "path_prefix_from and path_prefix_to must be set together (both non-empty or both empty)."
        )

    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    with open(manifest_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    if isinstance(raw, dict):
        for key in ("data", "samples", "train", "annotations"):
            if key in raw and isinstance(raw[key], list):
                raw = raw[key]
                break
        else:
            raise ValueError(f"Unsupported dict manifest schema in {manifest_path}")

    if not isinstance(raw, list):
        raise ValueError(f"Expected list in manifest {manifest_path}, got {type(raw).__name__}")

    if limit > 0:
        raw = raw[:limit]

    manifest_dir = str(manifest_path.parent)
    samples: List[Dict[str, Any]] = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        raw_path = str(entry.get("path", entry.get("image", "")))
        resolved = rewrite_image_path(
            raw_path=raw_path,
            manifest_dir=manifest_dir,
            path_prefix_from=path_prefix_from,
            path_prefix_to=path_prefix_to,
        )
        raw_domain = entry.get("domain", "")
        canon_domain = normalize_domain(raw_domain, raw_path)
        samples.append(
            {
                "raw_path": raw_path,
                "path": resolved,
                "label": int(entry.get("label", 0)),
                "domain": canon_domain,
                "raw_domain": str(raw_domain) if raw_domain is not None else "",
                "mani_type": str(entry["mani_type"]) if entry.get("mani_type") is not None else "",
                "sub_mani_type": str(entry["sub_mani_type"]) if entry.get("sub_mani_type") is not None else "",
                "ori_dataset": str(entry["ori_dataset"]) if entry.get("ori_dataset") is not None else "",
                "real_source": str(entry["real_source"]) if entry.get("real_source") is not None else "",
            }
        )
    return samples


def filter_samples_by_domain_mode(
    samples: Sequence[Dict[str, Any]],
    domain_mode: str = "unified",
    target_domain: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Filter training samples for Unified / Single-Domain (SD) / Leave-One-Domain-Out (LODO).

    Matches Section 5.3 (Table 3) of the SICA paper:
      - unified: keep all 4 domains
      - sd: keep ONLY `target_domain`
      - lodo: keep all domains EXCEPT `target_domain`
    """
    mode = domain_mode.lower().strip()
    if mode == "unified":
        return list(samples)

    if not target_domain:
        raise ValueError(f"domain_mode={mode!r} requires --target-domain (Deepfake|AIGC|IMDL|Doc).")
    canon = normalize_domain(target_domain)
    if canon not in CANONICAL_DOMAINS:
        raise ValueError(f"Unknown target_domain={target_domain!r}; expected one of {CANONICAL_DOMAINS}.")

    if mode == "sd":
        return [s for s in samples if s["domain"] == canon]
    if mode == "lodo":
        return [s for s in samples if s["domain"] != canon]
    raise ValueError(f"Unknown domain_mode={domain_mode!r}; expected one of 'unified', 'sd', 'lodo'.")
