"""Audit-grade evaluation and paper-compatible metric aggregation for SICA.

Computes BOTH:
  1. Direct split-level metrics (micro across all samples, per-domain, and
     unweighted 4-domain macro average).
  2. Paper Table 2 / 6 / 7 / 8 protocol (`paper_protocol`):
     Within each domain, pairs every fake primary `mani_type` with that domain's
     real images, computes ACC/AUC/AP/F1 per primary type, averages across types
     within each domain, and takes the unweighted macro-average across the 4 domains.
"""

from __future__ import annotations

import csv
import json
import math
import time
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader

from sica.data.dataset import OpenMMSecDataset, eval_collate_fn
from sica.data.manifest import (
    CANONICAL_DOMAINS,
    PRIMARY_TYPE_ORDER,
    PRIMARY_TYPE_SHORT,
    normalize_domain,
)


def _amp_autocast(device: torch.device, enabled: bool):
    if not enabled or device.type != "cuda":
        return nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type="cuda", enabled=True)
    return torch.cuda.amp.autocast(enabled=True)


def compute_binary_metrics(
    labels: Sequence[int],
    probs: Sequence[float],
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Compute ACC, AUC, AP, F1, and Balanced ACC safely on binary predictions."""
    y_true = np.asarray(labels, dtype=np.int64)
    y_prob = np.asarray(probs, dtype=np.float64)
    n = int(len(y_true))
    n_real = int(np.sum(y_true == 0))
    n_fake = int(np.sum(y_true == 1))

    out: Dict[str, Any] = {
        "count": n,
        "n_real": n_real,
        "n_fake": n_fake,
    }
    if n == 0:
        out.update({"ACC": None, "AUC": None, "AP": None, "F1": None, "BACC": None})
        return out

    y_pred = (y_prob >= threshold).astype(np.int64)
    out["ACC"] = float(accuracy_score(y_true, y_pred))
    out["F1"] = float(f1_score(y_true, y_pred, zero_division=0))

    if n_real > 0 and n_fake > 0:
        out["AUC"] = float(roc_auc_score(y_true, y_prob))
        out["AP"] = float(average_precision_score(y_true, y_prob))
        tnr = float(np.mean(y_pred[y_true == 0] == 0))
        tpr = float(np.mean(y_pred[y_true == 1] == 1))
        out["BACC"] = 0.5 * (tnr + tpr)
    else:
        out["AUC"] = None
        out["AP"] = None
        out["BACC"] = None
        out["single_class_warning"] = "only one class present; AUC/AP/BACC undefined"
    return out


def _macro_mean(items: Iterable[Dict[str, Any]], key: str) -> Optional[float]:
    vals = [x[key] for x in items if x.get(key) is not None]
    return float(np.mean(vals)) if vals else None


def aggregate_predictions(
    rows: Sequence[Dict[str, Any]],
    threshold: float = 0.5,
    split_name: str = "eval",
) -> Dict[str, Any]:
    """Aggregate per-image prediction rows under both direct and paper Table 2 protocols."""
    if not rows:
        raise ValueError("Cannot aggregate empty prediction rows.")

    norm_rows = []
    for r in rows:
        domain = normalize_domain(r.get("domain", ""), r.get("path", ""))
        norm_rows.append(
            {
                "path": r.get("path", ""),
                "label": int(r["label"]),
                "probability": float(r["probability"]),
                "domain": domain,
                "mani_type": str(r.get("mani_type", "") or ""),
                "sub_mani_type": str(r.get("sub_mani_type", "") or ""),
                "ori_dataset": str(r.get("ori_dataset", "") or ""),
            }
        )

    all_labels = [r["label"] for r in norm_rows]
    all_probs = [r["probability"] for r in norm_rows]
    global_metrics = compute_binary_metrics(all_labels, all_probs, threshold=threshold)

    # 1. Direct per-domain metrics
    by_domain: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in norm_rows:
        by_domain[r["domain"]].append(r)

    domain_order = [d for d in CANONICAL_DOMAINS if d in by_domain] + sorted(
        d for d in by_domain if d not in CANONICAL_DOMAINS
    )
    per_domain_direct: Dict[str, Dict[str, Any]] = {}
    for d in domain_order:
        items = by_domain[d]
        per_domain_direct[d] = compute_binary_metrics(
            [x["label"] for x in items],
            [x["probability"] for x in items],
            threshold=threshold,
        )

    macro_domain_direct = {
        k: _macro_mean(per_domain_direct.values(), k)
        for k in ("ACC", "AUC", "AP", "F1", "BACC")
    }

    # 2. Paper Table 2/6/7/8 protocol: within each domain, pair each fake mani_type
    #    with all real samples of that domain, then macro-average per domain and across domains.
    paper_per_domain: Dict[str, Dict[str, Any]] = {}
    for d in domain_order:
        items = by_domain[d]
        reals = [x for x in items if x["label"] == 0]
        fakes_by_type: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for x in items:
            if x["label"] == 1:
                mt = x["mani_type"] or "<unspecified>"
                fakes_by_type[mt].append(x)

        ordered_types = [t for t in PRIMARY_TYPE_ORDER.get(d, []) if t in fakes_by_type] + sorted(
            t for t in fakes_by_type if t not in PRIMARY_TYPE_ORDER.get(d, [])
        )
        per_type_metrics: Dict[str, Dict[str, Any]] = {}
        for mt in ordered_types:
            pair = reals + fakes_by_type[mt]
            m = compute_binary_metrics(
                [x["label"] for x in pair],
                [x["probability"] for x in pair],
                threshold=threshold,
            )
            m["short_name"] = PRIMARY_TYPE_SHORT.get(mt, mt)
            per_type_metrics[mt] = m

        domain_avg = {
            k: _macro_mean(per_type_metrics.values(), k)
            for k in ("ACC", "AUC", "AP", "F1", "BACC")
        }
        paper_per_domain[d] = {
            "domain_avg": domain_avg,
            "per_primary_type": per_type_metrics,
        }

    paper_overall_macro = {
        k: _macro_mean((v["domain_avg"] for v in paper_per_domain.values()), k)
        for k in ("ACC", "AUC", "AP", "F1", "BACC")
    }

    return {
        "split": split_name,
        "threshold": float(threshold),
        "global_micro": global_metrics,
        "direct_per_domain": per_domain_direct,
        "direct_macro_domain": macro_domain_direct,
        "paper_protocol": {
            "overall_macro_domain": paper_overall_macro,
            "per_domain": paper_per_domain,
        },
    }


def _fmt(v: Optional[float], pct: bool = True) -> str:
    if v is None:
        return "N/A"
    return f"{v * 100:.2f}%" if pct else f"{v:.6f}"


def format_metrics_markdown(result: Dict[str, Any]) -> str:
    """Format aggregated metrics into a readable Markdown report."""
    lines: List[str] = [
        f"# SICA Evaluation Metrics: {result['split']}",
        "",
        f"- Decision threshold: `{result['threshold']}`",
        "",
        "## 1. Paper-Style Macro-over-Types Protocol (Tables 2 / 6 / 7 / 8)",
        "",
        "| Scope | ACC | AUC | AP | F1 | BACC |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    p_all = result["paper_protocol"]["overall_macro_domain"]
    lines.append(
        f"| **Overall Macro (4-Domain Avg)** | **{_fmt(p_all['ACC'])}** | "
        f"**{_fmt(p_all['AUC'])}** | **{_fmt(p_all['AP'])}** | "
        f"**{_fmt(p_all['F1'])}** | **{_fmt(p_all['BACC'])}** |"
    )
    for d, d_info in result["paper_protocol"]["per_domain"].items():
        da = d_info["domain_avg"]
        lines.append(
            f"| {d} (Domain Avg) | {_fmt(da['ACC'])} | {_fmt(da['AUC'])} | "
            f"{_fmt(da['AP'])} | {_fmt(da['F1'])} | {_fmt(da['BACC'])} |"
        )
        for mt, mv in d_info["per_primary_type"].items():
            short = mv.get("short_name", mt)
            lines.append(
                f"| &nbsp;&nbsp;↳ {d} / {short} (`{mt}`) | {_fmt(mv['ACC'])} | {_fmt(mv['AUC'])} | "
                f"{_fmt(mv['AP'])} | {_fmt(mv['F1'])} | {_fmt(mv['BACC'])} |"
            )

    lines += [
        "",
        "## 2. Direct Split-Level Evaluation (Per-Image Micro / Domain Direct)",
        "",
        "| Split / Domain | Count | Real | Fake | ACC | AUC | AP | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    g = result["global_micro"]
    lines.append(
        f"| **Global Micro** | {g['count']} | {g['n_real']} | {g['n_fake']} | "
        f"{_fmt(g['ACC'])} | {_fmt(g['AUC'])} | {_fmt(g['AP'])} | {_fmt(g['F1'])} |"
    )
    dm = result["direct_macro_domain"]
    lines.append(
        f"| **Direct Macro (4-Domain Avg)** | - | - | - | "
        f"{_fmt(dm['ACC'])} | {_fmt(dm['AUC'])} | {_fmt(dm['AP'])} | {_fmt(dm['F1'])} |"
    )
    for d, dv in result["direct_per_domain"].items():
        lines.append(
            f"| {d} | {dv['count']} | {dv['n_real']} | {dv['n_fake']} | "
            f"{_fmt(dv['ACC'])} | {_fmt(dv['AUC'])} | {_fmt(dv['AP'])} | {_fmt(dv['F1'])} |"
        )

    return "\n".join(lines) + "\n"


def load_predictions_csv(csv_path: str | Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            row["label"] = int(row["label"])
            row["probability"] = float(row["probability"])
            rows.append(row)
    return rows


@torch.no_grad()
def dump_predictions(
    model: torch.nn.Module,
    samples: Sequence[Dict[str, Any]],
    out_csv: str | Path,
    device: torch.device,
    image_size: int = 224,
    norm_type: str = "clip",
    batch_size: int = 64,
    num_workers: int = 4,
    use_amp: bool = True,
    threshold: float = 0.5,
    split_name: str = "eval",
    post_process_fn: Optional[Callable[[Image.Image], Image.Image]] = None,
    log_interval: int = 50,
) -> Dict[str, Any]:
    """Run strict evaluation over `samples`, write per-image CSV + skipped log, and aggregate metrics."""
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    dataset = OpenMMSecDataset(
        samples=samples,
        image_size=image_size,
        is_train=False,
        norm_type=norm_type,
        strict_eval=True,
        post_process_fn=post_process_fn,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=eval_collate_fn,
    )

    model.eval()
    rows: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    t0 = time.time()

    with open(out_csv, "w", newline="", encoding="utf-8") as fcsv:
        writer = csv.writer(fcsv)
        writer.writerow(
            [
                "path",
                "label",
                "probability",
                "logit",
                "pred_class",
                "domain",
                "mani_type",
                "sub_mani_type",
                "ori_dataset",
            ]
        )

        for step, batch in enumerate(loader, start=1):
            if batch["skipped"]:
                skipped.extend(batch["skipped"])
            images = batch["images"]
            if images is None:
                continue

            images = images.to(device, non_blocking=True)
            with _amp_autocast(device, use_amp):
                out = model(image=images)

            logits = out["logit"].float().reshape(-1).cpu().numpy()
            probs = out["pred_label"].float().reshape(-1).cpu().numpy()

            for meta, logit_v, prob_v in zip(batch["metas"], logits, probs):
                prob_f = float(prob_v)
                logit_f = float(logit_v)
                if not (math.isfinite(prob_f) and math.isfinite(logit_f)):
                    raise RuntimeError(f"Non-finite prediction detected on {meta['path']}: logit={logit_f}, prob={prob_f}")
                pred_cls = 1 if prob_f >= threshold else 0
                lbl = int(meta["label"])
                row = {
                    "path": meta["path"],
                    "label": lbl,
                    "probability": prob_f,
                    "logit": logit_f,
                    "pred_class": pred_cls,
                    "domain": meta["domain"],
                    "mani_type": meta.get("mani_type", ""),
                    "sub_mani_type": meta.get("sub_mani_type", ""),
                    "ori_dataset": meta.get("ori_dataset", ""),
                }
                rows.append(row)
                writer.writerow(
                    [
                        row["path"],
                        row["label"],
                        f"{prob_f:.8f}",
                        f"{logit_f:.8f}",
                        pred_cls,
                        row["domain"],
                        row["mani_type"],
                        row["sub_mani_type"],
                        row["ori_dataset"],
                    ]
                )

            if log_interval > 0 and step % log_interval == 0:
                fcsv.flush()
                print(
                    f"[eval:{split_name}] batch {step}/{len(loader)} | "
                    f"evaluated={len(rows)} skipped={len(skipped)} elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )

    elapsed = time.time() - t0
    skipped_path = Path(str(out_csv) + ".skipped.json")
    with open(skipped_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "split": split_name,
                "n_raw": len(samples),
                "n_evaluated": len(rows),
                "n_skipped": len(skipped),
                "elapsed_s": round(elapsed, 2),
                "skipped": skipped,
            },
            f,
            indent=2,
        )

    metrics = aggregate_predictions(rows, threshold=threshold, split_name=split_name)
    metrics["n_raw"] = len(samples)
    metrics["n_evaluated"] = len(rows)
    metrics["n_skipped"] = len(skipped)
    metrics["elapsed_s"] = round(elapsed, 2)
    return metrics
