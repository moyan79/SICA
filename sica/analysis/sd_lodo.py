"""Section 5.3 Feature Space Reconstruction Analysis (Table 3 & Figure 7).

Aggregates Single-Domain (SD), Leave-One-Domain-Out (LODO), and Unified OOD
AUC tables and computes the diagonal transfer difference:
    delta_d = AUC(Unified -> d) - AUC(SD_d -> d)
"""

from __future__ import annotations

from typing import Dict, Optional

from sica.data.manifest import CANONICAL_DOMAINS


def build_sd_lodo_summary(
    sd_matrix: Dict[str, Dict[str, float]],
    unified_row: Dict[str, float],
    lodo_matrix: Optional[Dict[str, Dict[str, float]]] = None,
) -> Dict[str, object]:
    """Compute Table 3 matrices and Figure 7 diagonal difference (Unified - SD)."""
    diagonal_diff: Dict[str, Optional[float]] = {}
    for d in CANONICAL_DOMAINS:
        sd_val = sd_matrix.get(d, {}).get(d)
        uni_val = unified_row.get(d)
        if sd_val is not None and uni_val is not None:
            diagonal_diff[d] = float(uni_val - sd_val)
        else:
            diagonal_diff[d] = None

    return {
        "domains": list(CANONICAL_DOMAINS),
        "sd_matrix": sd_matrix,
        "lodo_matrix": lodo_matrix or {},
        "unified_row": unified_row,
        "diagonal_diff_unified_minus_sd": diagonal_diff,
    }


def format_sd_lodo_markdown(summary: Dict[str, object], title: str = "SICA SD / LODO Analysis") -> str:
    domains = summary["domains"]
    lines = [f"# {title}", "", "## Single-Domain (SD) vs Unified (AUC)", ""]
    header = "| Train \\ Test | " + " | ".join(domains) + " |"
    sep = "|---|" + "|".join(["---:"] * len(domains)) + "|"
    lines += [header, sep]

    sd_mat = summary["sd_matrix"]
    for tr in domains:
        vals = [f"{sd_mat.get(tr, {}).get(te, float('nan')):.4f}" for te in domains]
        lines.append(f"| {tr} | " + " | ".join(vals) + " |")

    uni = summary["unified_row"]
    lines.append("| **Unified** | " + " | ".join(f"**{uni.get(te, float('nan')):.4f}**" for te in domains) + " |")

    diff = summary["diagonal_diff_unified_minus_sd"]
    lines.append(
        "| **Δ (Unified - SD diag)** | "
        + " | ".join(
            f"{diff[te]:+.4f}" if diff.get(te) is not None else "N/A"
            for te in domains
        )
        + " |"
    )

    lodo_mat = summary.get("lodo_matrix") or {}
    if lodo_mat:
        lines += ["", "## Leave-One-Domain-Out (LODO) (AUC)", "", header.replace("Train", "Train Wo."), sep]
        for wo in domains:
            vals = [f"{lodo_mat.get(wo, {}).get(te, float('nan')):.4f}" for te in domains]
            lines.append(f"| Wo. {wo} | " + " | ".join(vals) + " |")

    return "\n".join(lines) + "\n"
