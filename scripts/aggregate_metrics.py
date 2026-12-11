#!/usr/bin/env python3
"""Aggregate per-image prediction CSV into Paper Table 2 and direct split metrics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sica.engine.evaluator import (
    aggregate_predictions,
    format_metrics_markdown,
    load_predictions_csv,
)


def main() -> None:
    p = argparse.ArgumentParser(description="Aggregate SICA prediction CSV.")
    p.add_argument("--input", required=True, help="Path to predictions CSV.")
    p.add_argument("--out-json", default="", help="Optional output JSON path.")
    p.add_argument("--out-md", default="", help="Optional output Markdown path.")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--split-name", default="")
    args = p.parse_args()

    rows = load_predictions_csv(args.input)
    result = aggregate_predictions(
        rows=rows,
        threshold=args.threshold,
        split_name=args.split_name or Path(args.input).stem,
    )

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
    if args.out_md:
        Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_md, "w", encoding="utf-8") as f:
            f.write(format_metrics_markdown(result))

    print(
        json.dumps(
            {
                "split": result["split"],
                "paper_overall_macro": result["paper_protocol"]["overall_macro_domain"],
                "direct_macro_domain": result["direct_macro_domain"],
                "global_micro": result["global_micro"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
