#!/usr/bin/env bash
# Full evaluation over id_test + 4 OOD domains + derived total_ood_test (Paper Table 2/6/7/8).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ -f "$REPO_ROOT/env.sh" ]]; then
  source "$REPO_ROOT/env.sh"
fi

if [[ $# -lt 2 ]]; then
  echo "Usage: bash scripts/run_eval_all.sh <checkpoint.pth> <output_dir> [extra args...]" >&2
  exit 1
fi

CKPT="$1"
OUT_DIR="$2"
shift 2

python scripts/evaluate.py \
  --checkpoint "$CKPT" \
  --manifest-dir "${MANIFEST_DIR:?Set MANIFEST_DIR in env.sh}" \
  --output-dir "$OUT_DIR" \
  "$@"
