#!/usr/bin/env bash
# Single-GPU training with accum_iter=4 -> effective global batch = 96 (paper match).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ -f "$REPO_ROOT/env.sh" ]]; then
  source "$REPO_ROOT/env.sh"
fi

CONFIG="${1:-configs/sica_vit_l14_1gpu.yaml}"
shift || true

python scripts/train.py --config "$CONFIG" "$@"
