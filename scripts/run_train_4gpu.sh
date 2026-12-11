#!/usr/bin/env bash
# 4-GPU DDP training matching SICA paper Appendix E.1 (4 x 24 x 1 = 96 global batch).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ -f "$REPO_ROOT/env.sh" ]]; then
  source "$REPO_ROOT/env.sh"
fi

NPROC="${NPROC:-4}"
MASTER_PORT="${MASTER_PORT:-29520}"
CONFIG="${1:-configs/sica_vit_l14_4gpu.yaml}"
shift || true

torchrun --nproc_per_node="$NPROC" --master_port="$MASTER_PORT" \
  scripts/train.py --config "$CONFIG" "$@"
