#!/usr/bin/env bash
# Section 5.4 Rank Ablation Study (Figure 8): r in {2, 4, 8, 16, 32, 64, 128, 256, 512}
# Maintains alpha = 2 * r (or override ALPHA_FIXED to keep alpha constant).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ -f "$REPO_ROOT/env.sh" ]]; then
  source "$REPO_ROOT/env.sh"
fi

CONFIG="${CONFIG:-configs/sica_vit_l14_1gpu.yaml}"
RANKS="${RANKS:-2 4 8 16 32 64 128 256 512}"
BASE_OUT="${BASE_OUT:-./outputs/ablation_rank}"

for R in $RANKS; do
  ALPHA="${ALPHA_FIXED:-$((2 * R))}"
  RUN_DIR="${BASE_OUT}/sica_r${R}_a${ALPHA}"
  echo "=== Training SICA rank r=${R}, alpha=${ALPHA} -> ${RUN_DIR} ==="
  python scripts/train.py \
    --config "$CONFIG" \
    --lora-r "$R" \
    --lora-alpha "$ALPHA" \
    --output-dir "$RUN_DIR"
done
