#!/usr/bin/env bash
# Section 5.3 Feature Space Reconstruction Analysis: SD (4 domains) + LODO (4 domains)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ -f "$REPO_ROOT/env.sh" ]]; then
  source "$REPO_ROOT/env.sh"
fi

TUNE_MODE="${TUNE_MODE:-lora}"  # lora (SICA) | fft (CLIP-FFT)
BASE_OUT="${BASE_OUT:-./outputs/sd_lodo_${TUNE_MODE}}"
DOMAINS=(Deepfake AIGC IMDL Doc)

for D in "${DOMAINS[@]}"; do
  echo "=== [SD] tune_mode=${TUNE_MODE} domain=${D} ==="
  python scripts/train.py \
    --config configs/sica_sd_template.yaml \
    --tune-mode "$TUNE_MODE" \
    --target-domain "$D" \
    --output-dir "${BASE_OUT}/sd_${D}"
done

if [[ "$TUNE_MODE" == "lora" ]]; then
  for D in "${DOMAINS[@]}"; do
    echo "=== [LODO] tune_mode=${TUNE_MODE} held-out=${D} ==="
    python scripts/train.py \
      --config configs/sica_lodo_template.yaml \
      --tune-mode "$TUNE_MODE" \
      --target-domain "$D" \
      --output-dir "${BASE_OUT}/lodo_wo_${D}"
  done
fi
