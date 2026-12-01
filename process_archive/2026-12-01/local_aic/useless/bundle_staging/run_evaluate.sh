#!/usr/bin/env bash
set -euo pipefail

bundle="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$bundle/scripts/common.sh"
config="$(python "$bundle/scripts/prepare_config.py" --bundle-root "$bundle")"
checkpoint="${1:-$bundle/project/outputs/dinov3_vitl16_m2f_barren_clean_hard_v4/checkpoints/best.pth}"
output="${2:-$bundle/project/outputs/evaluation_$(date +%Y%m%d_%H%M%S)}"
if [[ ! -f "$checkpoint" ]]; then
  echo "Checkpoint not found: $checkpoint" >&2
  exit 1
fi
checkpoint="$(realpath -- "$checkpoint")"
output="$(realpath -m -- "$output")"
cd "$bundle/project"
python -m aic_dino_m2f.evaluate --config "$config" --checkpoint "$checkpoint" --output "$output"
echo "Validation metrics: $output/metrics.json"
