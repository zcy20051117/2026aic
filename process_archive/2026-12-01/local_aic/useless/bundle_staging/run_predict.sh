#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "Usage: bash run_predict.sh CHECKPOINT TEST_IMAGE_DIR [OUTPUT_DIR]" >&2
  exit 2
fi
bundle="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$bundle/scripts/common.sh"
config="$(python "$bundle/scripts/prepare_config.py" --bundle-root "$bundle")"
checkpoint="$1"
images="$2"
output="${3:-$bundle/project/outputs/predictions_$(date +%Y%m%d_%H%M%S)}"
if [[ ! -f "$checkpoint" || ! -d "$images" ]]; then
  echo "Checkpoint file or test-image directory missing: $checkpoint $images" >&2
  exit 1
fi
checkpoint="$(realpath -- "$checkpoint")"
images="$(realpath -- "$images")"
output="$(realpath -m -- "$output")"
cd "$bundle/project"
python -m aic_dino_m2f.predict --config "$config" --checkpoint "$checkpoint" --image-dir "$images" --output-dir "$output"
python "$bundle/scripts/archive_masks.py" "$output" "$output.zip"
echo "Masks: $output"
echo "Zip: $output.zip"
