#!/usr/bin/env bash
set -euo pipefail
project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$project"
source env.sh
source single_gpu_defaults.sh
bundle="$project/aic_e17_model_and_training_code"
base="${SAM31_BASE_CHECKPOINT:-$project/model/sam3.1_multiplex.pt}"
adapter="${E17_CHECKPOINT:-$bundle/artifacts/checkpoint_best.pt}"
images="${IMAGE_DIR:-/root/test_2/test_2/images}"
output="${OUTPUT_DIR:-$project/outputs/e17_test2_single3090_$(date +%Y%m%d_%H%M%S)}"
for file in "$base" "$adapter" "$bundle/configs/aic_sam31_prompts_final.json"; do
  [[ -f "$file" ]] || { echo "Missing required file: $file" >&2; exit 2; }
done
[[ -d "$images" ]] || { echo "Missing image directory: $images" >&2; exit 2; }
mkdir -p logs
# The supplied inference entry point already uses batch_size=1 and BF16.
# One Python process replaces the original four parallel GPU shards.
python "$bundle/code/infer_sam31_aic_test.py" \
  --checkpoint "$base" --adapter "$adapter" \
  --prompts-json "$bundle/configs/aic_sam31_prompts_final.json" \
  --image-dir "$images" --output-dir "$output" \
  --archive-name "${ARCHIVE_NAME:-sam31_e17_test2_single3090}" \
  --device cuda --num-workers "$NUM_WORKERS" "$@" \
  2>&1 | tee "logs/inference_$(date +%Y%m%d_%H%M%S).log"
