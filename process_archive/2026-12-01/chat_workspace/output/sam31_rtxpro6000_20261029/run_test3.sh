#!/usr/bin/env bash
set -euo pipefail
project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$project"
source "$project/env.sh"
: "${ADAPTER:?Set ADAPTER to the trained checkpoint_best.pt}"
export CUDA_VISIBLE_DEVICES=0
python -u "$project/runtime/infer_sam31_aic_test.py" \
  --checkpoint "$project/model/sam3.1_multiplex.pt" --adapter "$ADAPTER" \
  --prompts-json "$project/aic_e17_model_and_training_code/configs/aic_sam31_prompts_final.json" \
  --image-dir /root/test_3/images \
  --output-dir "${TEST_OUTPUT_DIR:-$project/outputs/test3_$(date +%Y%m%d_%H%M%S)}" \
  --num-workers 4 "$@"
