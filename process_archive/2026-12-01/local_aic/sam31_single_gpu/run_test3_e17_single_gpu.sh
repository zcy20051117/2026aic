#!/usr/bin/env bash
set -euo pipefail
project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$project"
source env.sh
source single_gpu_defaults.sh
bundle="$project/aic_e17_model_and_training_code"
output="${OUTPUT_DIR:-$project/outputs/e17_test3_single3090}"
base="${SAM31_BASE_CHECKPOINT:-$project/model/sam3.1_multiplex.pt}"
mkdir -p logs
python "$bundle/code/infer_sam31_aic_test.py" \
  --checkpoint "$base" --adapter "$bundle/artifacts/checkpoint_best.pt" \
  --prompts-json "$bundle/configs/aic_sam31_prompts_final.json" \
  --image-dir /root/test_3/images --output-dir "$output" \
  --archive-name sam31_e17_test3_submission --device cuda \
  --batch-size "${INFER_BATCH_SIZE:-4}" --num-workers "$NUM_WORKERS" "$@" \
  2>&1 | tee "logs/test3_$(date +%Y%m%d_%H%M%S).log"
