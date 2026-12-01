#!/usr/bin/env bash
set -euo pipefail
project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$project"
source env.sh
source single_gpu_defaults.sh
base="${SAM31_BASE_CHECKPOINT:-$project/model/sam3.1_multiplex.pt}"
adapter="${E17_CHECKPOINT:-$project/aic_e17_model_and_training_code/artifacts/checkpoint_best.pt}"
output="${OUTPUT_DIR:-$project/outputs/e17_validation_$(date +%Y%m%d_%H%M%S)}"
mkdir -p logs
python validate_e17_single_gpu.py \
  --checkpoint "$base" --adapter "$adapter" \
  --val-split "${VAL_SPLIT:-/root/splits/v1/val.txt}" \
  --dataset-root /root --output-dir "$output" \
  --batch-size "$VAL_BATCH_SIZE" --num-workers "$NUM_WORKERS" "$@" \
  2>&1 | tee "logs/validation_$(date +%Y%m%d_%H%M%S).log"
