#!/usr/bin/env bash
set -euo pipefail
project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$project"
source "$project/env.sh"
if [[ -f "$project/batch_config.env" ]]; then source "$project/batch_config.env"; fi
: "${TRAIN_BATCH_SIZE:?Run batch profiling first, or set TRAIN_BATCH_SIZE explicitly}"
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
output="${TRAIN_OUTPUT_DIR:-$project/outputs/supervised_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$project/logs"
python -u "$project/runtime/train_sam31_aic.py" \
  --checkpoint "$project/model/sam3.1_multiplex.pt" \
  --prompts-json "$project/aic_e17_model_and_training_code/configs/aic_sam31_prompts_final.json" \
  --dataset-root /root \
  --train-split /root/splits/v2/train.txt \
  --val-split /root/splits/v2/test.txt \
  --output-dir "$output" \
  --supplement-source none --stage D --loss-stage stage2 \
  --class-weight-profile sqrt_inv --use-fpn-context --use-highres-refiner \
  --rare-aware-crop --augmentation-profile light \
  --epochs 30 --batch-size "$TRAIN_BATCH_SIZE" --grad-accum 1 \
  --val-batch-size "${VAL_BATCH_SIZE:-2}" --num-workers "${NUM_WORKERS:-4}" \
  --warmup-steps 100 --min-lr-ratio 0.05 --lr-scale 1.0 \
  --patience 6 --min-delta 0.0005 --max-val-images 200 --log-every 20 \
  "$@"
