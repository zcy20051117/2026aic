#!/usr/bin/env bash
set -euo pipefail
project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$project"
source env.sh
source single_gpu_defaults.sh
bundle="$project/aic_e17_model_and_training_code"
base="${SAM31_BASE_CHECKPOINT:-$project/model/sam3.1_multiplex.pt}"
initial="${INIT_CHECKPOINT:-$project/outputs/aic_sam31_optimization/e09_output_bias_calibration/checkpoint_calibrated.pt}"
manifest="${PSEUDO_MANIFEST:-$bundle/configs/train_manifest.jsonl}"
resolved="$project/runtime/e17_pseudo_manifest.jsonl"
output="${OUTPUT_DIR:-$project/outputs/e17_single3090_$(date +%Y%m%d_%H%M%S)}"
# The original pseudo source loss implementation requires batch=1.
# Keep its behavior; changing this needs a separate loss implementation change.
[[ "$TRAIN_BATCH_SIZE" == 1 ]] || { echo 'Original E17 pseudo training requires TRAIN_BATCH_SIZE=1.' >&2; exit 2; }
python prepare_e17_training_inputs.py --base "$base" --initial "$initial" \
  --manifest "$manifest" --output "$resolved"
if [[ "${1:-}" == --preflight-only ]]; then exit 0; fi
[[ ! -e "$output" ]] || { echo "Refusing to overwrite: $output" >&2; exit 2; }
mkdir -p "$output"
echo "One GPU, batch=$TRAIN_BATCH_SIZE, grad_accum=$GRAD_ACCUM; effective batch=$((TRAIN_BATCH_SIZE * GRAD_ACCUM))"
echo 'Archived E17 defaults reuse the same 1399 images for training and validation; these are not independent validation scores.'
# Direct python execution: no torchrun and no four-GPU sharding.
python "$bundle/code/train_sam31_aic.py" \
  --checkpoint "$base" --prompts-json "$bundle/configs/aic_sam31_prompts_final.json" \
  --dataset-root /root \
  --train-split "${TRAIN_SPLIT:-$bundle/configs/val.txt}" \
  --val-split "${VAL_SPLIT:-$bundle/configs/val.txt}" \
  --output-dir "$output" --init-from "$initial" \
  --stage D --loss-stage stage2 --class-weight-profile sqrt_inv \
  --supplement-source pseudo --supplement-fraction 0.5621283255086073 \
  --supplement-loss-weight 0.5 --supplement-class-ids 1,2,3,4,6,7,8 \
  --pseudo-label-manifest "$resolved" --use-fpn-context --use-highres-refiner \
  --rare-aware-crop --epochs 5 --batch-size "$TRAIN_BATCH_SIZE" \
  --grad-accum "$GRAD_ACCUM" --num-workers "$NUM_WORKERS" \
  --warmup-steps 100 --min-lr-ratio 0.05 --lr-scale 1.0 --patience 0 \
  --max-val-images 1399 --no-save-optimizer --log-every 20 "$@" \
  2>&1 | tee "$output/run.log"
