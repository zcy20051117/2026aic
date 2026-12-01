#!/usr/bin/env bash
set -euo pipefail

cd /mlx_devbox/users/fansijun/playground

OUTPUT_DIR=outputs/aic_sam31_optimization/e17_pseudo_aggressive
PSEUDO_MANIFEST=outputs/aic_high_conf_pseudolabels_v1/train_manifest.jsonl
E09_CHECKPOINT=outputs/aic_sam31_optimization/e09_output_bias_calibration/checkpoint_calibrated.pt

if [[ -e "$OUTPUT_DIR" ]]; then
  echo "Refusing to overwrite existing output: $OUTPUT_DIR" >&2
  exit 1
fi
if [[ ! -f "$PSEUDO_MANIFEST" ]]; then
  echo "Missing pseudo-label manifest: $PSEUDO_MANIFEST" >&2
  exit 1
fi
if [[ ! -f "$E09_CHECKPOINT" ]]; then
  echo "Missing E09 checkpoint: $E09_CHECKPOINT" >&2
  exit 1
fi

mkdir -p "$OUTPUT_DIR"

CUDA_VISIBLE_DEVICES=0,1,2,3 \
OMP_NUM_THREADS=4 \
MKL_NUM_THREADS=4 \
NCCL_DEBUG=WARN \
PYTHONUNBUFFERED=1 \
PYTHONPATH=data/aic \
torchrun --standalone --nproc_per_node=4 data/aic/train_sam31_aic.py \
  --train-split data/aic/splits/v1/val.txt \
  --val-split data/aic/splits/v1/val.txt \
  --output-dir "$OUTPUT_DIR" \
  --init-from "$E09_CHECKPOINT" \
  --stage D \
  --loss-stage stage2 \
  --class-weight-profile sqrt_inv \
  --supplement-source pseudo \
  --supplement-fraction 0.5621283255086073 \
  --supplement-loss-weight 0.5 \
  --supplement-class-ids 1,2,3,4,6,7,8 \
  --pseudo-label-manifest "$PSEUDO_MANIFEST" \
  --use-fpn-context \
  --use-highres-refiner \
  --rare-aware-crop \
  --epochs 5 \
  --batch-size 1 \
  --grad-accum 4 \
  --num-workers 2 \
  --warmup-steps 100 \
  --min-lr-ratio 0.05 \
  --lr-scale 1.0 \
  --patience 0 \
  --max-val-images 1399 \
  --no-save-optimizer \
  --log-every 20 \
  2>&1 | tee "$OUTPUT_DIR/run.log"
