#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/aic/code4
source scripts/activate_env.sh
export OMP_NUM_THREADS=2
exec python -u -m baseline.focal_dice_train \
  --batch-size 8 \
  --epochs 5 \
  --workers 4 \
  --learning-rate 1e-5 \
  --patience 4 \
  --output-dir /root/autodl-tmp/aic/code4/baseline/outputs/barren_focalce_dice_from_weight2
