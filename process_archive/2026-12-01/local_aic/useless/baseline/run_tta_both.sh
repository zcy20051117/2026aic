#!/usr/bin/env bash
set -euo pipefail

cd /root/autodl-tmp/aic/code4
source scripts/activate_env.sh
export OMP_NUM_THREADS=2

python -u -m baseline.tta_eval \
  --checkpoint baseline/outputs/batch8_epoch50/best.pth \
  --output baseline/outputs/batch8_epoch50/tta_eval.json \
  --batch-size 4 --workers 4

python -u -m baseline.tta_eval \
  --checkpoint baseline/outputs/barren_weight2_from_best/best.pth \
  --output baseline/outputs/barren_weight2_from_best/tta_eval.json \
  --batch-size 4 --workers 4

echo TTA_BOTH_COMPLETE
