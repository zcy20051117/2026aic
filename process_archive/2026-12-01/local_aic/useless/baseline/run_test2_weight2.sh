#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/aic/code4
source scripts/activate_env.sh
export OMP_NUM_THREADS=2
exec python -u -m baseline.test2_submit \
  --checkpoint /root/autodl-tmp/aic/code4/baseline/outputs/barren_weight2_from_best/best.pth \
  --images /root/autodl-tmp/aic/test_2/test_2/images \
  --output-dir /root/autodl-tmp/aic/code4/baseline/outputs/test2_weight2_plain \
  --batch-size 8 \
  --workers 4
