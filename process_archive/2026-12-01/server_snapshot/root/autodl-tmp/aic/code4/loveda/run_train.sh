#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/aic/code4/loveda
source ../sam3.1/env.sh
export PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs
python train.py --config config.yaml "$@" 2>&1 | tee -a logs/train.log
