#!/usr/bin/env bash
set -euo pipefail
fusion_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source /root/autodl-tmp/aic/code2/env.sh
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
cd "$fusion_root"
mkdir -p logs
python -u evaluate_val.py "$@" 2>&1 | tee -a logs/val_v1.log
