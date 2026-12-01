#!/usr/bin/env bash
set -euo pipefail
experiment=/root/autodl-tmp/aic/code3/v3/train_memorization_v1
export PATH="/root/miniconda3/bin:$PATH"
export PYTHONPATH="$experiment:$experiment/vendor/dinov3-main"
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export TORCH_HOME="$experiment/.cache/torch"
export HF_HOME="$experiment/.cache/huggingface"
export MPLCONFIGDIR="$experiment/.cache/matplotlib"
