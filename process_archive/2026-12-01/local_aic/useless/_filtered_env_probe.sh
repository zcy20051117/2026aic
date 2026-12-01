#!/usr/bin/env bash
set -euo pipefail

export AIC_DINO_M2F_ROOT=/root/autodl-tmp/aic/code3/baseline_v1/barren_small_aug_v3
export VIRTUAL_ENV=/root/autodl-tmp/aic/code3/baseline_v1/.venv
export PATH="$VIRTUAL_ENV/bin:$PATH"
export PYTHONPATH="$AIC_DINO_M2F_ROOT:/root/autodl-tmp/aic/code3/models/dinov3-main"
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$AIC_DINO_M2F_ROOT/.cache/huggingface"
export TORCH_HOME="$AIC_DINO_M2F_ROOT/.cache/torch"
export TORCH_EXTENSIONS_DIR="$AIC_DINO_M2F_ROOT/.cache/torch_extensions"
export PIP_CACHE_DIR="$AIC_DINO_M2F_ROOT/.cache/pip"
export MPLCONFIGDIR="$AIC_DINO_M2F_ROOT/.cache/matplotlib"
export TMPDIR="$AIC_DINO_M2F_ROOT/.cache/tmp"

mkdir -p "$HF_HOME" "$TORCH_HOME" "$TORCH_EXTENSIONS_DIR" "$PIP_CACHE_DIR" "$MPLCONFIGDIR" "$TMPDIR"
