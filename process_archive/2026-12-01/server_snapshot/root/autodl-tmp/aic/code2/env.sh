#!/usr/bin/env bash
set -euo pipefail
project="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export VIRTUAL_ENV="$project/.venv"
export PATH="$VIRTUAL_ENV/bin:/root/miniconda3/bin:$PATH"
export PYTHONPATH="$project:$project/vendor/dinov3-main:$project/vendor/yolo_runtime"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export YOLO_CONFIG_DIR="$project/.cache/ultralytics"
export YOLO_AUTOINSTALL=false
export YOLO_OFFLINE=true
export MPLCONFIGDIR="$project/.cache/matplotlib"
export HF_HOME="$project/.cache/huggingface"
export TORCH_HOME="$project/.cache/torch"
export TORCH_EXTENSIONS_DIR="$project/.cache/torch_extensions"
mkdir -p "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR" "$HF_HOME" "$TORCH_HOME" "$TORCH_EXTENSIONS_DIR"
