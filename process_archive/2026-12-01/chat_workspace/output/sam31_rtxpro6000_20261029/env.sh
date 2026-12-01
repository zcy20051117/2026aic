#!/usr/bin/env bash
# Source this file from any working directory.
sam31_project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$sam31_project/.venv/bin/activate"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TORCH_HOME="$sam31_project/.cache/torch"
export TRITON_CACHE_DIR="$sam31_project/.cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$sam31_project/.cache/torchinductor"
export HF_HOME="$sam31_project/.cache/huggingface"
export PIP_CACHE_DIR="$sam31_project/.cache/pip"
export TMPDIR="$sam31_project/.tmp"
unset sam31_project
