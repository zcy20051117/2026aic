#!/usr/bin/env bash

BUNDLE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ ! -x "$BUNDLE_ROOT/.venv/bin/python" ]]; then
  echo "Environment missing: run bash $BUNDLE_ROOT/install.sh first." >&2
  return 1
fi
export VIRTUAL_ENV="$BUNDLE_ROOT/.venv"
export PATH="$VIRTUAL_ENV/bin:$PATH"
export PYTHONPATH="$BUNDLE_ROOT/project:$BUNDLE_ROOT/third_party:$BUNDLE_ROOT/scripts"
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export HF_HOME="$BUNDLE_ROOT/.cache/huggingface"
export TORCH_HOME="$BUNDLE_ROOT/.cache/torch"
export TORCH_EXTENSIONS_DIR="$BUNDLE_ROOT/.cache/torch_extensions"
export MPLCONFIGDIR="$BUNDLE_ROOT/.cache/matplotlib"
mkdir -p "$HF_HOME" "$TORCH_HOME" "$TORCH_EXTENSIONS_DIR" "$MPLCONFIGDIR"
