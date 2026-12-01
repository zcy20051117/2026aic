#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/autodl-tmp/aic/code2/sa2va_qwen3vl4b_sam3_v1
cd "$ROOT"
mkdir -p .tools .cache/uv

if [[ ! -x .venv/bin/python ]]; then
  /root/miniconda3/bin/conda create -y -p "$ROOT/.venv" python=3.11 pip
fi

export UV_CACHE_DIR="$ROOT/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$ROOT/.cache/uv/python"
.venv/bin/python -m pip install --disable-pip-version-check uv
export VIRTUAL_ENV="$ROOT/.venv"
.venv/bin/uv sync --project Sa2VA/projects/sa2va --extra latest --active
.venv/bin/uv pip install --python .venv/bin/python pytest
.venv/bin/python --version
