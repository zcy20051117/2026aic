#!/usr/bin/env bash
export AIC_SA2VA_ROOT=/root/autodl-tmp/aic/code2/sa2va_qwen3vl4b_sam3_v1
export PATH="$AIC_SA2VA_ROOT/.venv/bin:$AIC_SA2VA_ROOT/.tools:$PATH"
export PYTHONPATH="$AIC_SA2VA_ROOT:$AIC_SA2VA_ROOT/Sa2VA${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$AIC_SA2VA_ROOT/.cache/huggingface"
export HF_ENDPOINT="https://hf-mirror.com"
export TORCH_HOME="$AIC_SA2VA_ROOT/.cache/torch"
export PIP_CACHE_DIR="$AIC_SA2VA_ROOT/.cache/pip"
export UV_CACHE_DIR="$AIC_SA2VA_ROOT/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$AIC_SA2VA_ROOT/.cache/uv/python"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TRITON_CACHE_DIR="$AIC_SA2VA_ROOT/.cache/triton"
mkdir -p "$TRITON_CACHE_DIR"
