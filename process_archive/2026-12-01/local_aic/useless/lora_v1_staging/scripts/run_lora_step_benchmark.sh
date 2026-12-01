#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/aic/code2/lora_v1
mkdir -p outputs/sam3_lora_v1/preflight/lora_step_benchmark
PYTHONPATH=src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv_sam3/bin/python scripts/lora_step_benchmark.py > outputs/sam3_lora_v1/preflight/lora_step_benchmark/console.log 2>&1
