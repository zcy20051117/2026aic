#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/aic/code2/lora_v1
PYTHONPATH=src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv_sam3/bin/python scripts/formal_train_lora.py "$@"
