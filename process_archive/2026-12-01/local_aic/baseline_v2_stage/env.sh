#!/usr/bin/env bash
set -e
project=/root/autodl-tmp/aic/code3/baseline_v2
export VIRTUAL_ENV=/root/autodl-tmp/aic/code3/baseline_v1/.venv
export PATH="$VIRTUAL_ENV/bin:$PATH"
export PYTHONPATH="$project:/root/autodl-tmp/aic/code3/models/dinov3-main${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1
