#!/usr/bin/env bash
set -euo pipefail
source /root/autodl-tmp/aic/code3/v3/train_memorization_v1/env.sh
cd /root/autodl-tmp/aic/code3/v3/train_memorization_v1
export PYTHONPATH="$PWD:$PYTHONPATH"
python -u train.py "$@"
python -u infer.py
