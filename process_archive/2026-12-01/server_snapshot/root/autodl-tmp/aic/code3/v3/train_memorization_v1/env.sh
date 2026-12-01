#!/usr/bin/env bash
source /root/autodl-tmp/aic/code2/env.sh
experiment=/root/autodl-tmp/aic/code3/v3/train_memorization_v1
export PYTHONPATH="$experiment:$experiment/vendor/dinov3-main:$PYTHONPATH"
export PYTHONUNBUFFERED=1
