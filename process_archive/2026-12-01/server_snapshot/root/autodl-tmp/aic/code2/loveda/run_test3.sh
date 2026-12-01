#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/aic/code2
source ./env.sh
python -m loveda.infer_test3
