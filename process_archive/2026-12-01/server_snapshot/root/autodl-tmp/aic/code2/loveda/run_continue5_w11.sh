#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/aic/code2
source env.sh
mkdir -p loveda/logs
python -m loveda.continue_train --config loveda/continue5_w11.yaml "$@" 2>&1 | tee -a loveda/logs/continue5_w11.log
