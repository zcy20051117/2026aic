#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/aic/code4
source scripts/activate_env.sh
mkdir -p baseline/outputs/logs
log="baseline/outputs/logs/launch_$(date +%Y%m%d_%H%M%S).log"
python -u -m baseline.launch "$@" 2>&1 | tee "$log"
