#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/aic/code_speedtest
source env.sh
mkdir -p logs
log="logs/stage_c_resume_$(date +%Y%m%d_%H%M%S).log"
python -u scripts/resume_stage_c.py "$@" 2>&1 | tee "$log"
cp "$log" /root/autodl-fs/yolo26_stage_c_backup/
