#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/aic/code_speedtest
source env.sh
mkdir -p logs
log="logs/stage_c_$(date +%Y%m%d_%H%M%S).log"
persist_log() {
  result=$?
  trap - EXIT
  if [[ -d /root/autodl-fs/yolo26_stage_c_backup ]]; then
    cp "$log" /root/autodl-fs/yolo26_stage_c_backup/ || result=1
  fi
  exit "$result"
}
trap persist_log EXIT
python -u scripts/run_stage_c.py "$@" 2>&1 | tee "$log"
