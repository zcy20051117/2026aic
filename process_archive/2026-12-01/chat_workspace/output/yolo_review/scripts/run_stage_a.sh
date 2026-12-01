#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/aic/code_speedtest
source env.sh
mkdir -p logs
log="logs/stage_a_v2_ce_fold0_$(date +%Y%m%d_%H%M%S).log"
persist_log() {
  result=$?
  trap - EXIT
  if [[ -d /root/autodl-fs/yolo26_stage_a_backup/stage_a_v2_ce_fold0 ]]; then
    cp "$log" /root/autodl-fs/yolo26_stage_a_backup/stage_a_v2_ce_fold0/ || result=1
  fi
  exit "$result"
}
trap persist_log EXIT
python -u scripts/run_stage_a.py "$@" 2>&1 | tee "$log"
