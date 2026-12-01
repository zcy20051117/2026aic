#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/autodl-tmp/aic/code_speedtest
LOG_DIR="$ROOT/logs"
TIMING_FILE="$LOG_DIR/improvement_ladder_timing.txt"
source "$ROOT/env.sh"
cd "$ROOT"
mkdir -p "$LOG_DIR"

started_epoch=$(date +%s)
started_at=$(date --iso-8601=seconds)

write_timing() {
  workflow_status=$?
  finished_epoch=$(date +%s)
  elapsed=$((finished_epoch - started_epoch))
  {
    printf 'started_at=%s\n' "$started_at"
    printf 'finished_at=%s\n' "$(date --iso-8601=seconds)"
    printf 'workflow_exit_status=%s\n' "$workflow_status"
    printf 'elapsed_seconds=%s\n' "$elapsed"
    printf 'elapsed_hms=%02d:%02d:%02d\n' "$((elapsed / 3600))" "$(((elapsed % 3600) / 60))" "$((elapsed % 60))"
  } | tee "$TIMING_FILE"
}
trap write_timing EXIT

python scripts/run_improvement_ladder.py "$@" 2>&1 | tee "$LOG_DIR/improvement_ladder.log"

