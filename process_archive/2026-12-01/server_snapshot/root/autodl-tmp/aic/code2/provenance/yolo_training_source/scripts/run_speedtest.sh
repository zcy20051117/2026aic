#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/autodl-tmp/aic/code_speedtest
TIMING_FILE="$ROOT/logs/speedtest_timing.txt"
source "$ROOT/env.sh"
cd "$ROOT"
mkdir -p "$ROOT/logs"

total_start=$(date +%s)
started_at=$(date --iso-8601=seconds)
formal_start=0

write_timing() {
  workflow_status=$?
  finished_at=$(date --iso-8601=seconds)
  finished_epoch=$(date +%s)
  total_seconds=$((finished_epoch - total_start))
  if [[ "$formal_start" -gt 0 ]]; then
    formal_seconds=$((finished_epoch - formal_start))
  else
    formal_seconds=0
  fi
  {
    printf 'started_at=%s\n' "$started_at"
    printf 'finished_at=%s\n' "$finished_at"
    printf 'workflow_exit_status=%s\n' "$workflow_status"
    printf 'formal_seconds=%s\n' "$formal_seconds"
    printf 'formal_hms=%02d:%02d:%02d\n' "$((formal_seconds / 3600))" "$(((formal_seconds % 3600) / 60))" "$((formal_seconds % 60))"
    printf 'total_seconds=%s\n' "$total_seconds"
    printf 'total_hms=%02d:%02d:%02d\n' "$((total_seconds / 3600))" "$(((total_seconds % 3600) / 60))" "$((total_seconds % 60))"
  } | tee "$TIMING_FILE"
}
trap write_timing EXIT

python scripts/check_environment.py
python scripts/prepare_split_view.py --verify-only
python scripts/probe_batch.py

formal_start=$(date +%s)
set +e
bash scripts/run_formal.sh
formal_status=$?
set -e

exit "$formal_status"
