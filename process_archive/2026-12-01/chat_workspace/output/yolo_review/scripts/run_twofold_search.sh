#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/autodl-tmp/aic/code_speedtest
phase=""
for argument in "$@"; do
  case "$argument" in
    --screen) phase=screen ;;
    --final) phase=final ;;
  esac
done
if [[ "$phase" != "screen" && "$phase" != "final" ]]; then
  printf 'Usage: bash scripts/run_twofold_search.sh --screen|--final [--overwrite-existing]\n' >&2
  exit 2
fi

LOG_DIR="$ROOT/logs"
LOG_FILE="$LOG_DIR/twofold_${phase}.log"
TIMING_FILE="$LOG_DIR/twofold_${phase}_timing.txt"
source "$ROOT/env.sh"
cd "$ROOT"
mkdir -p "$LOG_DIR"

started_epoch=$(date +%s)
started_at=$(date --iso-8601=seconds)
finish() {
  workflow_status=$?
  trap - EXIT
  set +e
  finished_epoch=$(date +%s)
  elapsed=$((finished_epoch - started_epoch))
  {
    printf 'phase=%s\n' "$phase"
    printf 'started_at=%s\n' "$started_at"
    printf 'finished_at=%s\n' "$(date --iso-8601=seconds)"
    printf 'workflow_exit_status=%s\n' "$workflow_status"
    printf 'elapsed_seconds=%s\n' "$elapsed"
    printf 'elapsed_hms=%02d:%02d:%02d\n' "$((elapsed / 3600))" "$(((elapsed % 3600) / 60))" "$((elapsed % 60))"
  } | tee "$TIMING_FILE"
  if [[ "$workflow_status" -eq 0 ]]; then
    BACKUP_ROOT=/root/autodl-fs/yolo26_twofold_backup
    backup_status=0
    mkdir -p "$BACKUP_ROOT/outputs/train" "$BACKUP_ROOT/outputs/val" "$BACKUP_ROOT/logs" || backup_status=$?
    rsync -a "$ROOT/outputs/twofold_search/" "$BACKUP_ROOT/outputs/twofold_search/" || backup_status=$?
    shopt -s nullglob
    for path in "$ROOT"/outputs/train/twofold_*; do
      rsync -a "$path/" "$BACKUP_ROOT/outputs/train/$(basename "$path")/" || backup_status=$?
    done
    for path in "$ROOT"/outputs/val/twofold_*; do
      rsync -a "$path/" "$BACKUP_ROOT/outputs/val/$(basename "$path")/" || backup_status=$?
    done
    rsync -a "$ROOT/logs/twofold_"* "$BACKUP_ROOT/logs/" || backup_status=$?
    if [[ "$backup_status" -ne 0 ]]; then
      workflow_status=$backup_status
    fi
  fi
  exit "$workflow_status"
}
trap finish EXIT

python scripts/run_twofold_search.py "$@" 2>&1 | tee "$LOG_FILE"
