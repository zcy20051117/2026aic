#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/autodl-tmp/aic/code_speedtest
RUN_NAME=sampler_v2_p1_mild_fold0
LOG_DIR="$ROOT/logs"
LOG_FILE="$LOG_DIR/${RUN_NAME}.log"
TIMING_FILE="$LOG_DIR/${RUN_NAME}_timing.txt"
BACKUP_ROOT=/root/autodl-fs/yolo26_sampler_v2_backup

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
    printf 'run=%s\n' "$RUN_NAME"
    printf 'started_at=%s\n' "$started_at"
    printf 'finished_at=%s\n' "$(date --iso-8601=seconds)"
    printf 'workflow_exit_status=%s\n' "$workflow_status"
    printf 'elapsed_seconds=%s\n' "$elapsed"
    printf 'elapsed_hms=%02d:%02d:%02d\n' "$((elapsed / 3600))" "$(((elapsed % 3600) / 60))" "$((elapsed % 60))"
  } | tee "$TIMING_FILE"
  if [[ "$workflow_status" -eq 0 ]]; then
    backup_status=0
    mkdir -p "$BACKUP_ROOT/outputs/train/$RUN_NAME" "$BACKUP_ROOT/outputs/val/$RUN_NAME" "$BACKUP_ROOT/logs" || backup_status=$?
    rsync -a "$ROOT/outputs/train/$RUN_NAME/" "$BACKUP_ROOT/outputs/train/$RUN_NAME/" || backup_status=$?
    rsync -a "$ROOT/outputs/val/$RUN_NAME/" "$BACKUP_ROOT/outputs/val/$RUN_NAME/" || backup_status=$?
    rsync -a "$LOG_FILE" "$TIMING_FILE" "$BACKUP_ROOT/logs/" || backup_status=$?
    if [[ "$backup_status" -ne 0 ]]; then
      workflow_status=$backup_status
    fi
  fi
  exit "$workflow_status"
}
trap finish EXIT

python scripts/prepare_twofold_views.py --fold 0
python train/smoke_sampler_v2.py 2>&1 | tee "$LOG_FILE"
python train/train_yolo26l_sem.py --config configs/sampler_v2_p1_mild_fold0.yaml 2>&1 | tee -a "$LOG_FILE"
python train/evaluate_val.py \
  --model "$ROOT/outputs/train/$RUN_NAME/weights/best.pt" \
  --output "$ROOT/outputs/val/$RUN_NAME" \
  --batch 1 \
  --worst-count 30 \
  --fold 0 2>&1 | tee -a "$LOG_FILE"
