#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/autodl-tmp/aic/code
source "$ROOT/env.sh"
cd "$ROOT"
echo $$ > "$ROOT/logs/yolo26l_sem_baseline_v1.pid"

set +e
python train/train_yolo26l_sem.py 2>&1 | tee "$ROOT/logs/yolo26l_sem_baseline_v1.log"
train_status=${PIPESTATUS[0]}
set -e
printf '%s\n' "$train_status" > "$ROOT/logs/yolo26l_sem_baseline_v1.exit_code"

if [[ "$train_status" -eq 0 ]]; then
  python train/evaluate_val.py \
    --model "$ROOT/outputs/train/yolo26l_sem_baseline_v1/weights/best.pt" \
    --output "$ROOT/outputs/val/yolo26l_sem_baseline_v1" \
    2>&1 | tee "$ROOT/logs/yolo26l_sem_baseline_v1_final_validation.log"
fi

exit "$train_status"
