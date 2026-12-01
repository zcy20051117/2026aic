#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/autodl-tmp/aic/code_speedtest
RUN_NAME=yolo26l_sem_speedtest_v1
source "$ROOT/env.sh"
cd "$ROOT"
echo $$ > "$ROOT/logs/$RUN_NAME.pid"

set +e
python train/train_yolo26l_sem.py 2>&1 | tee "$ROOT/logs/$RUN_NAME.log"
train_status=${PIPESTATUS[0]}
set -e
printf '%s\n' "$train_status" > "$ROOT/logs/$RUN_NAME.exit_code"

if [[ "$train_status" -eq 0 ]]; then
  python train/evaluate_val.py \
    --model "$ROOT/outputs/train/$RUN_NAME/weights/best.pt" \
    --output "$ROOT/outputs/val/$RUN_NAME" \
    2>&1 | tee "$ROOT/logs/${RUN_NAME}_final_validation.log"
fi

exit "$train_status"
