#!/usr/bin/env bash
set -euo pipefail

project=/root/autodl-tmp/aic/code3/baseline_v1/barren_clean_hard_v4
session=aic_dino_m2f_clean_hard_v4

cd "$project"
source env.sh
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

if tmux has-session -t "$session" 2>/dev/null; then
  echo "Refusing duplicate tmux session: $session" >&2
  exit 1
fi

mkdir -p logs
stamp=$(date +%Y%m%d_%H%M%S)
log="$project/logs/formal_${stamp}.log"
tmux new-session -d -s "$session" \
  "bash -lc 'set -euo pipefail; cd $project; source env.sh; export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4; python -m aic_dino_m2f.train --config configs/baseline_v1.yaml --end-epoch 50 2>&1 | tee $log; python -m aic_dino_m2f.evaluate_hard --config configs/baseline_v1.yaml --checkpoint outputs/dinov3_vitl16_m2f_barren_clean_hard_v4/checkpoints/best.pth --output outputs/dinov3_vitl16_m2f_barren_clean_hard_v4/hard_validation_best 2>&1 | tee -a $log'"
echo "Started $session; follow with: tmux attach -t $session"
echo "Log: $log"
