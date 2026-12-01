#!/usr/bin/env bash
set -euo pipefail

project=/root/autodl-tmp/aic/code3/baseline_v1/barren_weight_v2
checkpoint=/root/autodl-tmp/aic/code3/baseline_v1/outputs/dinov3_vitl16_m2f_frozen_baseline_v1/checkpoints/best.pth
session=aic_dino_m2f_barren_v2

cd "$project"
source env.sh
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

test -f "$checkpoint" || { echo "Missing epoch-34 best checkpoint: $checkpoint" >&2; exit 1; }
if tmux has-session -t "$session" 2>/dev/null; then
  echo "Refusing duplicate tmux session: $session" >&2
  exit 1
fi

mkdir -p logs
stamp=$(date +%Y%m%d_%H%M%S)
log="$project/logs/formal_${stamp}.log"
tmux new-session -d -s "$session" \
  "bash -lc 'set -o pipefail; cd $project; source env.sh; export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4; python -m aic_dino_m2f.train --config configs/baseline_v1.yaml --init-checkpoint $checkpoint --end-epoch 44 2>&1 | tee $log'"
echo "Started $session; follow with: tmux attach -t $session"
echo "Log: $log"
