#!/usr/bin/env bash
set -euo pipefail

project=/root/autodl-tmp/aic/code3/baseline_v1/pseudo_full_mix_v7
session=aic_pseudo_full_v7
log="$project/logs/train_pseudo_v7.log"
output="$project/outputs/v5best_test2_pseudo_full_mix_v7"

cd "$project"
if tmux has-session -t "$session" 2>/dev/null; then
  echo "Session already exists: $session" >&2
  exit 1
fi
if [[ -e "$output" ]]; then
  echo "Run output already exists: $output" >&2
  exit 1
fi
if [[ -e "$log" ]]; then
  echo "Run log already exists: $log" >&2
  exit 1
fi
mkdir -p logs
tmux new-session -d -s "$session" \
  "bash -lc 'set -o pipefail; cd $project; source env.sh; export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4; python -m scripts.train_pseudo_v7 --config configs/pseudo_v7.yaml 2>&1 | tee $log'"
echo "Started $session"
echo "Log: $log"
