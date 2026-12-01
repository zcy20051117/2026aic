#!/usr/bin/env bash
set -euo pipefail

project=/root/autodl-tmp/aic/code3/baseline_v1
session=aic_dinov3_m2f_baseline_v1
cd "$project"
source env.sh

for artifact in artifacts/smoke_report.json artifacts/overfit_report.json artifacts/probe_report.json; do
  test -f "$artifact" || { echo "Missing GPU gate artifact: $artifact" >&2; exit 1; }
done
if tmux has-session -t "$session" 2>/dev/null; then
  echo "Refusing duplicate tmux session: $session" >&2
  exit 1
fi
mkdir -p logs
stamp=$(date +%Y%m%d_%H%M%S)
log="$project/logs/formal_${stamp}.log"
tmux new-session -d -s "$session" "bash -lc 'set -o pipefail; cd $project; source env.sh; python -m aic_dino_m2f.train --config configs/baseline_v1.yaml 2>&1 | tee $log'"
echo "Started $session; follow with: tmux attach -t $session"
echo "Log: $log"
