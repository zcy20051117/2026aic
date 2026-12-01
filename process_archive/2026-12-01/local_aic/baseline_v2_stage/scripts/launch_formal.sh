#!/usr/bin/env bash
set -euo pipefail
project=/root/autodl-tmp/aic/code3/baseline_v2
session=aic_dino_upernet_v2
if tmux has-session -t "$session" 2>/dev/null; then
  echo "Session already running: $session" >&2
  exit 1
fi
mkdir -p "$project/logs"
timestamp=$(date +%Y%m%d_%H%M%S)
log="$project/logs/formal_$timestamp.log"
tmux new-session -d -s "$session" "bash -lc 'set -o pipefail; cd $project; source env.sh; python -m aic_dino_upernet.train --config configs/baseline_v2.yaml 2>&1 | tee $log'"
echo "Started $session; follow with: tmux attach -t $session"
echo "Log: $log"
