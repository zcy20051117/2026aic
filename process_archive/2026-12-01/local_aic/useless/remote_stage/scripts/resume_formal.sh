#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=/root/autodl-tmp/aic/code2/sa2va_qwen3vl4b_sam3_v1
SESSION=aic_sa2va_v1
RUN_DIR="$PROJECT_ROOT/runs/formal_v1"
CHECKPOINT="$PROJECT_ROOT/checkpoints/formal_v1/last.pt"
LOG_PATH="$PROJECT_ROOT/runs/formal_v1/train.log"

source "$PROJECT_ROOT/env.sh"
cd "$PROJECT_ROOT"

if [[ ! -f "$CHECKPOINT" ]]; then
  echo "Missing resume checkpoint: $CHECKPOINT" >&2
  exit 1
fi
if ! python -c 'import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)'; then
  echo "CUDA is unavailable; restart AutoDL with a GPU before resuming." >&2
  exit 1
fi
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session already exists: $SESSION" >&2
  exit 1
fi

mkdir -p "$RUN_DIR"
tmux new-session -d -s "$SESSION" bash -lc \
  "set -o pipefail; source '$PROJECT_ROOT/env.sh'; cd '$PROJECT_ROOT'; python scripts/train.py --config configs/formal_v1.json --resume '$CHECKPOINT' 2>&1 | tee -a '$LOG_PATH'"

echo "Resumed formal training in tmux session: $SESSION"
echo "Attach: tmux attach -t $SESSION"
echo "Log: $LOG_PATH"
