#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=/root/autodl-tmp/aic/code2/sa2va_qwen3vl4b_sam3_v1
SESSION=aic_sa2va_v1
RUN_DIR="$PROJECT_ROOT/runs/formal_v1"
CHECKPOINT_DIR="$PROJECT_ROOT/checkpoints/formal_v1"
LOG_PATH="$PROJECT_ROOT/runs/formal_v1/train.log"
ARCHIVE_EXISTING=0

if [[ "${1:-}" == "--archive-existing" ]]; then
  ARCHIVE_EXISTING=1
elif [[ $# -gt 0 ]]; then
  echo "Usage: $0 [--archive-existing]" >&2
  exit 2
fi

source "$PROJECT_ROOT/env.sh"
cd "$PROJECT_ROOT"

if [[ ! -f pretrained/sa2va_hf/model.safetensors.index.json ]]; then
  echo "Missing pinned checkpoint. Run: python scripts/prepare_pretrained.py" >&2
  exit 1
fi
if ! python -c 'import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)'; then
  echo "CUDA is unavailable; restart AutoDL with a GPU before launching." >&2
  exit 1
fi
python scripts/verify_formal_gates.py
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session already exists: $SESSION" >&2
  exit 1
fi

if [[ -e "$RUN_DIR/metrics.jsonl" || -e "$CHECKPOINT_DIR/last.pt" ]]; then
  if [[ "$ARCHIVE_EXISTING" -ne 1 ]]; then
    echo "Existing formal artifacts found; use scripts/resume_formal.sh." >&2
    echo "To begin a genuinely new run, explicitly pass --archive-existing." >&2
    exit 1
  fi
  case "$RUN_DIR:$CHECKPOINT_DIR" in
    "$PROJECT_ROOT"/*:"$PROJECT_ROOT"/*) ;;
    *) echo "Unsafe archive target" >&2; exit 1 ;;
  esac
  STAMP=$(date -u +%Y%m%dT%H%M%SZ)
  ARCHIVE_DIR="$PROJECT_ROOT/archives/formal_v1_$STAMP"
  mkdir -p "$ARCHIVE_DIR"
  [[ -e "$RUN_DIR" ]] && mv "$RUN_DIR" "$ARCHIVE_DIR/run"
  [[ -e "$CHECKPOINT_DIR" ]] && mv "$CHECKPOINT_DIR" "$ARCHIVE_DIR/checkpoints"
fi

mkdir -p "$RUN_DIR" "$CHECKPOINT_DIR"
tmux new-session -d -s "$SESSION" bash -lc \
  "set -o pipefail; source '$PROJECT_ROOT/env.sh'; cd '$PROJECT_ROOT'; python scripts/train.py --config configs/formal_v1.json 2>&1 | tee '$LOG_PATH'"

echo "Started formal training in tmux session: $SESSION"
echo "Attach: tmux attach -t $SESSION"
echo "Log: $LOG_PATH"
