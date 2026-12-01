#!/usr/bin/env bash
set -euo pipefail
source /root/autodl-tmp/aic/code3/v3/train_memorization_v1/env.sh
cd /root/autodl-tmp/aic/code3/v3/train_memorization_v1
export PYTHONPATH="$PWD:$PYTHONPATH"
python -u train.py "$@"
if python - <<'PY'
import json
from pathlib import Path
status=json.loads(Path('reports/status.json').read_text())
raise SystemExit(0 if status.get('state')=='training_stopped_on_validation_threshold' else 1)
PY
then
  exit 0
fi
python -u infer.py
