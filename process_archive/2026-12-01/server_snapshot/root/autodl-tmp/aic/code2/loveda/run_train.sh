#!/usr/bin/env bash
set -euo pipefail
experiment="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$experiment/.."
source env.sh
mkdir -p "$experiment/logs"
python -m loveda.train --config "$experiment/config.yaml" "$@" 2>&1 | tee -a "$experiment/logs/train.log"
