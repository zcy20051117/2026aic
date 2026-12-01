#!/usr/bin/env bash
set -euo pipefail
experiment="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$experiment/.."
source env.sh
mkdir -p "$experiment/logs"
{
  python -m pytest -q loveda/tests &&
  python -m loveda.train --config "$experiment/config.yaml" --prepare-only &&
  python -m loveda.verify
} 2>&1 | tee -a "$experiment/logs/verify.log"
