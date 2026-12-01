#!/usr/bin/env bash
set -euo pipefail
project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$project/env.sh"
cd "$project"
exec python -m aic_dual_m2f.train_full "$@"
