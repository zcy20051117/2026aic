#!/usr/bin/env bash
set -euo pipefail

bundle="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$bundle/scripts/common.sh"
config="$(python "$bundle/scripts/prepare_config.py" --bundle-root "$bundle")"
cd "$bundle/project"
python -m aic_dino_m2f.train --config "$config" "$@"
