#!/usr/bin/env bash
set -euo pipefail

bundle="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
  echo "This bundle requires Linux x86_64." >&2
  exit 1
fi
if ! command -v python3.12 >/dev/null 2>&1; then
  echo "Python 3.12 is required; install it before running install.sh." >&2
  exit 1
fi
python3.12 -m venv "$bundle/.venv"
"$bundle/.venv/bin/python" -m pip install --no-cache-dir -r "$bundle/requirements.txt"
"$bundle/.venv/bin/python" -m pip check
echo "Environment installed in $bundle/.venv"
echo "Next: AIC_DATA_ROOT=/path/to/aic bash $bundle/run_train.sh"
