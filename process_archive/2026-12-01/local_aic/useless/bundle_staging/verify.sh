#!/usr/bin/env bash
set -euo pipefail

bundle="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$bundle/scripts/common.sh"
python "$bundle/scripts/prepare_config.py" --bundle-root "$bundle" --check-only
cd "$bundle/project"
python -m pytest -q tests "$bundle/tests"
python -c 'import torch; from dinov3.hub.backbones import dinov3_vitl16; print("torch", torch.__version__, "CUDA available", torch.cuda.is_available())'
