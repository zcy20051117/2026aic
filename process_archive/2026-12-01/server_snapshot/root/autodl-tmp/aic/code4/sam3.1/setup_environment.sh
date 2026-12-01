#!/usr/bin/env bash
set -euo pipefail
project=/root/autodl-tmp/aic/code4/sam3.1
cd "$project"
mkdir -p logs .cache/pip .cache/wheels .cache/torch .cache/triton .tmp
export TMPDIR="$project/.tmp"
export PIP_CACHE_DIR="$project/.cache/pip"
export PIP_DISABLE_PIP_VERSION_CHECK=1
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
if [[ ! -x .venv/bin/python ]]; then
  /root/miniconda3/bin/python -m venv --system-site-packages .venv
fi
# Reuse the host CUDA/PyTorch stack. All additions go into this project's venv.
cat > constraints.environment.txt <<'EOF'
torch==2.8.0+cu128
torchvision==0.23.0+cu128
triton==3.4.0
numpy==1.26.4
setuptools==80.9.0
opencv-python-headless==4.11.0.86
scipy==1.15.3
scikit-image==0.25.2
scikit-learn==1.7.2
pandas==2.2.3
matplotlib==3.10.5
tifffile==2025.5.10
EOF
.venv/bin/python -m pip install --no-cache-dir 'pip>=25' 'setuptools==80.9.0' wheel
.venv/bin/python -m pip install --no-cache-dir --no-build-isolation \
  --find-links .cache/wheels \
  -c constraints.environment.txt \
  -e './sam3-main[train]' \
  'numpy==1.26.4' 'setuptools==80.9.0' \
  'opencv-python-headless==4.11.0.86' \
  einops ninja psutil pycocotools pillow matplotlib pandas pytest
.venv/bin/python -m pip check
.venv/bin/python -m pip freeze > requirements.lock.txt
date -Is > logs/environment_install.complete
