"""Reuse the installed SAM runtime and archived E17 model implementation."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SAM_ROOT = HERE.parent / 'sam3.1'
BUNDLE = SAM_ROOT / 'aic_e17_model_and_training_code'
for folder in (SAM_ROOT / 'sam3-main', BUNDLE / 'code'):
    sys.path.insert(0, str(folder))
