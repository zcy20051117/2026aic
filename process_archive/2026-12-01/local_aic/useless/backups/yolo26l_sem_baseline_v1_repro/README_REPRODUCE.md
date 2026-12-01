# YOLO26l-sem Baseline v1 Reproducibility Bundle

Generated from the completed AutoDL experiment. This is semantic segmentation, not instance segmentation.

## Experiment Identity

- Experiment: YOLO26l-sem Baseline v1
- Model: yolo26l-sem.pt
- Best checkpoint: `weights/best.pt`
- Best epoch: 63
- Best Fold0 mIoU: 0.80734
- Training stopped at epoch 83 after patience 20.

## Dataset

Official data are intentionally excluded. Restore them beneath an AIC root as:

```text
train/images/       6996 PNGs
train/masks/        6996 PNGs
test_1/images/       500 PNGs
splits/v1/          restore from this bundle's split/
```

From the AIC root, verify the exact inputs with:

```bash
sha256sum -c /path/to/bundle/manifests/dataset_manifest.sha256
sha256sum -c /path/to/bundle/manifests/test1_manifest.sha256
```

Training manifest: 13992 files, 12571480076 bytes. Test1 manifest: 500 files, 877231519 bytes.

## Classes / Label Mapping

Official IDs: 0 Ignore, 1 Background, 2 Building, 3 Road, 4 Water, 5 Barren, 6 Vegetation, 7 Agricultural, 8 Vehicle.

Training IDs: Official 0 -> 255 (ignored); Official 1..8 -> YOLO 0..7. Predictions map YOLO 0..7 -> Official 1..8.

## Split

- Version: v1
- Train: 5597 (Fold1-4)
- Validation: 1399 (Fold0)
- `fold_assignment.csv` SHA-256: `6ce1613e15800f5d8a9ef4bbe46eb0997fd587376a94699d2cce523343d92f0a`

Verify with `sha256sum split/fold_assignment.csv`.

## Environment

Do not copy the old virtual environment; it is excluded. On a compatible AutoDL PyTorch image:

```bash
python -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r environment/requirements-lock.txt
```

Exact observed software/hardware is recorded in `environment/environment.txt` and `EXPERIMENT_SUMMARY.json`. Small numerical differences may remain across GPUs, drivers, CUDA, cuDNN and PyTorch kernels; this is experiment-level reproducibility, not a promise of bitwise training identity across hardware.

## Model

The official pretrained model is bundled as `models/yolo26l-sem.pt` so the initialization is frozen. SHA-256: `e4dfbd78b4bd54cbcb984aef035248af7e2559d227dc8fbf41b4f1864bc2cd21`. Source information is in `models/model_info.txt`.

## Training

Restore this bundle's `code/` directories and root project files to the server code directory, restore `models/yolo26l-sem.pt`, and restore `split/` to `splits/v1/`. Then:

```bash
source env.sh
python scripts/prepare_split_view.py
python train/train_yolo26l_sem.py
```

The resolved configuration records 1024 input, batch 8, workers 8, seed 42, deterministic mode, full fine-tuning, no semantic random augmentation, no class weighting, and the project-local CE-only semantic loss.

## Resume

Place `weights/last.pt` at the formal output checkpoint path and run:

```bash
source env.sh
python train/train_yolo26l_sem.py --resume
```

## Validation

To evaluate fixed Fold0 with the official-style 8-class mIoU evaluator:

```bash
source env.sh
python train/evaluate_val.py --model outputs/train/yolo26l_sem_baseline_v1/weights/best.pt --output outputs/val/yolo26l_sem_baseline_v1
```

The completed run retained native full-Fold0 best-checkpoint validation in the formal training output/log. A separate final independent full-Fold0 output directory was not present when this bundle was built; no result was fabricated.

## Test1 Inference

Only after validation, use `best.pt`:

```bash
source env.sh
python inference/infer_test1.py
python inference/validate_submission.py
```

No formal Test1 prediction or submission is contained in this backup.

## Final Metrics

- mIoU: 0.807340000
- Pixel accuracy: 0.911268651
- Background: 0.762110114
- Building: 0.878965139
- Road: 0.861298382
- Water: 0.900175869
- Barren: 0.505845428
- Vegetation: 0.906015158
- Agricultural: 0.780992925
- Vehicle: 0.863341331

## Integrity

Run `sha256sum -c MANIFEST.sha256` in this bundle root. The archive sidecar validates the compressed archive itself.
