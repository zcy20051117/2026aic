# DINOv3 ViT-L/16 + Mask2Former baseline v1

This project trains one supervised AIC semantic-segmentation model: a fully frozen
`facebook/dinov3-vitl16-pretrain-lvd1689m` backbone, the trainable official-style
multi-scale adapter, and a randomly initialized 256-dimensional Mask2Former. It does
not use LoRA, DINO.txt, Test1, pseudo-labels, extra data, TTA, or an ensemble.

## Fixed protocol

- Input: RGB 1024x1024, ImageNet normalization, no resize/crop/augmentation.
- Train: frozen Fold1-4 list (5597 images); validation: frozen Fold0 (1399 images).
- Labels: official Ignore 0 -> internal 255; official 1..8 -> internal 0..7.
- Model: DINO blocks `[4,11,17,23]`, adapter strides `[4,8,16,32]`, 100 queries,
  eight scored classes plus query-only no-object, six pixel-encoder layers and nine
  actual query-decoder layers.
- Selection: one global int64 confusion matrix, unrounded eight-class mIoU,
  strict improvement only, patience 20, maximum 150 epochs.
- Checkpoints omit the immutable frozen backbone tensor data. They require the exact
  original backbone file and SHA recorded in checkpoint metadata.

Everything written by this experiment stays below
`/root/autodl-tmp/aic/code3/baseline_v1`. Source data, splits, official DINO source,
weights, YOLO, zero-shot work, and other experiments remain read-only.

## Environment and CPU preflight

```bash
cd /root/autodl-tmp/aic/code3/baseline_v1
source env.sh
python scripts/preflight.py --config configs/baseline_v1.yaml
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m pytest -q
```

The CPU test thread limit avoids severe oversubscription on this 128-logical-CPU
host; it is not applied to formal GPU training. The measured configuration uses
physical batch 2 with four-step accumulation for effective batch 8. Batch 2 peaked
at 19.38 GiB on the 31.48 GiB RTX 4080 SUPER; batch 4 reached OOM and is rejected.

## Required GPU gates

Run these in order after CUDA is enabled and no other compute process owns the GPU:

```bash
python scripts/smoke.py --config configs/baseline_v1.yaml
python scripts/overfit.py --config configs/baseline_v1.yaml --epochs 3
python scripts/batch_probe.py --config configs/baseline_v1.yaml
```

All three commands have live `tqdm` progress bars. They write bounded diagnostic
reports under `artifacts/` and never feed their trained state into the formal run.
After reviewing the probe and setting the measured physical batch, rerun preflight
so `artifacts/resolved_config.yaml` and its hash match the formal configuration.

## Formal training and monitoring

```bash
bash scripts/launch_formal.sh
tmux attach -t aic_dinov3_m2f_baseline_v1
tail -f logs/formal_*.log
```

The launcher refuses a duplicate tmux session and requires all GPU gate reports.
Training refuses to overwrite a non-empty formal output. Resume is always explicit:

```bash
python -m aic_dino_m2f.train \
  --config configs/baseline_v1.yaml \
  --resume outputs/dinov3_vitl16_m2f_frozen_baseline_v1/checkpoints/last.pth
```

Training and validation expose `tqdm` bars with samples, losses/mIoU, throughput,
LR, and peak CUDA memory. Per-epoch metrics, confusion matrices, strict `best.pth`,
and fully resumable `last.pth` are written under the formal output directory.

## Independent Fold0 evaluation

```bash
python -m aic_dino_m2f.evaluate \
  --config configs/baseline_v1.yaml \
  --checkpoint outputs/dinov3_vitl16_m2f_frozen_baseline_v1/checkpoints/best.pth \
  --output outputs/final_fold0_evaluation
```

The evaluator is restricted to the configured Fold0 list. The final best reload is
also performed automatically after training; overall and per-class results should
match the recorded best validation metrics within absolute tolerance `1e-4`.

## Pure-image prediction and format validation

Prediction accepts an image directory only; it has no mask/GT argument. Do not point
it at Test1 for this task. For a permitted image-only directory:

```bash
python -m aic_dino_m2f.predict \
  --config configs/baseline_v1.yaml \
  --checkpoint outputs/dinov3_vitl16_m2f_frozen_baseline_v1/checkpoints/best.pth \
  --image-dir /path/to/permitted/images \
  --output-dir outputs/predictions_check

python scripts/validate_prediction_format.py \
  outputs/predictions_check /path/to/permitted_names.txt
```

Predictions are original-name, 1024x1024, single-channel uint8 PNG files containing
official IDs 1..8. Semantic composition uses the nine-way class softmax followed by
no-object removal and resized mask logits followed by sigmoid; it never uses GT to
alter predictions.
