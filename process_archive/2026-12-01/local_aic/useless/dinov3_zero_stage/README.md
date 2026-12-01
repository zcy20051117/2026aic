# DINOv3 ViT-L/16 DINO.txt AIC Zero-training Evaluation

This directory is the only writable experiment workspace for the DINOv3
zero-training baseline. It imports Meta's official repository and never trains
or modifies a model.

## Fixed protocol

- Model: DINOv3 ViT-L/16 LVD-1689M plus the official DINO.txt extension.
- Classes: background, building, road, water, barren land, vegetation,
  agricultural land, vehicle.
- Prompt ensemble: all 80 templates from Meta's official segmentation notebook.
- Inference: original 1024x1024 RGB images, no resize or sliding window,
  ImageNet normalization, original-image batch size 4, and bilinear restoration
  of patch logits to 1024x1024.
- Validation: fixed Fold0, exactly 1399 images. Official ID 0 is ignored.
- Prohibited: training, optimizer, backward, AIC-derived prototypes, prompt
  tuning, Test1 inference, submission, TTA, and ensemble.

## Static verification without a GPU

```bash
. /root/autodl-tmp/aic/code/env.sh
cd /root/autodl-tmp/aic/code3
export PYTHONPATH=/root/autodl-tmp/aic/code3:/root/autodl-tmp/aic/code
python -m pytest zero/tests -q
python -m zero.evaluate_zero --mode preflight
```

Static preflight verifies all model hashes and input paths. CUDA may be absent
in this mode.

## GPU smoke test

Run only after a GPU has been enabled:

```bash
. /root/autodl-tmp/aic/code/env.sh
cd /root/autodl-tmp/aic/code3
export PYTHONPATH=/root/autodl-tmp/aic/code3:/root/autodl-tmp/aic/code
export OMP_NUM_THREADS=1
CUDA_VISIBLE_DEVICES=0 python -u -m zero.evaluate_zero --mode smoke --limit 8 --batch-size 4
```

Do not start the 1399-image formal run until the smoke output, runtime, memory,
prediction shapes, finite values, and safety snapshots have been reviewed.

## Formal Fold0 evaluation

```bash
. /root/autodl-tmp/aic/code/env.sh
cd /root/autodl-tmp/aic/code3
export PYTHONPATH=/root/autodl-tmp/aic/code3:/root/autodl-tmp/aic/code
export OMP_NUM_THREADS=1
CUDA_VISIBLE_DEVICES=0 python -u -m zero.evaluate_zero --mode formal --batch-size 4
```

Formal output is fixed at:

```text
/root/autodl-tmp/aic/code3/zero/outputs/dinov3_vitl16_zero_v2_full1024_b4
```
