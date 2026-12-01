# DINOv3 + Mask2Former Barren small-area augmentation V3

This isolated experiment initializes from the Barren-weight V2 epoch-40
`best.pth` and trains epochs 41 through 50. The Barren semantic classification
weight is explicitly kept at `1.5`.

Only the training data path changes:

- every training sample receives one random D4 rotation/reflection;
- images with Barren ratio at most 1.48% use a 70% Barren-guided 512 crop;
- images with Barren ratio from 1.48% through 4.71% use a 70% guided 768 crop;
- inverse-frequency sampling uses weights 2.0/1.75/1.25 for the three Barren
  ratio bands while keeping exactly 5,597 draws per epoch;
- validation remains unchanged and never uses augmentation or weighted sampling.

Images use bilinear interpolation and masks use nearest-neighbor interpolation.
The model, optimizer, loss point sampling, data split, effective batch size, and
learning-rate schedule are unchanged from V2.

Validation loss is displayed as `testloss`. `epoch_metrics.csv` also records
per-class IoU, precision, and recall. `best.pth` remains selected by overall
mIoU; `best_barren.pth` is selected by Barren IoU only when mIoU is at least
0.792. Test1 is never read.

## CPU verification

```bash
cd /root/autodl-tmp/aic/code3/baseline_v1/barren_small_aug_v3
source env.sh
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m pytest -q
```

## GPU smoke test

```bash
cd /root/autodl-tmp/aic/code3/baseline_v1/barren_small_aug_v3
source env.sh
python scripts/smoke_v2.py --config configs/baseline_v1.yaml \
  --init-checkpoint /root/autodl-tmp/aic/code3/baseline_v1/barren_weight_v2/outputs/dinov3_vitl16_m2f_barren_weight_v2/checkpoints/best.pth
```

## Formal run

```bash
bash scripts/launch_formal.sh
tmux attach -t aic_dino_m2f_barren_aug_v3
```

The launcher first validates the epoch-40 initialization checkpoint on the
unchanged 1,399-image Fold0 and then trains epochs 41-50.
