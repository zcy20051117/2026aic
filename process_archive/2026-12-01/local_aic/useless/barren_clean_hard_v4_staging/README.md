# DINOv3 + Mask2Former cleaned hard-sample V4

Independent experiment from the DINOv3 ViT-L/16 pretrained backbone. The
backbone stays frozen; the adapter and Mask2Former head start fresh. No V2/V3
checkpoint is loaded. Barren semantic classification weight remains 1.5.

- Clean original training: 5,464 images.
- Heavy processed variants: 1,024 images selected from `trainadd.txt` by
  intersection with the clean training list. Three variants whose originals
  were removed by cleaning are excluded.
- Clean validation: 1,368 images. Neither validation image nor mask is used as
  a training source.
- Both original and hard variants use V3 D4, Barren-guided crops, and Barren
  weighted sampling. Hard variants share their original ground-truth masks.
- Weighted sampling draws 6,488 samples per epoch with replacement; the
  observed hard draw fraction is logged, and need not equal 1,024 / 6,488.
- At most 50 epochs, with eight consecutive non-improving clean-val mIoU
  epochs triggering early stopping. The 50-epoch polynomial LR schedule uses
  the new 6,488-draw epoch length.
- Physical batch size is 4 with two gradient-accumulation steps, keeping the
  effective batch at 8. The interrupted batch-2 run stopped during epoch 1 and
  has no checkpoint, so this run starts fresh in a separate output directory.

Training tqdm shows `trainloss`; validation tqdm shows `valloss`. The console
and `epoch_metrics.csv` report `train_loss_total`, `val_loss_total`, component
losses, per-class metrics, and `train_hard_fraction`. The best checkpoint is
selected by clean-val mIoU. After training, a deterministic v2-like degraded
validation run writes diagnostics only. This PIL version approximates the
trainadd/OpenCV profile but is not pixel-for-pixel identical.

## Verify before launching

```bash
cd /root/autodl-tmp/aic/code3/baseline_v1/barren_clean_hard_v4
source env.sh
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m pytest -q
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python scripts/smoke_clean_hard.py --config configs/baseline_v1.yaml
```

## Formal run

```bash
cd /root/autodl-tmp/aic/code3/baseline_v1/barren_clean_hard_v4
bash scripts/launch_formal.sh
tmux attach -t aic_dino_m2f_clean_hard_v4_b4a2
```

Outputs are under
`outputs/dinov3_vitl16_m2f_barren_clean_hard_v4_b4a2/`; the final diagnostic is
`hard_validation_best/metrics.json`. The formal launcher refuses a duplicate
tmux session or an existing non-resume training output directory.
