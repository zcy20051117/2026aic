# DINOv3 + Mask2Former Barren-weight V2

This isolated experiment starts from the baseline epoch-34 `best.pth`, keeps the
original AdamW and 150-epoch polynomial schedule, and runs epochs 35 through 44.
Only the semantic classification weight for `Barren` changes from `1.0` to `1.5`.

Validation uses the frozen 1,399-image Fold0. Its loss is displayed as `testloss`
in tqdm and written to `epoch_metrics.csv` with `val_loss_*` column names. Test1
is never read.

## CPU verification

```bash
cd /root/autodl-tmp/aic/code3/baseline_v1/barren_weight_v2
source env.sh
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m pytest -q
```

## GPU smoke test

```bash
cd /root/autodl-tmp/aic/code3/baseline_v1/barren_weight_v2
source env.sh
python scripts/smoke_v2.py --config configs/baseline_v1.yaml
```

## Formal ten-epoch run

```bash
bash scripts/launch_formal.sh
tmux attach -t aic_dino_m2f_barren_v2
```

The formal run first re-evaluates the initialization checkpoint on Fold0, seeds
the V2 best checkpoint at epoch 34, and then trains epochs 35-44.
