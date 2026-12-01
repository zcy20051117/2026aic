# DINOv3 ViT-L/16 + UPerNet baseline_v2

This is an independent experiment. It does not load or modify baseline_v1 downstream checkpoints. The original DINOv3 pretrained backbone is frozen; the Adapter and 256-channel four-scale PPM/FPN UPerNet are trained from scratch. Input is ImageNet-normalized 1024×1024 RGB. The UPerNet head emits eight semantic logits at stride 4; validation predictions are bilinearly restored to 1024×1024 before computing IoU.

Data: 5464 cleaned AIC originals, 1024 aligned trainadd variants, 1368 held-out AIC validation images. Each training record appears once per epoch. No LoveDA or pseudo-labels. Original-source weight is 1.0 and trainadd weight is 0.5. The weighted training objective divides by batch size and the fixed global expected mean source weight, so a pure trainadd batch remains half as influential as an equivalent original batch.

Losses on stride-4 semantic logits: class-weighted CE 0.40, foreground binary BCE 0.10, foreground Dice 0.25, multiclass Lovasz 0.15, and foreground boundary Dice 0.05. Official label 0 is ignored. The class order is Background, Building, Road, Water, Barren, Vegetation, Agricultural, Vehicle.

The light augmentation uses horizontal/vertical flips, 90-degree rotation, ColorJitter, scale 0.90–1.25 with synchronized crop/pad, and a 35% focused crop around official Barren/Vehicle labels where present. No domain blur is added.

From the server:

```bash
cd /root/autodl-tmp/aic/code3/baseline_v2
bash scripts/launch_formal.sh
tmux attach -t aic_dino_upernet_v2
```

The launcher writes a timestamped log under `logs/`. Epoch metrics go to `outputs/dinov3_vitl16_upernet_aic_trainadd/epoch_metrics.csv`; `best.pth` and resumable `last.pth` are under its `checkpoints/` directory. A new run refuses to overwrite an existing output directory; explicit resume uses `python -m aic_dino_upernet.train --config configs/baseline_v2.yaml --resume outputs/dinov3_vitl16_upernet_aic_trainadd/checkpoints/last.pth` after sourcing `env.sh`.

`python scripts/smoke.py --batch 3` performs data/unit checks and real train/validation GPU steps without creating a formal output directory.
