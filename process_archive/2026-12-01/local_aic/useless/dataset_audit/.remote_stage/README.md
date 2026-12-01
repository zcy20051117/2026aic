# YOLO26l-sem Baseline v1

Clean semantic-segmentation baseline for the AIC low-altitude UAV competition. It uses the frozen split v1: Fold0 is validation (1399 images), Folds1-4 are training (5597 images). Test1 is never used for training or checkpoint selection.

## Environment

```bash
cd /root/autodl-tmp/aic/code
source env.sh
```

All environments, caches, models, logs and outputs live below `/root/autodl-tmp/aic/code`. The official images and masks remain read-only.

## Labels

Official IDs are `0 Ignore, 1 Background, 2 Building, 3 Road, 4 Water, 5 Barren, 6 Vegetation, 7 Agricultural, 8 Vehicle`. Training maps official 0 to 255 and official 1-8 to YOLO 0-7 through dataset YAML `label_mapping`. Ignore 255 is excluded by CrossEntropyLoss and SemanticMetrics.

Ultralytics 8.4.143 was source-audited: `SemanticMetrics.fitness` returns mIoU. Its stock semantic loss is CE + Dice, so this project deliberately uses `CEOnlySemanticLoss`: main CE plus the architecture's optional 0.4 auxiliary CE, with no Dice term and no site-packages modification.

## Commands

```bash
python scripts/check_environment.py
python scripts/prepare_split_view.py
python scripts/download_model.py
python train/smoke_test.py
python train/overfit32.py
python scripts/probe_batch.py
python train/train_yolo26l_sem.py
python train/train_yolo26l_sem.py --resume
python train/evaluate_val.py --crosscheck-saved
python train/evaluate_val.py
python inference/infer_test1.py
python inference/validate_submission.py
```

Formal training is launched inside tmux session `aic_yolo26l_sem_v1`. The fixed output directory is `outputs/train/yolo26l_sem_baseline_v1`; an existing run is rejected unless `--resume` or explicit `--overwrite` is supplied.

## Baseline definition

- YOLO26 Large Semantic Segmentation, official Cityscapes-pretrained `yolo26l-sem.pt`
- 1024×1024, full fine-tuning, seed 42, deterministic mode, AMP
- optimizer auto, maximum 150 epochs, mIoU patience 20
- validation on all 1399 Fold0 images every epoch
- best checkpoint selected only by official eight-class mIoU
- no random augmentation, class weighting, oversampling, focal loss, Dice loss, pseudo labels, TTA or ensemble

After training, `evaluate_val.py` independently evaluates `best.pt` over all Fold0 images. Test1 inference is only run after that check passes.
