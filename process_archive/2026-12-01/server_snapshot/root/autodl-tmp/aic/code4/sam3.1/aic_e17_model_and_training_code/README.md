# AIC E17 Model and Training Code

This package contains the SAM3.1 E17 Pseudo Aggressive model associated with
the prior Test2 online submission near 0.70, plus the code and settings used
to train and submit it.

## Included

- `artifacts/checkpoint_best.pt`: E17 adapter weights, SHA256
  `e06273648442235ff82c7b86ef0bb3c77bae04d44c53f34f05610fbf79b759b7`.
- `artifacts/sam31_e17_test2_submission.zip`: historical Test2 submission,
  1300 single-channel `1024x1024` masks, SHA256
  `199f49000200b7dde5abe6df8ab14342877f06073cff548f1ca3b23d191ee152`.
- `code/`: original training launcher, submission launcher, trainer,
  inference entry point, and all direct local Python dependencies.
- `configs/`: exact prompt set, held-out split used as E17 train/validation
  input, and the Test1 pseudo-label manifest.
- `metadata/`: resolved arguments, metrics, full training log, and submission
  provenance.

## External Inputs Required for a Training Rerun

This package intentionally excludes large shared inputs:

- SAM3.1 base checkpoint:
  `model/sam3.1/sam3.1_multiplex.pt`
  (`0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6`).
- E09 initialization checkpoint:
  `outputs/aic_sam31_optimization/e09_output_bias_calibration/checkpoint_calibrated.pt`
  (`63ac591c6a79ea7243b97d06e7145029ce806de4d68f5c427b9aa8c3787df765`).
- Official AIC image and mask files under `data/aic/train/`.
- Test1 images and the pseudo masks referenced by
  `configs/train_manifest.jsonl`.
- `third_party/sam3-main/` source checkout and a compatible PyTorch/CUDA
  environment.

Run `code/run_sam31_e17_pseudo_aggressive.sh` from the repository root after
restoring these inputs. The historical E17 run intentionally used
`splits/v1/val.txt` as both training and validation supervision; its local
`mIoU=0.8019299236558193` is therefore a fitted metric, not a generalization
estimate.
