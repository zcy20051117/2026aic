# Training Set Memorization v1

Independent copy of the existing DINOv3 ViT-L/16 + spatial adapter + Mask2Former pipeline.
All 3,594 original 1024×1024 RGB images train against masks from test3_submission.zip.
These are mixed/pseudo labels, not a new independently annotated dataset.

## Data and metrics

- No held-out validation set. No random augmentation, crops or resizing.
- Deterministic image-to-tensor conversion and original model normalization only.
- Official IDs 1–8 are Background, Building, Road, Water, Barren, Vegetation, Agricultural, Vehicle.
- Official 0 maps to internal 255 and is ignored by loss and metrics.
- All eight class metrics are recorded. A class with zero union is null and excluded from mIoU.
- Epochs 13 and 16 evaluate the same fixed 300 training images; epochs 19 and 20 the same fixed 1,797. No other epoch validation.
- best.pth is selected by the highest scheduled **training-subset** mIoU across these evaluations. Its epoch, subset and size are recorded. Because subsets differ in size, this does not establish full-training-set performance.
- Final inference separately reloads best.pth and scores all 3,594 training images, saving all masks and four-panel visualizations.

## Training

Configuration: configs/memorization.yaml. Full model parameters train, including backbone. All Dropout, stochastic depth, RoPE jitter, EMA, label smoothing and weight decay are disabled.
The tested Mask2Former Hungarian matching + classification CE + sampled binary mask CE + Dice (including auxiliary decoder losses) is retained.
Initial backbone uses its original pretrained file; all 496 downstream tensors load strictly from the specified dino25_loveda15_w11/last.pt. Complete new checkpoints include the newly trained backbone.

Defaults: batch 1, accumulation 8 (last incomplete window correctly weighted), AdamW, backbone LR 1e-5, adapter/decoder LR 1e-4, cosine decay to 10%, BF16, gradient clip 1. Backbone block recomputation saves activation memory. BatchNorm uses standard training running-stat updates, which are saved and used in eval; affine parameters train. All new parameters and paths are centralized in configuration.

Each epoch records loss components, learning rates, image count, duration and peak memory. Full model, optimizer, scheduler, scaler, RNG, history and configuration are saved in last.pth. best.pth and epoch 5/10/15/20 snapshots are hard links to immutable saved versions, avoiding duplicate bytes when coincident. weights links to this experiment's exclusive personal data-drive directory. No old experiments or raw input data are overwritten.

## Commands

Use the existing code2 environment and run from this experiment directory:

```bash
source /root/autodl-tmp/aic/code2/env.sh
cd /root/autodl-tmp/aic/code3/v3/train_memorization_v1
export PYTHONPATH="$PWD:$PYTHONPATH"
python check_invariants.py
python smoke.py
bash run_pipeline.sh
# Resume from the last fully completed epoch:
bash run_pipeline.sh --resume weights/last.pth
# Standalone full-training-set inference:
python infer.py --checkpoint weights/best.pth
```

Run smoke only before starting the real experiment. It trains 3 full-resolution images with accumulation 2, verifies a partial window, gradients at the first and last backbone blocks, actual backbone weight updates, BatchNorm states, full checkpoint optimizer roundtrip, ignore-only loss and bit-identical checkpoint prediction roundtrip. Its disposable checkpoint is removed after successful verification; results and predictions remain in reports/smoke_test.json and smoke/.

The pipeline runs exactly 20 epochs, performs full inference and generates reports/experiment_report.html with loss and matched-subset class IoU changes. It then exits; no extra epochs or automatic strategy changes are scheduled. Failure requires inspection rather than silent strategy adjustment. Current status is in reports/status.json and logs/pipeline.log.
