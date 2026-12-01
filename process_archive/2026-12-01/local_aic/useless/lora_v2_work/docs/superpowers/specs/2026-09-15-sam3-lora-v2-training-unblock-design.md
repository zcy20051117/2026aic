# SAM3 LoRA v2 Training-Unblock Design

## Objective

Complete the preflight and training pipeline for SAM3 LoRA v2 while preserving the fixed AIC protocol: Fold1-4 training, Fold0 validation, 1008 model input, eight fixed prompts, official IDs 1-8, GT 0 ignored, no random augmentation, and adapter-only AdamW updates. Formal training may start only after every hard gate passes.

## Confirmed interpretation

The semantic mask objective remains the existing focal/BCE plus Dice implementation with valid-pixel masking. The configured `loss_semantic_presence` term is enabled and supervised from the existing decoder output `presence_logit_dec`. Its target is whether a class has at least one positive pixel among valid pixels. This is the approved bridge that makes the Transformer Decoder and Presence Head part of the real present/absent prediction path without adding box targets, pseudo boxes, class weights, or a detector loss.

## Adapter coverage

The live-model scan remains authoritative. Vision Backbone means `backbone.vision_backbone.trunk`; it receives no adapters and remains frozen, eval-locked, no-grad, and detached. Vision Neck remains downstream of the cache boundary and receives Conv-LoRA.

Each selected adapter must execute in the real training forward and receive a gradient tensor. Transformer Decoder candidates that only serve unsupervised detection-box outputs are excluded from v2 adapter selection with an explicit reason in the module map. Attention, cross-attention, FFN, reference/query projections, and the decoder presence path are retained when runtime tracing proves that they contribute to the semantic/presence objective. All seven required major modules must retain at least one active adapter.

The initialization stays `A=random`, `B=zero`, so zero-valued A gradients on the first backward are expected; `grad is None` is not accepted for any selected adapter. No original SAM3 parameter may receive a gradient or enter the optimizer.

## Runtime architecture

A shared runtime module will own model construction, LoRA injection, freezing, the idempotent frozen-backbone patch, batch preparation, loss computation, optimizer creation, scheduler creation, checkpoint serialization, and validation. Gradient census, benchmark, Overfit32, and formal training will call this same runtime path so that preflight results cannot diverge from training behavior.

The frozen-backbone patch stores the original trunk forward once, keeps the trunk in eval mode after every `model.train()`, and refuses repeated wrapper stacking. Cached features, when enabled, are taken exactly between the frozen vision trunk and Vision Neck.

## Presence supervision

For every one of the eight class queries, the target is:

```text
present = any(semantic_target AND valid_pixel_mask)
```

The decoder's final usable `presence_logit_dec` is reshaped to match the eight query targets and fed to the official presence-loss formulation already represented by `loss_semantic_presence`. The loss weight remains 1.0. Images or query entries with no valid pixels are excluded from presence reduction, preventing Ignore pixels from becoming negative evidence.

The implementation asserts exact batch/query alignment and fails closed if the decoder output is missing or has an unexpected shape.

## Preflight gates

The following gates run in order and stop at the first failure:

1. Base checkpoint and official-source provenance, including SHA-256.
2. Train/validation counts, disjointness, and split hashes.
3. Live module scan and seven-group LoRA coverage.
4. Optimizer identity and trainable-parameter census.
5. Eight-image initial-output equivalence.
6. One-batch gradient census: all base gradients absent, every selected adapter gradient non-None, no NaN/Inf, every group active.
7. Adapter save/reload equivalence in a fresh base model.
8. Feature-cache size estimate, fingerprint, and eight-image online/cache equivalence when cache is enabled.
9. Real optimizer-update benchmark for required batch/accumulation combinations.
10. Speed gate: at least 20% train-time improvement over LoRA v1.
11. Fresh-model Overfit32: finite loss and clear fitting improvement.

Disk capacity does not block development; cache eligibility is still recorded from the actual available capacity at execution time.

## Training and validation

Formal training constructs a fresh pretrained model and fresh adapters. It does not inherit v1, full-FT, or Overfit32 weights. Training uses BF16, AdamW adapter-only parameters, LR `1e-4`, weight decay 0, gradient clip 0.1, the official inverse-square-root schedule, maximum 40 epochs, patience 8, and minimum delta `1e-4`.

Every epoch validates all 1,399 Fold0 images. Continuous eight-class score maps are restored to 1024, argmax is converted from internal 0-7 to official 1-8, and GT 0 is excluded. Best/early-stop selection uses only official-style eight-class mIoU.

The best adapter contains adapter state, target metadata, hashes, best epoch and metric, and cache fingerprint when applicable. The resumable last checkpoint additionally contains optimizer, scheduler, step, epoch, and RNG states. Final Fold0 evaluation reloads the best adapter into a fresh base model.

## Tests and evidence

Unit tests cover presence-target masking, decoder-logit shape selection, adapter-target filtering, frozen-backbone patch idempotence, optimizer identity, checkpoint round trips, and cache fingerprints. GPU integration tests cover output equivalence, real gradients, adapter reload, benchmark updates, and Overfit32.

Every gate writes a machine-readable JSON status plus the reports required by the task prompt. A failed command must leave `phase=failed` and a concrete reason; formal training refuses to run unless the consolidated preflight manifest records every required gate as passed.

## Non-goals

This work does not change prompts, split, resolution, augmentation, class weighting, semantic mask loss weights, pretrained model, official SAM3 source, or evaluation policy. It does not introduce pseudo boxes, detector loss, quantization, TensorRT, FP8, or full tuning of any base parameter.
