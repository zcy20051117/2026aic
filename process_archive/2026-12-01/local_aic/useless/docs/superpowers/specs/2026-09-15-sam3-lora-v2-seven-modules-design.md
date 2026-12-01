# SAM3 LoRA v2 Seven-Module Design

## Goal

Build an isolated SAM3 LoRA v2 experiment under `/root/autodl-tmp/aic/code2/lora_v2` that freezes the entire vision backbone and every original SAM3 parameter, adds adapters only to the seven required non-backbone module groups, and blocks formal training unless all stated gates pass.

## Boundaries

The V2 workspace is the sole write target. LoRA v1, Full-FT, model source and checkpoint, data, splits, Test1, and official SAM3 source are read-only. V2 retains the prior 1008 deterministic preprocessing, fixed eight prompts, direct semantic-query adapter, Ignore masking, loss, Fold0 evaluator, split, and no-random-augmentation protocol.

## Architecture

`model_introspection.py` will classify every non-backbone `nn.Linear` and `nn.Conv2d` into one of: Vision Neck, Text Encoder, Fusion Encoder, Transformer Decoder, Pixel Decoder, Semantic Head, Presence Head, or Other. The report is generated from the live model module tree rather than hand-written suffix assumptions.

`adapters.py` supplies zero-delta `LinearLoRA` and eligible standard (`groups == 1`) `ConvLoRA` wrappers. Effective rank is `min(8, input_dimension, output_dimension)` and alpha is `2 * rank`, preserving scaling 2. Base weights, biases, LayerNorms, embeddings, and every original parameter remain frozen. An injection gate requires at least one active adapter in each required group.

`frozen_backbone.py` locks the live vision backbone to eval mode after every `model.train()` call, executes its boundary with `torch.no_grad()`, and recursively detaches the output structure without changing shapes, keys, dtype, or device. A real-model equivalence test compares standard frozen forwarding with the no-grad path on eight fixed images, including final semantic scores and argmax maps.

The existing adapter/loss/evaluator logic is copied into V2-owned modules with provenance comments; V2 does not import the V1 Python package. The official SAM3 source remains untouched.

## Feature Cache

The cache boundary is the frozen backbone output before Vision Neck. A schema/size estimator inventories the full nested output from one image in BF16/FP16 and projects split storage. Cache construction is permitted only if the result leaves at least 15 GiB on `/root/autodl-tmp`, its fingerprint matches checkpoint/code/preprocessing/split/schema, and cached-vs-online equivalence passes on eight images. Otherwise training uses online no-grad backbone features.

## Gates and Outputs

Preflight writes the frozen-backbone report, non-backbone module map, coverage report, parameter census, output equivalence, cache estimate/manifest, gradient census, and adapter-reload report. It hard-fails on any base gradient, vision LoRA target, optimizer/base mismatch, missing required group adapter, failed equivalence, failed reload, or non-finite adapter gradient.

Only after preflight, an actual-update benchmark tests batch/accumulation 4/1, 2/2, and 1/4 for online mode and cache mode where eligible. Each configuration runs five warmup and fifty measured optimizer updates with AdamW, BF16, clipping 0.1, and SAM3 inverse-square-root scheduling. OOM recovery follows Pixel Decoder, Transformer Decoder, Fusion, Text, then Vision Neck checkpointing; backbone checkpointing is forbidden.

The speed gate compares V2 against authenticated V1 logs. If estimated training epoch time is not at least 20% better, formal training is blocked. Overfit32, adapter restore, then formal training use fresh base SAM3 plus fresh V2 adapters. Formal training is capped at 40 epochs with patience 8, delta 1e-4, full Fold0 validation every epoch, adapter-only best weights, and resumable adapter/optimizer/scheduler/RNG last state.

## Testing

Unit tests cover zero-delta equivalence, device/dtype propagation, rank reduction, Conv-LoRA eligibility, nested detach preservation, module classification, base-free optimizer checks, and adapter serialization. Server checks use the live model for seven-group coverage, no-grad numerical equivalence, gradients, caching, and benchmark/Overfit gates.

## Failure Handling

Reports record factual model structure and the exact gate failure. The system may not unfreeze base parameters, substitute a model, alter inputs/prompts/loss/splits, use Test1, or silently omit a required group to force progress.
