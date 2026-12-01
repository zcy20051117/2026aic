# Sa2VA-Qwen3-VL-4B-SAM3 Baseline V1 Design

## Objective and Scope

Build a clean, reproducible Sa2VA-Qwen3-VL-4B-SAM3 adaptation for the AIC low-altitude UAV semantic-segmentation dataset. The implementation will complete the required zero-shot, dataset-sanity, loss/gradient, and tiny-overfit gates. It will not automatically launch the full 5597-image, eight-epoch run; instead it will provide verified launch and resume commands for the user.

The only writable server project path is `/root/autodl-tmp/aic/code2/sa2va_qwen3vl4b_sam3_v1`. The directories `train`, `test_1`, `splits`, `code`, and `backups` remain read-only. Test1 is not read or used during this phase.

## Selected Approach

Use the official ByteDance Sa2VA repository at a recorded commit and the public `ByteDance/Sa2VA-Qwen3-VL-4B-SAM3` checkpoint at a recorded Hugging Face revision. Preserve the official Qwen3-VL, `[SEG]`, `text_hidden_fcs`, SAM3 grounding, mask decoder, LoRA, and loss paths. Add only the minimum AIC dataset, valid-mask, metric, validation, checkpoint, and orchestration adaptations.

This is preferred over wrapper-only monkey patching because loss masking and dataset integration need explicit, testable interfaces. A standalone training rewrite is rejected because it would diverge from the official recipe.

## Fixed Inputs and Reproducibility

- Dataset root: `/root/autodl-tmp/aic/train`
- Frozen split root: `/root/autodl-tmp/aic/splits/v1`
- Train list: 5597 images from Folds 1-4
- Validation list: 1399 images from Fold 0
- Split assignment SHA-256: `6ce1613e15800f5d8a9ef4bbe46eb0997fd587376a94699d2cce523343d92f0a`
- Seed: 42
- Prompt version: V1, exactly as supplied in the task prompt
- V1 training uses positive prompts only; absent-class queries are deferred to a separately named V1.1 experiment
- No data augmentation, Test1 use, prompt ensemble, class-specific thresholds, reweighting, oversampling, pseudo-labeling, TTA, EMA, added modules, or redesigned losses

## Project Structure

The project root will contain:

- `Sa2VA/`: pinned official source
- `aic_sa2va/`: focused Python modules for dataset sampling, metrics, loss masking, semantic fusion, checkpointing, and reporting
- `configs/`: resolved AIC and smoke/formal run configurations
- `prompts/prompts_v1.json`: the single prompt source for training and validation
- `scripts/`: environment setup, gate runners, formal launch, resume, and final reporting
- `tests/`: unit and integration tests
- `zero_shot/`, `sanity_check/`, `tiny_overfit/`, `checkpoints/`, `runs/`, `metrics/`, and `reports/`: generated artifacts
- `docs/superpowers/`: approved design and implementation plan
- `README.md`, `PATCH_NOTES.md`, `run_config.json`, and `environment_report.json`

The isolated Python environment and all Hugging Face, Torch, and pip caches remain below this project root. The existing YOLO virtual environment is never modified.

## Data Adapter and Prompt Sampling

`AICSemanticRefSegDataset` reads the original RGB image and single-channel semantic PNG directly. It creates tensors in memory only:

- `binary_target_mask = semantic_gt == target_class_id`
- `valid_mask = semantic_gt != 0`
- the V1 prompt for the selected foreground class
- an official Sa2VA conversation target representing a present class with `[SEG]`, following the official training interface

Each image produces one positive query per epoch. Selection is deterministic from seed 42, filename, epoch, and the set of foreground classes present in that image. Each epoch records the per-class positive counts. V1 does not train absent-class queries, so negative-query counts are recorded as zero. There is no class balancing or special treatment of rare classes. Validation still runs all seven prompts and measures hallucination on absent classes. A future experiment that trains absent queries must be named V1.1 so its causal effect is not mixed into this baseline.

Background ID 1 is a valid negative for every foreground query. Ignore ID 0 is neither positive nor negative and contributes exactly zero to BCE/sigmoid CE, Dice, and evaluation. The `valid_mask` is transformed in lockstep with the semantic target. If the official uncertainty point sampler can exclude invalid pixels without an invasive rewrite, it will do so; otherwise sampled Ignore points receive zero weight so their loss and gradient contribution is exactly zero.

## Model and Optimization

Start from the official Qwen3-VL-4B + SAM3 configuration and report any observed difference from the requested target state. The intended state is:

- frozen Qwen language base with trainable language LoRA
- frozen Qwen vision encoder
- frozen SAM3 main image/grounding encoder
- trainable SAM3 mask decoder
- trainable `text_hidden_fcs` / `[SEG]` bridge

Use LoRA rank 128, alpha 256, dropout 0.05, bias none, and official target-module discovery. Only a measured CUDA OOM permits rank 64. Use explicit BF16, batch size 1, gradient accumulation 8, gradient checkpointing, and FlashAttention2 when supported by the official stack.

Use the official mask BCE/sigmoid CE and Dice implementations and weights unless current official source differs. The only permitted loss change is applying `valid_mask` so Ignore pixels have exactly zero influence. Optimizer settings are AdamW, learning rate `4e-5`, betas `(0.9, 0.999)`, weight decay `0.05`, gradient clipping `1.0`, warmup ratio `0.05`, linear warmup, and cosine decay.

## Validation and Metrics

Validation always runs all seven foreground prompts for every selected validation image and never consults GT class presence to skip inference. It executes with `model.eval()`, `torch.inference_mode()`, `do_sample=False`, and a pinned generation configuration with temperature/top-p sampling disabled.

The inference adapter records whether the official API returns raw logits or probabilities. Raw logits are converted exactly once with sigmoid; values already documented and verified as probabilities are not transformed again. Semantic fusion uses foreground probabilities and one global probability threshold of 0.5:

- if all foreground scores are below 0.5, predict Background ID 1
- otherwise predict the official ID of the maximum foreground score
- never predict Ignore ID 0

The seven prompt probabilities are not treated as a calibrated eight-class softmax. Their argmax is explicitly a fixed Baseline V1 fusion heuristic.

`competition_metric.py` independently builds an 8x8 confusion matrix over official IDs 1-8 after excluding GT ID 0. It reports eight per-class IoUs and mIoU and verifies its valid-pixel count. Diagnostics report seven binary prompt IoUs and per-class absent-query hallucination rates.

## Gates and Short-Run Boundary

Execution order is fixed:

1. Record the Sa2VA-specific environment and dependency state.
2. Read and pin the official Qwen3-VL + SAM3 implementation.
3. Prepare the public pretrained checkpoint and local cache.
4. Run zero-shot evaluation on 32 Fold0 images chosen deterministically with seed 42, all seven prompts, saving predictions, overlays, metrics, timing, and peak VRAM. This is an engineering and capability diagnostic only; its mIoU does not select checkpoints, prompts, thresholds, or the final model.
5. Implement the adapter and valid-mask path through test-driven development.
6. Render at least 16 deterministic training sanity samples.
7. On a positive batch, verify nonzero mask and Dice losses, nonzero gradients for LoRA, `text_hidden_fcs`, and the SAM3 mask decoder, and absent gradients for frozen modules.
8. Run a deterministic positive-only 32-64-image tiny-overfit for three short epochs initially. It may continue for enough short epochs to make a justified PASS/FAIL determination without changing the baseline configuration.
9. After tiny-overfit passes, run a deterministic 32-64-image validation throughput dry-run with all seven prompts. Report observed prompts/second and extrapolated time for `1399 x 7 = 9793` prompt-conditioned segmentations.
10. Stop before full training and provide the exact formal-launch and resume commands.

Tiny-overfit passes only if losses are finite and decrease, binary IoU clearly rises, required trainable gradients are nonzero, frozen gradients remain absent, and no NaN/Inf occurs. Failure blocks the formal-run command from being represented as ready; the root cause and next action are reported instead.

## Testing Strategy

Tests are written and observed failing before production code. They cover:

- deterministic positive-only query selection and zero absent-query training count
- class-ID mapping, Background negatives, and Ignore exclusion
- invariance of mask and Dice losses to changes confined to ignored pixels
- zero gradient contribution from sampled Ignore pixels
- logits-to-probability conversion exactly once
- deterministic generation configuration for validation
- semantic fusion and the guarantee that predictions are IDs 1-8
- confusion-matrix construction, GT Ignore exclusion, per-class IoU, and valid-pixel accounting
- hallucination-rate behavior
- checkpoint contents and resume restoration
- configuration guards against forbidden augmentation and Test1 paths

Small integration tests use only a few read-only training/split samples and do not perform a full dataset audit.

## Checkpoints, Logs, and Recovery

Formal training is configured for at most eight epochs, full 1399-image Fold0 validation after every epoch, and early stopping on official mIoU with patience 2 and minimum delta 0.001. Checkpoints save only trainable weights plus optimizer, scheduler, epoch, best score/epoch, and early-stop state. Both `best` and `last` are restorable with the public base checkpoint.

Logs include `train.log`, `metrics.csv`, `metrics.jsonl`, resolved configuration, environment report, prompt file, patch notes, model/source revisions, parameter counts, target modules, peak VRAM, timing, and SHA-256 hashes.

The checkpoint source is explicitly `ByteDance/Sa2VA-Qwen3-VL-4B-SAM3`. Its immutable Hugging Face revision SHA is resolved and pinned before download; README examples pointing to other organizations are not used as model identifiers.

The provided launch command will run in a named `tmux` session so SSH disconnects do not terminate training. A separate resume command restores the last checkpoint rather than restarting epoch 0.

## Failure Handling

Dependency conflicts, weight mismatches, dtype/shape errors, mask-loss failures, gradient failures, NaN/Inf, and OOM are diagnosed before changing configuration. Fixes are minimal and recorded in `PATCH_NOTES.md`. The model family, image scale, dataset, prompt, and prohibited techniques are not substituted. LoRA rank may change from 128 to 64 only after reproducible OOM evidence.

If active-disk capacity becomes insufficient, execution stops and reports actual usage and estimated demand before any archive-disk decision.

## Acceptance Criteria

The handoff is accepted when:

- all automated tests pass with fresh output
- the required zero-shot artifacts exist
- sanity visualizations exist and their alignment checks pass
- loss and gradient gates pass
- tiny-overfit has a documented PASS or a documented blocking diagnosis
- the validation throughput dry-run reports measured throughput and extrapolated full-Fold0 duration when tiny-overfit passes
- exact formal and resume commands are provided when the gates pass
- required configuration, logs, reports, and revision/SHA metadata exist
- read-only directory fingerprints confirm that `train`, `test_1`, `splits`, `code`, and `backups` were not modified
