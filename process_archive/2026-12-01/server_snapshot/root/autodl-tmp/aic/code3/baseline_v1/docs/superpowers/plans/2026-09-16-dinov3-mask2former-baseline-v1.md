# DINOv3 Mask2Former Baseline v1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and launch a reproducible supervised AIC segmentation baseline with a fully frozen DINOv3 ViT-L/16 backbone and a randomly initialized, fully trainable multi-scale adapter plus 256-dimensional Mask2Former downstream stack.

**Architecture:** Keep the server's DINOv3 checkpoint and official source read-only. A project-local wrapper obtains blocks `[4, 11, 17, 23]` under `torch.no_grad()`, a trainable DINO adapter produces stride `[4, 8, 16, 32]` features, and a corrected project-local Mask2Former pixel/transformer decoder predicts 100 query masks over eight AIC classes plus no-object. A valid-pixel-aware Hungarian matcher and criterion supervise query class, mask BCE, and Dice losses; validation composes semantic logits with the fixed protocol and accumulates one global int64 confusion matrix.

**Tech Stack:** Python 3.12, PyTorch 2.8, CUDA 12.8 when enabled, scipy, numpy, Pillow, PyYAML, pandas, tqdm, pytest, official DINOv3 source and license.

## Global Constraints

- All remote writes remain below `/root/autodl-tmp/aic/code3/baseline_v1`; all source datasets, splits, weights, official repositories, Test1, YOLO, zero-shot, and other experiments remain read-only.
- Input is always RGB `1024x1024`; no crop, resize, TTA, image augmentation, extra data, pseudo-labels, ensemble, LoRA, or DINO/DINO.txt training.
- Official `0` maps to internal `255`; official `1..8` maps to internal `0..7`; Background is a scored class and no-object is query-only.
- Train uses exactly 5597 Fold1-4 images; validation uses exactly 1399 Fold0 images every epoch; best uses unrounded global eight-class mIoU and patience is 20.
- Backbone remains `requires_grad=False`, `eval()`, absent from optimizer groups, and runs under `torch.no_grad()`; all new adapter/M2F parameters are trained.
- Training and validation loops expose live `tqdm` bars with sample counts, losses, mIoU, throughput, LR, and peak memory; log lines flush immediately.
- GPU smoke, overfit, batch probe, and formal training must wait for CUDA availability and must not compete with another GPU process.

---

### Task 1: Evidence, environment, and immutable-input manifest

**Files:**
- Create: `docs/requirements_verified.md`
- Create: `docs/implementation_audit.md`
- Create: `environment/environment.txt`
- Create: `requirements.txt`
- Create: `requirements-lock.txt`
- Create: `env.sh`
- Create: `artifacts/input_manifest.json`
- Create: `tests/test_manifest.py`

**Interfaces:**
- Produces: immutable path/hash/count manifest consumed by preflight, checkpoint save/load, and resume validation.

- [ ] Write a failing manifest test that requires the known split SHA, 5597/1399 counts, model identity, exact checkpoint files, and all protected roots.
- [ ] Run `pytest -q tests/test_manifest.py` and verify failure because the manifest loader does not exist.
- [ ] Implement focused manifest/hash utilities and generate evidence documents from local PDF pages 2-5, `Label.txt`, frozen split files, verified evaluator records, model configs, and the eight exact-match official source hashes.
- [ ] Record Python/Torch/CUDA/import paths, disk/CPU/RAM/GPU visibility and installed dependency versions without printing secrets or full environment variables.
- [ ] Run the test and preflight in CPU mode; verify protected resources are readable and project outputs resolve under `baseline_v1` only.
- [ ] Commit the evidence and environment task.

### Task 2: Dataset mapping, targets, and deterministic loading

**Files:**
- Create: `aic_dino_m2f/data/constants.py`
- Create: `aic_dino_m2f/data/dataset.py`
- Create: `aic_dino_m2f/data/targets.py`
- Create: `aic_dino_m2f/data/transforms.py`
- Create: `tests/test_labels_targets.py`
- Create: `tests/test_dataset_split.py`

**Interfaces:**
- Produces: `map_official_to_internal(mask)`, `map_internal_to_official(mask)`, `semantic_to_m2f_target(mask)`, and `AICSegmentationDataset` returning image, internal mask, valid mask, filename, and query target.

- [ ] Write failing tests for 0/1..8 mapping, reverse mapping, Background target presence, missing classes, one-class masks, all-Ignore masks, uint8 underflow prevention, and fixed split coverage/disjointness.
- [ ] Run focused tests and verify expected missing-symbol failures.
- [ ] Implement explicit lookup-based mapping, original-resolution target creation, deterministic RGB ImageNet normalization without resize, and frozen-list loading.
- [ ] Add DataLoader worker seeding and ensure `drop_last=False`; unit-test a final short batch.
- [ ] Run the data tests and a CPU sample audit with a `tqdm` progress bar.
- [ ] Commit the data task.

### Task 3: Metrics and fixed semantic post-processing

**Files:**
- Create: `aic_dino_m2f/metrics/confusion.py`
- Create: `aic_dino_m2f/models/postprocess.py`
- Create: `tests/test_metrics.py`
- Create: `tests/test_postprocess.py`

**Interfaces:**
- Produces: `ConfusionMatrix8`, `semantic_scores(pred_logits, pred_masks, output_size, query_chunk)`, and official-ID prediction conversion.

- [ ] Write failing tests for row-GT/column-prediction counts, FP from absent-image classes, global-not-per-image mIoU, int64 totals, batch-split invariance, no-object removal after nine-way softmax, Background retention, logits-resize-before-sigmoid, and chunk/non-chunk equivalence.
- [ ] Run tests and verify expected failures.
- [ ] Implement FP32 semantic composition and global float64 metrics without GT-guided prediction changes.
- [ ] Run focused tests and commit.

### Task 4: Valid-pixel-aware point sampling, matcher, and criterion

**Files:**
- Create: `aic_dino_m2f/losses/point_sampling.py`
- Create: `aic_dino_m2f/losses/matcher.py`
- Create: `aic_dino_m2f/losses/criterion.py`
- Create: `tests/test_point_sampling.py`
- Create: `tests/test_matcher_criterion.py`

**Interfaces:**
- Produces: valid-only shared point sets, `HungarianMatcher`, and `SetCriterion` returning raw and weighted CE/BCE/Dice plus auxiliary losses.

- [ ] Write failing tests that sampled points never enter Ignore; altered Ignore placeholders/predictions do not change matching or mask losses; all-Ignore images skip all supervision; no-object weight is 0.1; auxiliary outputs receive identical filtering; losses remain finite with few valid pixels.
- [ ] Verify RED failures.
- [ ] Implement FP32 class/mask/Dice costs with scipy assignment and standard 12544-point oversample/uncertainty sampling constrained to valid pixels.
- [ ] Implement matched losses and deep supervision without double weighting.
- [ ] Run focused tests, then all CPU tests, and commit.

### Task 5: Frozen DINO wrapper and trainable multi-scale adapter

**Files:**
- Create: `aic_dino_m2f/models/backbone.py`
- Create: `aic_dino_m2f/models/adapter.py`
- Create: `aic_dino_m2f/models/deformable_attention.py`
- Create: `tests/test_backbone_freeze.py`
- Create: `tests/test_adapter_shapes.py`

**Interfaces:**
- Produces: frozen block features `[4,11,17,23]`, adapter feature dictionary with channels 1024 and strides `[4,8,16,32]`, and a deformable-attention backend supporting autograd.

- [ ] Write failing fake-backbone tests for forced eval after parent `.train()`, no backbone optimizer/gradients, no accidental whole-model initialization, register-token handling, and exact adapter shapes on a reduced synthetic grid.
- [ ] Write a failing small-tensor forward/gradient comparison between the project autograd path and the official mathematical core.
- [ ] Implement the wrapper and project-local adapter based on the hash-pinned official files; convert SyncBN to semantically equivalent single-GPU BatchNorm2d only if required and record it.
- [ ] Implement a pure-PyTorch differentiable fallback that does not enter the official custom Function whose backward requires the CUDA extension.
- [ ] Run CPU shape/gradient tests and commit.

### Task 6: Corrected 256-dimensional Mask2Former and combined model

**Files:**
- Create: `aic_dino_m2f/models/pixel_decoder.py`
- Create: `aic_dino_m2f/models/transformer_decoder.py`
- Create: `aic_dino_m2f/models/mask2former.py`
- Create: `aic_dino_m2f/models/model.py`
- Create: `tests/test_m2f_shapes.py`
- Create: `tests/test_trainability.py`

**Interfaces:**
- Produces: combined model outputs `pred_logits [B,100,9]`, `pred_masks [B,100,H/4,W/4]`, and nine auxiliary predictions for the initial prediction plus nine actual decoder layers.

- [ ] Write failing tests for stride metadata, three encoder levels (8/16/32), stride-4 FPN fusion, hidden/mask/conv dim 256, six pixel-encoder layers, nine actual query-decoder layers, 100 queries, and auxiliary output count.
- [ ] Verify RED failures.
- [ ] Vendor only the necessary hash-pinned official modules/license and correct hard-coded 2048 dimensions, feature slicing, stride metadata, and iterable bugs within project-local files.
- [ ] Build the combined model without calling generic initialization over the loaded backbone.
- [ ] Generate initial downstream state and trainability audit only after exact server instantiation; run tests and commit.

### Task 7: Optimizer, scheduler, accumulation, checkpoint, and resume

**Files:**
- Create: `aic_dino_m2f/engine/optim.py`
- Create: `aic_dino_m2f/engine/checkpoint.py`
- Create: `aic_dino_m2f/engine/state.py`
- Create: `tests/test_optim_accumulation.py`
- Create: `tests/test_checkpoint_resume.py`

**Interfaces:**
- Produces: disjoint AdamW groups, step-based warmup/poly scheduler, partial-window-safe accumulation controller, atomic best/last checkpoints, and strict resume compatibility validation.

- [ ] Write failing tests for one-and-only-one trainable parameter membership, zero decay for bias/norm/embeddings, exact tail-window normalization/step, unrounded strict-best behavior, patience equality behavior, buffer-preserving round trip, and interrupted/continuous next-step equivalence.
- [ ] Verify RED failures.
- [ ] Implement optimizer/scheduler/state capture including Python/NumPy/Torch/CUDA/DataLoader RNG and metadata hashes; checkpoint via same-directory temp plus atomic replace.
- [ ] Run tests and commit.

### Task 8: Training, validation, evaluation, prediction, and format CLIs

**Files:**
- Create: `aic_dino_m2f/engine/train_epoch.py`
- Create: `aic_dino_m2f/engine/validate.py`
- Create: `aic_dino_m2f/train.py`
- Create: `aic_dino_m2f/evaluate.py`
- Create: `aic_dino_m2f/predict.py`
- Create: `scripts/validate_prediction_format.py`
- Create: `tests/test_cli_safety.py`

**Interfaces:**
- Produces: safe non-overwriting train CLI, independent best-checkpoint Fold0 evaluation, GT-independent image prediction, and format validation.

- [ ] Write failing CLI tests for output-root containment, formal-run overwrite refusal, explicit resume, Fold0-only evaluation, GT-independent prediction, and PNG mode/size/ID/name validation.
- [ ] Implement live `tqdm` train/validation/test bars with immediate flushing and postfixes for loss/mIoU/LR/throughput/memory; write per-epoch CSV/JSON/confusion outputs once per validation forward.
- [ ] Implement invalid-validation hard failure, best/last updates, patience 20, and final best reload/evaluation tolerance check.
- [ ] Run all CPU tests and commit.

### Task 9: Configuration, audit artifacts, and operator scripts

**Files:**
- Create: `configs/baseline_v1.yaml`
- Create: `scripts/preflight.py`
- Create: `scripts/smoke.py`
- Create: `scripts/overfit.py`
- Create: `scripts/batch_probe.py`
- Create: `scripts/launch_formal.sh`
- Create: `README.md`

**Interfaces:**
- Produces: one resolved configuration and bounded stage gates for CPU preflight, CUDA smoke, 8-16-image learning diagnostic, batch probe, and one tmux formal launch.

- [ ] Encode all Prompt hyperparameters exactly and reject structural overrides that would change 1024 input, backbone, train scope, loss, split, or metric.
- [ ] Add `tqdm` to smoke, overfit, probe, training, validation, and evaluation scripts; log stdout/stderr with `pipefail` and real exit status.
- [ ] Document real commands, expected artifacts, resume semantics, log viewing, frozen-weight dependency, and explicit Test1 prohibition.
- [ ] Run CPU preflight and full pytest; commit.

### Task 10: CUDA gates and formal launch

**Files:**
- Create after runs: `artifacts/model_loading_report.json`
- Create after runs: `artifacts/trainability_report.json`
- Create after runs: `artifacts/gradient_report.json`
- Create after runs: `artifacts/smoke_report.json`
- Create after runs: `artifacts/overfit_report.json`
- Create after runs: `artifacts/probe_report.json`
- Create during training: `logs/`, `outputs/dinov3_vitl16_m2f_frozen_baseline_v1/`

**Interfaces:**
- Consumes: completed CPU implementation and a user-enabled CUDA device.
- Produces: verified GPU execution and a single formal tmux run.

- [ ] Wait for the user to enable a GPU; verify no competing process and record CUDA/cuDNN/BF16/nvcc facts.
- [ ] Run exact checkpoint loading and 1024 shape smoke; verify backbone hash/state unchanged.
- [ ] Run true forward/backward/optimizer smoke through adapter deformable attention and M2F in BF16; verify finite losses, gradients, downstream updates, and frozen backbone.
- [ ] Run bounded 8-16-image learning diagnostic from saved initial state and keep its outputs separate.
- [ ] Probe physical batches 1, 2, and 4 across complete accumulation windows plus full validation; choose the largest stable option with approximately 2.5 GiB margin and effective batch near 8.
- [ ] Reset RNG and downstream state, ensure no duplicate tmux session/output, then launch exactly one formal run in `aic_dinov3_m2f_baseline_v1`.
- [ ] Observe at least the first complete 5597-train/1399-val epoch and report only measured metrics/artifacts.

## Plan self-review

- Spec coverage: all Prompt sections 0-23 map to Tasks 1-10; external technical URLs are unnecessary because server source and local exact-hash mirror are available.
- Placeholder scan: no TBD/TODO implementation placeholders; GPU-derived values are explicitly deferred as measured artifacts, not guessed.
- Type consistency: dataset targets feed matcher/criterion; model output names match criterion and postprocess; manifest hashes feed checkpoint/resume; CLIs share one resolved config.
- Scope: one supervised baseline only; no Test1, submission, LoRA, DINO.txt, alternate backbone, data augmentation, or hyperparameter tuning.
