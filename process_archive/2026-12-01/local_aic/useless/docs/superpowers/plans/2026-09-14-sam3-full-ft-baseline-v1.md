# SAM3 Full Fine-tuning Baseline v1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the isolated, testable server-side code and CPU preflight artifacts for the prescribed SAM3 AIC full-fine-tuning baseline, without starting GPU work.

**Architecture:** Keep all new server code under `/root/autodl-tmp/aic/code2/baseline_v1`. Implement a direct raster-mask dataset contract, a local wrapper of SAM3 semantic loss with only valid-pixel masking, an AIC evaluator, deterministic transforms, reproducibility/provenance helpers, and a GPU-gated runner. The runner must refuse to train without CUDA and must later execute probe → gradient census → overfit32 → formal training in that order.

**Tech Stack:** Python 3.12-compatible code, PyTorch, PIL/NumPy, pytest, the existing server SAM3 source and `Justin331/sam3` snapshot.

## Global Constraints

- New server-side state is only `/root/autodl-tmp/aic/code2/baseline_v1`.
- Never modify source model, data, split, zero-shot, YOLO, or Test1 directories.
- Fixed eight prompts and ID mapping; GT 0 is Ignore, never Background.
- Input is deterministic 1024→1008; masks and validity masks use nearest interpolation.
- No random augmentation, LoRA, freezing, class weighting, class-aware sampling, pseudo labels, or extra task loss.
- GPU absence must halt before model forward/backward/training.

---

### Task 1: Isolated package and frozen configuration

**Files:**
- Create: `baseline_v1/src/sam3_baseline_v1/constants.py`
- Create: `baseline_v1/configs/baseline_v1.yaml`
- Create: `baseline_v1/scripts/preflight.py`
- Test: `baseline_v1/tests/test_constants.py`

**Interfaces:**
- Produces `PROMPTS`, `OFFICIAL_IDS`, `BaselineConfig`, and a preflight CLI.

- [ ] Write a failing constants/config test for exact prompt ordering, fixed hyperparameters, and forbidden-feature flags.
- [ ] Implement immutable constants and YAML config matching the prompt.
- [ ] Run `pytest tests/test_constants.py -v` and require PASS.
- [ ] Run preflight in static mode to create output configuration/hash/provenance artifacts only.

### Task 2: Direct AIC semantic adapter and deterministic transforms

**Files:**
- Create: `baseline_v1/src/sam3_baseline_v1/data.py`
- Create: `baseline_v1/src/sam3_baseline_v1/transforms.py`
- Test: `baseline_v1/tests/test_data.py`

**Interfaces:**
- `AICSemanticSample`, `build_eight_targets(gt)`, `resize_semantic_sample(sample, size=1008)`, `validate_sample(sample)`.

- [ ] Write failing tests for 8 retained queries, absent class zero masks, exact valid-pixel reconstruction, all-ignore behavior, RGB/GT checks, and nearest resizing.
- [ ] Implement direct raster adapter with no instances/boxes/RLE and deterministic resize/normalization helpers.
- [ ] Run data tests and static manifest inspection; do not load SAM3 weights.

### Task 3: Masked official-semantic-loss equivalent wrapper

**Files:**
- Create: `baseline_v1/src/sam3_baseline_v1/loss.py`
- Test: `baseline_v1/tests/test_loss.py`

**Interfaces:**
- `MaskedSemanticCriterion(outputs, targets, valid_pixel_masks) -> loss dictionary`, with BCE/focal choice, Dice, presence behavior, and skipped all-ignore samples.

- [ ] Write the four mandatory failing tests: Ignore prediction invariance, valid prediction sensitivity, absent query behavior, all-ignore finite/zero-supervision behavior.
- [ ] Implement only valid-mask reductions around official semantic BCE/focal, Dice and presence semantics; no class-specific term.
- [ ] Run loss tests and serialise the loss contract.

### Task 4: AIC evaluator and artifact writers

**Files:**
- Create: `baseline_v1/src/sam3_baseline_v1/evaluator.py`
- Create: `baseline_v1/src/sam3_baseline_v1/artifacts.py`
- Test: `baseline_v1/tests/test_evaluator.py`

**Interfaces:**
- `AICMetricsAccumulator.update(pred_ids, gt_ids)`, `summary()`, `write_metrics(output_dir)`.

- [ ] Write failing tests for Ignore exclusion, 1–8 ID enforcement, 8×8 confusion and mIoU.
- [ ] Implement continuous-score resize then argmax helper, metrics accumulator, CSV/JSON outputs.
- [ ] Run evaluator tests.

### Task 5: GPU-gated model runner and future training pipeline

**Files:**
- Create: `baseline_v1/src/sam3_baseline_v1/runtime.py`
- Create: `baseline_v1/src/sam3_baseline_v1/train.py`
- Create: `baseline_v1/scripts/run_baseline.py`
- Test: `baseline_v1/tests/test_runtime.py`

**Interfaces:**
- `require_cuda_bf16()`, `verify_checkpoint_sha()`, `run_gpu_preflight()`, `run_training()`.

- [ ] Write a failing CPU test establishing that no-CUDA runs stop before model construction/training.
- [ ] Implement GPU gate and a structured phase runner. GPU-only phases are batch probe, gradient census, overfit32, runtime gate, then formal training.
- [ ] Run CPU tests; invoke `run_baseline.py --phase preflight` only. It must emit `GPU NOT AVAILABLE` and not train.

### Task 6: Server deployment, static preflight, and handoff

**Files:**
- Create under `baseline_v1/outputs/sam3_full_ft_baseline_v1/`: README, resolved config, prompt/loss/split/provenance/hash artifacts, preflight reports.

- [ ] Copy only the newly authored package/config/tests/scripts to the isolated server directory.
- [ ] Run unit tests using a compatible server Python if available; otherwise record the exact environment blocker without installing outside baseline_v1.
- [ ] Run static preflight: source comparison, split validation, checkpoint SHA provenance, data adapter sample report, no-GPU gate.
- [ ] Verify all writes are inside baseline_v1 and provide the user the GPU gate status.

## Plan self-review

- Coverage: Tasks 1–4 implement the required code/contracts/tests; Task 5 encodes the required gated GPU sequence; Task 6 handles containment and artifacts. Full training is explicitly deferred until CUDA is present.
- No placeholders: all created units, interfaces, paths, checks and phase order are explicit.
- Consistency: the single source of truth is `constants.py` and all data/loss/evaluator interfaces retain eight queries and the valid-pixel mask.
