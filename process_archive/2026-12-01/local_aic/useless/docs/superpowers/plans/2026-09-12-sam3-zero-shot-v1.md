# SAM3 Zero-shot v1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce a reproducible strict-zero-shot SAM3 Fold0 baseline from the sole allowed Hugging Face source and a verified full evaluation artifact.

**Architecture:** Treat the downloaded `Justin331/sam3` snapshot as the authority for all model calls.  A small code2-only adapter owns model/API inspection, prompt-to-score conversion, frozen configuration checks, and resume safety; it delegates official metrics to the established frozen YOLO evaluator.  The full job streams one prediction at a time, records atomic progress, and stores only bounded score-map samples.

**Tech Stack:** Python 3, PyTorch/CUDA already installed on AutoDL, Hugging Face Hub, the downloaded snapshot's own processor/model code, NumPy/Pillow/OpenCV, and the frozen AIC evaluator.

## Global Constraints

- Sole model source: `Justin331/sam3`, requested revision `main`; record resolved commit and local file hashes.
- Fold0 only: exactly 1,399 names from `/root/autodl-tmp/aic/splits/v1/val.txt`; Test1 must not be inferred or submitted.
- No training, fine-tuning, backward pass, optimizer, TTA, pseudo-labels, external data, or GT-driven prompt/fusion/threshold choice.
- Prompts and mapping are fixed: internal 0..7 maps directly to official ID 1..8.
- Reuse `code/common/metrics.py`; GT zero is excluded, and final predictions are uint8 one-channel 1024x1024 IDs 1..8.
- Never alter `/root/autodl-tmp/aic/code`, `train`, `test_1`, or `splits/v1`.

---

### Task 1: Establish the snapshot and inspect its API

**Files:**
- Create: `/root/autodl-tmp/aic/code2/models/sam3_justin331_main/MODEL_INFO.json`
- Create: `/root/autodl-tmp/aic/code2/zero/inspect_sam3_api.py`
- Create: `/root/autodl-tmp/aic/code2/zero/outputs/sam3_zero_v1/logs/api_inspection.json`
- Test: `/root/autodl-tmp/aic/code2/zero/tests/test_api_inspection.py`

**Interfaces:**
- Consumes: locally downloaded `Justin331/sam3` snapshot and a fixed Fold0 image.
- Produces: `InspectionResult` JSON containing local loading recipe, processor settings, output structures, score semantics, feature reuse capability, and an accept/block decision.

- [ ] Write a test that supplies synthetic nested API outputs and asserts the inspector serializes tensor shape, dtype, numeric range, and score-semantic evidence without reading GT.
- [ ] Run the test and confirm it fails because `inspect_sam3_api.py` is absent.
- [ ] Download the complete snapshot through Hugging Face's official API into the required model directory, resolve `main` to a commit, hash its important files, and write `MODEL_INFO.json`.
- [ ] Implement the inspector against the actual local snapshot only (`local_files_only=True`) and run it on one Fold0 RGB image; keep a structured log of imports, model construction, processor pre/post-processing, prompt calls, and any official score aggregation found in snapshot code.
- [ ] Run the test and the real inspector.  Continue only if the output provides a deterministic, GT-independent comparable 8-prompt score path; otherwise save the blocker and stop.

### Task 2: Freeze protocol and build testable streaming primitives

**Files:**
- Create: `/root/autodl-tmp/aic/code2/zero/configs/sam3_zero_v1_prompts.yaml`
- Create: `/root/autodl-tmp/aic/code2/zero/configs/sam3_zero_v1.yaml`
- Create: `/root/autodl-tmp/aic/code2/zero/metrics_adapter.py`
- Create: `/root/autodl-tmp/aic/code2/zero/evaluate_sam3_zero.py`
- Test: `/root/autodl-tmp/aic/code2/zero/tests/test_protocol.py`

**Interfaces:**
- Consumes: a validated inspector recipe, split files, source RGB/mask pairs, and frozen YAML configs.
- Produces: `ProtocolIdentity`, `fuse_scores(scores)`, `validate_prediction(prediction)`, and an evaluator-compatible confusion contribution.

- [ ] Write failing tests that assert prompt order is exact; eight `H x W` comparable maps fuse by `argmax` with lower internal-index ties; output IDs are exactly 1..8; GT=0 does not contribute to the confusion matrix; and changed prompt/model/split hashes reject resume.
- [ ] Run the tests and confirm they fail because the protocol and adapter files do not exist.
- [ ] Implement the smallest code2-only protocol: fixed YAML serialization, SHA-256 identity, dynamic import of the frozen evaluator, atomic JSON progress writing, validated local-model loader, and actual-API score extraction discovered in Task 1.
- [ ] Run the protocol tests and a one-image offline inference.  Confirm a 1024x1024 uint8 prediction and evaluator reconciliation; do not use the metric to modify behavior.

### Task 3: Run and evaluate deterministic 16-image smoke test

**Files:**
- Create: `/root/autodl-tmp/aic/code2/zero/smoke_test_sam3.py`
- Create: `/root/autodl-tmp/aic/code2/zero/outputs/sam3_zero_v1/smoke/`
- Test: `/root/autodl-tmp/aic/code2/zero/tests/test_smoke_selection.py`

**Interfaces:**
- Consumes: frozen Task 2 protocol and sorted Fold0 list.
- Produces: the 16 deterministic names, runtime/resource evidence, score-map samples, local metrics, and a full-run feasibility decision.

- [ ] Write a failing test that asserts the deterministic sample selector returns the same 16 distinct ordered Fold0 names and never accepts a Test1 path.
- [ ] Run the test and confirm it fails because smoke selection is absent.
- [ ] Implement smoke execution using the identical `evaluate_sam3_zero.py` inference path, saving float16 sampled maps with class order/shape/range metadata and recording image-level timing, peak VRAM, output size, and local official-style metrics.
- [ ] Run the test and the smoke script.  Evaluate feasibility solely from correct protocol invariants, score comparability, available disk, and hardware stability; record estimated 1,399-image time and full-score-map storage.

### Task 4: Freeze, execute and validate Fold0 formal run

**Files:**
- Create: `/root/autodl-tmp/aic/code2/zero/outputs/sam3_zero_v1/` formal artifacts
- Test: `/root/autodl-tmp/aic/code2/zero/tests/test_formal_artifacts.py`

**Interfaces:**
- Consumes: smoke-approved frozen identity and the entire Fold0 list.
- Produces: predictions, progress/resume state, all required metrics, visualizations, provenance, runtime statistics, and human-readable report.

- [ ] Write failing tests for prediction completeness, PNG shape/dtype/range, `processed_images == 1399`, `failed_images == 0`, finite eight-class metrics, and resume refusal if any frozen identity field differs.
- [ ] Run the tests and confirm they fail before the formal artifacts exist.
- [ ] Print the required configuration freeze record, run the full job with atomic per-image progress, save only final predictions plus smoke and deterministic visualization score maps, and call the unchanged evaluator for the aggregate confusion matrix.
- [ ] Generate per-image metrics with absent classes as NaN, a labelled true-row/predicted-column confusion plot, deterministic original/GT/prediction/overlay visualizations, and the live YOLO baseline comparison.
- [ ] Run the artifact tests and independent evaluator recomputation.  Verify SHA identity, output count, dimensions, IDs, ignored pixels, confusion-total reconciliation, finite metrics, and safety audit before reporting completion.

## Review notes

The API inspection is deliberately a hard gate: the prompt forbids guessing the SAM3 interface or using GT calibration.  Every later task depends on the actual local snapshot recipe, while the external semantic protocol remains fixed and testable.  No plan item writes to frozen dataset/split/YOLO paths.
