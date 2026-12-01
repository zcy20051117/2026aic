# SAM3 LoRA v2 Seven-Module Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the isolated frozen-backbone, seven-module LoRA-only SAM3 V2 experiment and its mandatory gates.

**Architecture:** V2 owns all code under `code2/lora_v2`; it discovers live non-backbone modules, injects zero-delta Linear/Conv LoRA by classified group, and uses a frozen eval/no-grad/detached vision-backbone boundary. Reports and gate failures are first-class outputs; formal training is unavailable until real-model preflight, cache, speed, restore, and Overfit32 checks pass.

**Tech Stack:** Python 3.12, PyTorch, supplied SAM3 source/checkpoint, pytest, tqdm, BF16 CUDA, AdamW, official SAM3 scheduler.

## Global Constraints

- All server writes stay in `/root/autodl-tmp/aic/code2/lora_v2`.
- V1, baseline, model source/weights, dataset, splits, Test1, and official SAM3 source are read-only.
- Input remains deterministic 1024→1008; prompts, Ignore handling, loss, splits, and evaluator remain unchanged.
- No base SAM3 parameter may be trainable or in the optimizer.
- Vision backbone has zero LoRA targets and is always eval/no-grad/detached; backbone checkpointing is forbidden.
- Required active adapter groups: Vision Neck, Text Encoder, Fusion Encoder, Transformer Decoder, Pixel Decoder, Semantic Head, Presence Head.
- LoRA rank is 8 capped by dimensions; alpha is twice effective rank; dropout and weight decay are zero.

---

### Task 1: Isolated scaffold and frozen protocol constants

**Files:**
- Create: `lora_v2/configs/lora_v2.yaml`
- Create: `lora_v2/src/sam3_lora_v2/constants.py`
- Create: `lora_v2/src/sam3_lora_v2/__init__.py`
- Create: `lora_v2/tests/test_config.py`

**Interfaces:** Produces immutable constants `PROMPTS`, `INPUT_SIZE`, `RANK`, `ALPHA`, `REQUIRED_GROUPS`, and path configuration consumed by every later module.

- [ ] Write a failing test asserting all eight prompts, input size 1008, rank 8/alpha 16, all seven group labels, no random augmentation, and adapter-only optimizer policy.
- [ ] Run `PYTHONPATH=src python -m pytest tests/test_config.py -v`; expect failure because V2 package is absent.
- [ ] Create constants/configuration with the exact frozen values.
- [ ] Rerun the test; expect PASS.

### Task 2: Generic adapters and nested-feature utility

**Files:**
- Create: `lora_v2/src/sam3_lora_v2/adapters.py`
- Create: `lora_v2/src/sam3_lora_v2/nested.py`
- Create: `lora_v2/tests/test_adapters.py`
- Create: `lora_v2/tests/test_nested.py`

**Interfaces:** `LinearLoRA(base)`, `ConvLoRA(base)`, `effective_rank()`, and `detach_nested(value)`.

- [ ] Write failing tests that require zero-delta output equality, base freezing, inherited device/dtype, rank reduction for 1-output layers, groups!=1 Conv refusal, and recursive detach preserving nested container layout.
- [ ] Run the focused tests; expect failures for absent implementations.
- [ ] Implement linear `B(A(x))` and Conv `B(A(x))` wrappers with B zero initialization and scaling 2; implement non-mutating recursive detach.
- [ ] Rerun focused tests and all V2 tests; expect PASS.

### Task 3: Live-model structure discovery and seven-group classification

**Files:**
- Create: `lora_v2/src/sam3_lora_v2/model_introspection.py`
- Create: `lora_v2/scripts/model_map_v2.py`
- Create: `lora_v2/tests/test_introspection.py`

**Interfaces:** `classify_module(name, module)`, `scan_non_backbone(model)`, and CSV rows matching the required module-map schema.

- [ ] Write failing unit tests with a representative synthetic module tree for all seven group paths and Other.
- [ ] Implement classification from actual top-level live model path ancestry, excluding the discovered vision backbone boundary.
- [ ] Run the real CPU model map; write `outputs/sam3_lora_v2/preflight/non_backbone_module_map.csv` and stop if any group has no eligible candidate.
- [ ] Preserve the map as the authoritative source for injection, never a hard-coded list.

### Task 4: Injection, global freeze, and optimizer audit

**Files:**
- Create: `lora_v2/src/sam3_lora_v2/injection.py`
- Create: `lora_v2/src/sam3_lora_v2/training.py`
- Create: `lora_v2/tests/test_injection.py`
- Create: `lora_v2/tests/test_training.py`

**Interfaces:** `inject_seven_module_lora(model, scan)`, `freeze_base_parameters(model)`, `build_adapter_optimizer(model)`, and coverage/census writers.

- [ ] Write failing tests asserting a required group with zero injection fails, every base parameter is frozen, vision target count is zero, and optimizer parameter IDs equal adapter parameter IDs.
- [ ] Implement scan-driven replacement for Linear and standard Conv only, preserving target metadata/rank details.
- [ ] Generate `lora_coverage.csv`, `trainable_parameter_census.json`, and Markdown census from the real model.
- [ ] Run real injection equivalence before training and stop unless all seven groups are active and score/argmax outputs agree.

### Task 5: Frozen vision boundary and equivalence proof

**Files:**
- Create: `lora_v2/src/sam3_lora_v2/frozen_backbone.py`
- Create: `lora_v2/scripts/backbone_equivalence_v2.py`
- Create: `lora_v2/tests/test_frozen_backbone.py`

**Interfaces:** `lock_backbone_eval(model)`, `forward_backbone_no_grad(backbone, images)`, and `assert_backbone_locked(model)`.

- [ ] Write failing tests for train-mode relocking and no-grad nested output detachment.
- [ ] Implement the live boundary without altering official source, including safe restoration/diagnostics if the model call structure prevents interception.
- [ ] Compare conventional frozen and no-grad/detached paths on eight images and write `backbone_freeze_report.md` plus `output_equivalence.json`.
- [ ] Stop if final score-map shape, argmax agreement, or numerical tolerance fails.

### Task 6: V2-owned semantic protocol and one-batch gradient gate

**Files:**
- Create: `lora_v2/src/sam3_lora_v2/{data,transforms,official_adapter,loss,evaluator,sam3_training_compat}.py`
- Create: `lora_v2/scripts/gradient_census_v2.py`
- Create: `lora_v2/tests/test_semantic_protocol.py`

**Interfaces:** Existing V1-proven data adapter/loss/evaluator interfaces, copied into V2 ownership; `run_gradient_census()`.

- [ ] Write failing tests for GT=0 exclusion, eight queries, deterministic mask resize, and loss validity masking.
- [ ] Implement equivalent V2-owned code and run all semantic tests.
- [ ] On one real CUDA batch execute BF16 forward/loss/backward/step and emit gradient counts by group.
- [ ] Stop if any base grad exists, any active group has all LoRA grads None, or any adapter gradient is NaN/Inf.

### Task 7: Feature-cache estimate, fingerprint, and equivalence gate

**Files:**
- Create: `lora_v2/src/sam3_lora_v2/feature_cache.py`
- Create: `lora_v2/scripts/feature_cache_preflight.py`
- Create: `lora_v2/tests/test_feature_cache.py`

**Interfaces:** `feature_schema()`, `estimate_cache_bytes()`, `build_fingerprint()`, `save_features()`, and `load_features()`.

- [ ] Write failing tests for nested BF16 schema accounting and fingerprint mismatch rejection.
- [ ] Implement only frozen-backbone-output caching in `.cache/backbone_features`.
- [ ] Measure live feature schema, disk free space, projected split size and break-even estimate; write cache estimate and manifest.
- [ ] Build/reload cache only if 15 GiB remains and eight-image feature/final-output equivalence passes; otherwise record online-only decision.

### Task 8: Real-update benchmark and speed gate

**Files:**
- Create: `lora_v2/scripts/lora_v2_step_benchmark.py`
- Create: `lora_v2/scripts/run_lora_v2_step_benchmark.sh`

**Interfaces:** Per-mode/per-configuration JSON status plus `speed_benchmark.json` and speed gate report.

- [ ] Implement five warmup and fifty measured actual optimizer updates for online mode and cache mode when enabled, across 4/1, 2/2, 1/4.
- [ ] Record timing components, VRAM, GPU/CPU utilization, load time, images/sec, and OOM.
- [ ] Retry an OOM only by enabling checkpointing in the prescribed non-backbone order; never checkpoint the backbone.
- [ ] Authenticate V1 timing from read-only artifacts, estimate epoch times, and block long training if V2 train improvement is below 20%.

### Task 9: Adapter restore, Overfit32, and formal training entrypoints

**Files:**
- Create: `lora_v2/src/sam3_lora_v2/serialization.py`
- Create: `lora_v2/scripts/{adapter_reload_test,overfit32_lora_v2,formal_train_lora_v2}.py`
- Create: `lora_v2/scripts/{run_overfit32_lora_v2,run_formal_train_lora_v2}.sh`
- Create: `lora_v2/tests/test_serialization.py`

**Interfaces:** `adapter_state_dict(model)`, `load_adapter_state(model, state)`, adapter-only best file, and resumable last state.

- [ ] Write failing serialization tests for exact LoRA state restore and base exclusion.
- [ ] Implement metadata-bound adapter checkpointing and fresh-model restore comparison.
- [ ] Run fresh-base Overfit32 for at most 20 epochs; stop if loss/fit gates fail.
- [ ] Implement but do not auto-start formal max-40 epoch training: full Fold0 each epoch, early stopping 8/1e-4, progress/logs/timing, best adapter, and resumable adapter/optimizer/scheduler/RNG state.

### Task 10: Final reports and handoff

**Files:**
- Create: `lora_v2/scripts/final_fold0_lora_v2.py`
- Create: `lora_v2/scripts/final_report_lora_v2.py`
- Create: `lora_v2/README.md`

- [ ] Implement fresh-base+best-adapter Fold0 evaluation with class IoUs, mIoU, accuracy, confusion, and per-image metrics.
- [ ] Generate V2 versus zero-shot, Full-FT, V1, and YOLO comparison from actual artifacts only.
- [ ] Document exact run/resume commands and every gate outcome; never imply incomplete results passed.

## Self-Review

All prompt-required boundaries map to a task: isolation (Task 1), seven-group scan/coverage (3–4), frozen no-grad backbone (5), unchanged semantic protocol and gradients (6), cache gates (7), real benchmarks/speed gate (8), restore/Overfit/formal training (9), and final evaluation/comparison (10). No placeholder terms or alternative data/model policies are present. The V2 package owns every production import; V1 is reference-only.
