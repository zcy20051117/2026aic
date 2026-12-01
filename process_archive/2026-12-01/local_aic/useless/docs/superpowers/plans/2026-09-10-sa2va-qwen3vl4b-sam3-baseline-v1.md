# Sa2VA-Qwen3-VL-4B-SAM3 Baseline V1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and verify a positive-only Sa2VA-Qwen3-VL-4B-SAM3 UAV semantic-segmentation baseline through zero-shot, sanity, loss/gradient, tiny-overfit, and validation-throughput gates, then hand off formal launch and resume commands.

**Architecture:** Pin the official ByteDance Sa2VA source and model revisions, then add a narrow `aic_sa2va` integration package without replacing the official Qwen3-VL, `[SEG]`, SAM3, LoRA, or mask-decoder paths. Pure, CPU-testable modules own class mapping, deterministic sampling, masked losses, probability conversion, semantic fusion, metrics, checkpoint state, and configuration guards; official framework adapters own tokenization, image processing, model execution, and gate orchestration.

**Tech Stack:** Python 3.11, PyTorch/BF16, Transformers 4.57.1, PEFT 0.17.1, XTuner 0.1.23, MMEngine, official Sa2VA/SAM3, pytest, Pillow, NumPy, Hugging Face Hub, tmux.

## Global Constraints

- The only writable server tree is `/root/autodl-tmp/aic/code2/sa2va_qwen3vl4b_sam3_v1`.
- Treat `/root/autodl-tmp/aic/train`, `test_1`, `splits`, `code`, and `backups` as read-only; do not read Test1 data in this phase.
- Use `/root/autodl-tmp/aic/splits/v1/train.txt` (5597) and `val.txt` (1399), with fold SHA-256 `6ce1613e15800f5d8a9ef4bbe46eb0997fd587376a94699d2cce523343d92f0a`.
- Pin official source commit and immutable revision of `ByteDance/Sa2VA-Qwen3-VL-4B-SAM3`; never substitute the HarborYuan example model.
- V1 training is positive-only. Absent prompts are validation diagnostics and any future absent-query training is named V1.1.
- Seed is 42; training has no augmentation; validation is deterministic and runs all seven prompts without GT-presence skipping.
- Foreground threshold 0.5 applies to probabilities. Convert raw logits exactly once with sigmoid. Seven-prompt argmax is a fixed heuristic, not an eight-class softmax.
- Ignore ID 0 contributes exactly zero loss/gradient and is excluded from evaluation. Background ID 1 is a valid negative and the residual inference class.
- Keep Qwen language base, Qwen vision encoder, and SAM3 encoder frozen; train official language LoRA, `text_hidden_fcs`, and SAM3 mask decoder.
- Start LoRA at `r=128`, `alpha=256`, dropout `0.05`, bias `none`; only reproducible OOM permits rank 64.
- Use explicit BF16, batch 1, accumulation 8, AdamW `lr=4e-5`, betas `(0.9,0.999)`, weight decay `0.05`, clip 1.0, warmup ratio 0.05, cosine decay.
- Do not launch the full formal run in this implementation session.

---

### Task 1: Pin Official Source, Model Metadata, and Isolated Environment

**Files:**
- Create: `.gitignore`
- Create: `env.sh`
- Create: `scripts/bootstrap.sh`
- Create: `scripts/record_environment.py`
- Create: `environment_report.json`
- Create: `run_config.json`
- Create: `aic_sa2va/__init__.py`
- Create: `aic_sa2va/contracts.py`
- Create: `tests/test_project_contract.py`
- Create: `Sa2VA/` from official repository

**Interfaces:**
- Consumes: fixed paths and revisions from the approved design.
- Produces: `env.sh`; `run_config.json`; `assert_project_contract(config: dict) -> None`; usable Python 3.11 environment at `.venv`.

- [ ] **Step 1: Record pre-change fingerprints and source HEAD**

Run read-only commands that store only metadata below the project root:

```bash
git ls-remote https://github.com/bytedance/Sa2VA.git HEAD
sha256sum /root/autodl-tmp/aic/splits/v1/{fold_assignment.csv,train.txt,val.txt,split_config.json,SPLIT_REPORT.md}
stat -c '%n|%Y|%s' /root/autodl-tmp/aic/{train,test_1,splits,code,backups}
```

Expected: source HEAD is a 40-character SHA; train and validation line counts are 5597 and 1399; no writes occur outside the project.

- [ ] **Step 2: Clone and pin official source**

```bash
git clone https://github.com/bytedance/Sa2VA.git Sa2VA
git -C Sa2VA checkout b6fed1a7928ad4adfa124f1fe79031c1f58ec7a1
git -C Sa2VA rev-parse HEAD
```

Expected: final output is `b6fed1a7928ad4adfa124f1fe79031c1f58ec7a1`. If remote HEAD has changed, keep this reviewed commit for V1 and record the newer HEAD separately.

- [ ] **Step 3: Bootstrap the base Python 3.11 test environment**

Create `scripts/bootstrap.sh` and `env.sh` with the project-local paths shown below, run the bootstrap, and install the pinned official project plus pytest. This is environment setup only; it does not add application behavior.

```bash
export AIC_SA2VA_ROOT=/root/autodl-tmp/aic/code2/sa2va_qwen3vl4b_sam3_v1
export PATH="$AIC_SA2VA_ROOT/.venv/bin:$PATH"
export PYTHONPATH="$AIC_SA2VA_ROOT:$AIC_SA2VA_ROOT/Sa2VA${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$AIC_SA2VA_ROOT/.cache/huggingface"
export TORCH_HOME="$AIC_SA2VA_ROOT/.cache/torch"
export PIP_CACHE_DIR="$AIC_SA2VA_ROOT/.cache/pip"
export TOKENIZERS_PARALLELISM=false
```

Expected: `.venv/bin/python --version` reports Python 3.11.x and the existing `code/.venv` files remain unchanged.

- [ ] **Step 4: Write the failing project-contract test**

```python
from pathlib import Path
import json
import pytest

from aic_sa2va.contracts import assert_project_contract


def test_contract_accepts_only_frozen_v1_definition(tmp_path: Path):
    cfg = json.loads(Path("run_config.json").read_text())
    assert_project_contract(cfg)
    assert cfg["model_id"] == "ByteDance/Sa2VA-Qwen3-VL-4B-SAM3"
    assert cfg["positive_only"] is True
    assert cfg["foreground_probability_threshold"] == 0.5
    assert cfg["train_count"] == 5597
    assert cfg["val_count"] == 1399


def test_contract_rejects_test1_and_augmentation():
    with pytest.raises(ValueError, match="Test1"):
        assert_project_contract({"paths": ["/root/autodl-tmp/aic/test_1"]})
    with pytest.raises(ValueError, match="augmentation"):
        assert_project_contract({"augmentation": {"horizontal_flip": True}})
```

- [ ] **Step 5: Run the test and observe RED**

Run: `.venv/bin/python -m pytest tests/test_project_contract.py -q`

Expected: collection fails because `aic_sa2va.contracts` does not exist.

- [ ] **Step 6: Create the minimal contract implementation**

`assert_project_contract` rejects any path containing `/test_1`, any truthy augmentation, a non-ByteDance model ID, non-positive-only training, non-0.5 probability threshold, or wrong split counts/SHA.

- [ ] **Step 7: Resolve and pin the Hugging Face revision**

Run:

```bash
huggingface-cli repo-info ByteDance/Sa2VA-Qwen3-VL-4B-SAM3 --repo-type model
```

Write the immutable returned SHA to `run_config.json`, then download with that exact revision and a project-local cache. Fail if the repository is gated or the SHA cannot be resolved; do not substitute another model.

- [ ] **Step 8: Verify GREEN and environment compatibility**

Run:

```bash
.venv/bin/python -m pytest tests/test_project_contract.py -q
.venv/bin/python scripts/record_environment.py
.venv/bin/python -c "import torch, transformers, peft, xtuner; assert torch.cuda.is_available(); assert torch.cuda.is_bf16_supported(); print(torch.__version__, transformers.__version__, peft.__version__)"
```

Expected: contract tests pass; Python is 3.11; Transformers is 4.57.1; PEFT is 0.17.1; CUDA and BF16 are true; FlashAttention2 import succeeds or its exact failure is diagnosed before proceeding.

- [ ] **Step 9: Commit**

```bash
git add .gitignore env.sh scripts/bootstrap.sh scripts/record_environment.py environment_report.json run_config.json tests/test_project_contract.py aic_sa2va/contracts.py
git commit -m "build: pin Sa2VA environment and experiment contract"
```

---

### Task 2: Labels, Fixed Prompts, Positive-Only Sampling, and Dataset Records

**Files:**
- Create: `prompts/prompts_v1.json`
- Create: `aic_sa2va/labels.py`
- Create: `aic_sa2va/sampling.py`
- Create: `aic_sa2va/dataset.py`
- Create: `tests/test_sampling.py`
- Create: `tests/test_dataset.py`

**Interfaces:**
- Produces: `select_positive_class(filename: str, epoch: int, present_ids: tuple[int, ...], seed: int = 42) -> int`; `build_targets(semantic_gt: np.ndarray, class_id: int) -> tuple[np.ndarray, np.ndarray]`; `AICSemanticRefSegDataset.set_epoch(epoch: int) -> None`.

- [ ] **Step 1: Write RED tests for deterministic positive-only selection**

```python
from aic_sa2va.sampling import select_positive_class


def test_positive_selection_is_deterministic_and_present():
    present = (2, 3, 6, 8)
    first = select_positive_class("0912.png", 3, present)
    assert first in present
    assert first == select_positive_class("0912.png", 3, present)
    assert any(select_positive_class("0912.png", e, present) != first for e in range(4, 20))
```

- [ ] **Step 2: Write RED tests for Background and Ignore semantics**

```python
import numpy as np
from aic_sa2va.dataset import build_targets


def test_targets_make_background_negative_and_ignore_invalid():
    gt = np.array([[0, 1, 2, 3], [8, 2, 1, 0]], dtype=np.uint8)
    binary, valid = build_targets(gt, class_id=2)
    np.testing.assert_array_equal(binary, [[0, 0, 1, 0], [0, 1, 0, 0]])
    np.testing.assert_array_equal(valid, [[0, 1, 1, 1], [1, 1, 1, 0]])
```

- [ ] **Step 3: Run RED**

Run: `.venv/bin/python -m pytest tests/test_sampling.py tests/test_dataset.py -q`

Expected: imports fail because the sampling and dataset modules do not exist.

- [ ] **Step 4: Implement minimal pure functions**

Use SHA-256 over `f"{seed}:{filename}:{epoch}"`, convert the digest to an integer, and index the sorted tuple of present foreground IDs. Reject images with no IDs in 2..8. `build_targets` validates IDs 0..8, returns `uint8` binary target and boolean valid mask, and never alters input arrays.

- [ ] **Step 5: Implement `AICSemanticRefSegDataset` on the official base dataset**

The adapter reads names exclusively from the supplied frozen split list, finds the existing image/mask pair using the dataset layout verified from a small sample, opens image as RGB and mask as single-channel, creates one positive `[SEG]` conversation using the exact prompt JSON, passes the image through official Qwen3-VL and `DirectResize(1008)` processors, and returns `masks`, `valid_masks`, tokenizer fields, grounding pixels, `frames_per_batch=[1]`, filename, and target class. No derived mask is written.

- [ ] **Step 6: Test a few real read-only samples**

Run: `.venv/bin/python -m pytest tests/test_sampling.py tests/test_dataset.py -q`

Expected: all tests pass; a parametrized integration test over no more than four split entries confirms image/mask shape alignment, prompt lookup, IDs 0..8, and source-file mtimes unchanged.

- [ ] **Step 7: Commit**

```bash
git add prompts aic_sa2va/labels.py aic_sa2va/sampling.py aic_sa2va/dataset.py tests/test_sampling.py tests/test_dataset.py
git commit -m "feat: add positive-only AIC semantic dataset adapter"
```

---

### Task 3: Ignore-Safe Mask and Dice Losses

**Files:**
- Create: `aic_sa2va/losses.py`
- Create: `tests/test_losses.py`
- Modify: `Sa2VA/projects/sa2va/models/sa2va.py`
- Create: `patches/sa2va_valid_mask.patch`
- Modify: `PATCH_NOTES.md`

**Interfaces:**
- Produces: `sample_valid_points(mask_logits, target, valid_mask, num_points, oversample_ratio, importance_ratio)`; official forward data key `valid_masks` aligned with `masks`.

- [ ] **Step 1: Write RED invariance and gradient tests**

```python
import torch
from aic_sa2va.losses import masked_bce_with_logits, masked_dice_loss


def test_ignore_target_changes_do_not_change_losses_or_gradients():
    logits_a = torch.tensor([[[0.2, -0.4], [1.1, -2.0]]], requires_grad=True)
    logits_b = logits_a.detach().clone().requires_grad_(True)
    valid = torch.tensor([[[True, True], [False, False]]])
    target_a = torch.tensor([[[1., 0.], [0., 0.]]])
    target_b = torch.tensor([[[1., 0.], [1., 1.]]])
    loss_a = masked_bce_with_logits(logits_a, target_a, valid) + masked_dice_loss(logits_a, target_a, valid)
    loss_b = masked_bce_with_logits(logits_b, target_b, valid) + masked_dice_loss(logits_b, target_b, valid)
    loss_a.backward(); loss_b.backward()
    torch.testing.assert_close(loss_a, loss_b)
    torch.testing.assert_close(logits_a.grad, logits_b.grad)
    assert torch.count_nonzero(logits_a.grad[~valid]) == 0
```

- [ ] **Step 2: Run RED**

Run: `.venv/bin/python -m pytest tests/test_losses.py -q`

Expected: import failure because `aic_sa2va.losses` does not exist.

- [ ] **Step 3: Implement minimal masked full-map losses**

`masked_bce_with_logits` uses `binary_cross_entropy_with_logits(..., reduction="none")`, multiplies by the broadcast boolean valid mask, and divides by `valid.sum().clamp_min(1)`. `masked_dice_loss` applies sigmoid once, zeros prediction and target outside valid pixels, and implements the official naive Dice denominator with epsilon 1.0 and loss weight applied by the caller.

- [ ] **Step 4: Patch the official point-sampling path minimally**

Pop `valid_masks` beside `masks`, transform both with nearest-neighbor interpolation to the prediction resolution, and sample the valid mask at the same point coordinates as target/logits. Apply zero sample weight to BCE and compute Dice only over valid sampled values. Preserve official behavior bit-for-bit when `valid_masks` is absent or all true. Save `git -C Sa2VA diff` to `patches/sa2va_valid_mask.patch` and document the reason in `PATCH_NOTES.md`.

- [ ] **Step 5: Verify GREEN and official-compatibility behavior**

Run: `.venv/bin/python -m pytest tests/test_losses.py -q`

Expected: invariance and zero-gradient tests pass; additional test confirms all-valid results equal the unmasked official formula within tolerance.

- [ ] **Step 6: Commit**

```bash
git add aic_sa2va/losses.py tests/test_losses.py patches/sa2va_valid_mask.patch PATCH_NOTES.md Sa2VA
git commit -m "fix: exclude ignored pixels from Sa2VA mask losses"
```

---

### Task 4: Probability Conversion, Deterministic Generation, Fusion, and Metrics

**Files:**
- Create: `aic_sa2va/inference.py`
- Create: `aic_sa2va/competition_metric.py`
- Create: `tests/test_inference.py`
- Create: `tests/test_metric.py`

**Interfaces:**
- Produces: `to_probability(values: torch.Tensor, kind: Literal["logits", "probabilities"]) -> torch.Tensor`; `deterministic_generation_config() -> GenerationConfig`; `fuse_probabilities(probabilities: np.ndarray, threshold: float = 0.5) -> np.ndarray`; `CompetitionMetric.update(gt, pred)` and `.compute()`.

- [ ] **Step 1: Write RED inference tests**

```python
import numpy as np
import torch
from aic_sa2va.inference import deterministic_generation_config, fuse_probabilities, to_probability


def test_logits_are_sigmoided_once_and_probabilities_are_unchanged():
    logits = torch.tensor([-2.0, 0.0, 2.0])
    torch.testing.assert_close(to_probability(logits, "logits"), logits.sigmoid())
    probs = torch.tensor([0.1, 0.5, 0.9])
    torch.testing.assert_close(to_probability(probs, "probabilities"), probs)


def test_fusion_returns_only_official_ids_1_to_8():
    scores = np.zeros((7, 2, 2), dtype=np.float32)
    scores[0, 0, 0] = 0.6
    scores[6, 1, 1] = 0.9
    pred = fuse_probabilities(scores, 0.5)
    np.testing.assert_array_equal(pred, [[2, 1], [1, 8]])


def test_generation_is_deterministic():
    cfg = deterministic_generation_config()
    assert cfg.do_sample is False
    assert cfg.num_return_sequences == 1
```

- [ ] **Step 2: Write RED metric tests**

```python
import numpy as np
from aic_sa2va.competition_metric import CompetitionMetric


def test_metric_excludes_ignore_and_accounts_for_all_valid_pixels():
    metric = CompetitionMetric()
    metric.update(np.array([[0, 1, 2], [8, 2, 0]]), np.array([[8, 1, 1], [8, 2, 3]]))
    result = metric.compute()
    assert result["valid_pixels"] == 4
    assert result["confusion_matrix"].sum() == 4
    assert len(result["per_class_iou"]) == 8
```

- [ ] **Step 3: Run RED**

Run: `.venv/bin/python -m pytest tests/test_inference.py tests/test_metric.py -q`

Expected: missing-module import failures.

- [ ] **Step 4: Implement minimal inference and metric modules**

Reject probability inputs outside `[0,1]`; reject unknown score kinds; use `argmax + 2` only where maximum probability is at least 0.5, otherwise ID 1. The generation config sets `do_sample=False`, `num_beams=1`, `num_return_sequences=1`, and a fixed `max_new_tokens` sufficient for the short `[SEG]` answer without temperature/top-p/top-k sampling. The metric validates shapes and IDs, excludes `gt == 0`, uses a 64-bin encoded confusion matrix, and reports zero IoU for empty unions.

- [ ] **Step 5: Verify GREEN**

Run: `.venv/bin/python -m pytest tests/test_inference.py tests/test_metric.py -q`

Expected: all tests pass, including repeatability and hallucination-rate cases.

- [ ] **Step 6: Commit**

```bash
git add aic_sa2va/inference.py aic_sa2va/competition_metric.py tests/test_inference.py tests/test_metric.py
git commit -m "feat: add deterministic semantic fusion and official metric"
```

---

### Task 5: AIC Official Config, Parameter Freezing, and Gradient Gate

**Files:**
- Create: `configs/sa2va_aic_v1.py`
- Create: `aic_sa2va/model_checks.py`
- Create: `scripts/check_loss_and_gradients.py`
- Create: `tests/test_model_checks.py`

**Interfaces:**
- Produces: `classify_parameters(model) -> dict[str, list[str]]`; `assert_expected_gradients(model, loss) -> dict`; AIC-only MMEngine config.

- [ ] **Step 1: Write RED tests using a small representative module tree**

Test that classifier groups LoRA, `text_hidden_fcs`, SAM3 mask decoder, Qwen base, Qwen visual, and SAM3 encoder names; assert trainable groups receive nonzero finite gradients and frozen groups have `grad is None`.

- [ ] **Step 2: Run RED**

Run: `.venv/bin/python -m pytest tests/test_model_checks.py -q`

Expected: missing-module import failure.

- [ ] **Step 3: Implement model checks and AIC-only config**

Derive the config from `sa2va_qwen3_4b_sam3.py`, replacing every official mixed dataset with one `AICSemanticRefSegDataset`. Keep official Qwen3-VL, SAM3, loss weights 2.0/0.5, LoRA 128/256/0.05, BF16, batch 1, accumulation 8, LR and scheduler. Set seed 42 and deterministic true. Resolve `ByteDance/...` files only from the pinned local snapshot. Never reference RefCOCO, LLaVA, video, GCG, VP, or Test1.

- [ ] **Step 4: Verify source and parameter policy before a batch**

Run a config inspection that prints all dataset roots, model revision, trainable/total counts, LoRA target modules, and grouped trainable names. Fail if a forbidden dataset or path occurs, the vision encoder is trainable, the SAM3 encoder is trainable, or the mask decoder/bridge/LoRA are frozen.

- [ ] **Step 5: Execute one real positive batch and backward**

Run: `.venv/bin/python scripts/check_loss_and_gradients.py --config configs/sa2va_aic_v1.py`

Expected: `loss_mask > 0`, `loss_dice > 0`, finite total loss, nonzero gradients in LoRA/bridge/mask decoder, no gradients in frozen Qwen base/vision/SAM3 encoder, and peak VRAM recorded. Reproducible OOM is the only condition allowing a documented rank-64 retry.

- [ ] **Step 6: Commit**

```bash
git add configs/sa2va_aic_v1.py aic_sa2va/model_checks.py scripts/check_loss_and_gradients.py tests/test_model_checks.py run_config.json environment_report.json PATCH_NOTES.md
git commit -m "feat: configure AIC Sa2VA and enforce gradient policy"
```

---

### Task 6: Zero-Shot and Dataset-Sanity Gates

**Files:**
- Create: `scripts/run_zero_shot.py`
- Create: `scripts/run_sanity_check.py`
- Create: `aic_sa2va/visualization.py`
- Create: `zero_shot/report.md`
- Create: `sanity_check/report.md`
- Create: `tests/test_gate_selection.py`

**Interfaces:**
- Produces: `deterministic_subset(names: Sequence[str], count: int, seed: int = 42) -> list[str]`; zero-shot/sanity artifacts.

- [ ] **Step 1: Write and run RED subset tests**

Assert identical ordered inputs and seed return identical 32/16-member subsets, input order does not change selection, requested count cannot exceed population, and no GT content affects selection.

- [ ] **Step 2: Implement deterministic selection and artifact writers**

Select by sorting filenames on SHA-256 of `seed:filename`. Sanity panels contain original RGB, semantic GT, selected class, binary target, and visible Ignore overlay. Artifact manifests include source filenames and hashes.

- [ ] **Step 3: Run the 16-image sanity gate**

Run: `.venv/bin/python scripts/run_sanity_check.py --count 16 --seed 42`

Expected: 16 panels plus report, correct alignment, Background negative counts, Ignore counts, target class/prompt mapping, and no source mtime/hash changes.

- [ ] **Step 4: Run the 32-image zero-shot engineering diagnostic**

Run: `.venv/bin/python scripts/run_zero_shot.py --count 32 --seed 42 --all-prompts`

Expected: exactly 224 prompt-conditioned inferences under eval/inference mode, deterministic generation, predictions and overlays, eight-class diagnostic mIoU, seven binary IoUs, seven hallucination rates, per-image/per-prompt timing, and peak VRAM. Report explicitly says the 32-image mIoU is not a selection result.

- [ ] **Step 5: Re-run one fixed sample to verify determinism**

Run the same image and seven prompts twice and compare generated token IDs, probability maps, and fused mask hashes. Expected: hashes match exactly, or the blocking nondeterministic operator is identified before training.

- [ ] **Step 6: Commit metadata and reports, not bulky generated arrays**

```bash
git add scripts/run_zero_shot.py scripts/run_sanity_check.py aic_sa2va/visualization.py tests/test_gate_selection.py zero_shot/report.md zero_shot/metrics.json sanity_check/report.md sanity_check/manifest.json
git commit -m "test: run zero-shot and dataset sanity gates"
```

---

### Task 7: Trainable Checkpoints, Resume, Metrics Logs, and Early Stopping

**Files:**
- Create: `aic_sa2va/checkpointing.py`
- Create: `aic_sa2va/run_state.py`
- Create: `tests/test_checkpointing.py`
- Create: `tests/test_early_stopping.py`

**Interfaces:**
- Produces: `save_trainable_checkpoint(path, model, optimizer, scheduler, state)`; `load_trainable_checkpoint(...) -> RunState`; `EarlyStopping.update(miou: float) -> tuple[bool, bool]`.

- [ ] **Step 1: Write RED checkpoint round-trip tests**

Use a tiny module with one frozen and one trainable layer. Assert only trainable weights plus optimizer/scheduler/run state are saved, restore reproduces trainable values, and frozen base parameters are absent from the checkpoint.

- [ ] **Step 2: Write RED early-stopping tests**

Feed scores `[0.30, 0.3005, 0.3007]` with min delta 0.001 and patience 2; assert epoch 1 is best and stop triggers after two non-improvements. Feed `0.302` and assert the counter resets and best updates.

- [ ] **Step 3: Implement and verify GREEN**

Run: `.venv/bin/python -m pytest tests/test_checkpointing.py tests/test_early_stopping.py -q`

Expected: checkpoint and early-stopping tests pass; SHA-256 is returned for each saved checkpoint.

- [ ] **Step 4: Commit**

```bash
git add aic_sa2va/checkpointing.py aic_sa2va/run_state.py tests/test_checkpointing.py tests/test_early_stopping.py
git commit -m "feat: add trainable checkpoints resume and early stopping"
```

---

### Task 8: Tiny-Overfit Gate and Validation Throughput Dry-Run

**Files:**
- Create: `scripts/train.py`
- Create: `scripts/run_tiny_overfit.py`
- Create: `scripts/measure_validation_throughput.py`
- Create: `configs/tiny_overfit_v1.json`
- Create: `configs/formal_v1.json`
- Create: `tiny_overfit/report.md`
- Create: `reports/validation_throughput.md`
- Create: `tests/test_train_runner.py`

**Interfaces:**
- Produces: unified `train.py --config ... [--resume PATH]`; tiny-overfit PASS/FAIL report; measured prompt throughput and extrapolation.

- [ ] **Step 1: Add a smoke-run integration test before the runner**

The test constructs a two-sample, one-step CPU fake model through the real train-loop interfaces and asserts metrics JSONL, checkpoint state, epoch/sample counters, and resume continuation. Run it and observe failure because `scripts/train.py` does not exist.

- [ ] **Step 2: Implement the smallest unified runner**

The runner sets dataset epoch before iteration, uses batch 1/accumulation 8, logs total/LLM/mask/Dice loss and LR, clips gradients, saves `last`, evaluates only when configured, saves `best` by official mIoU, applies patience 2/min delta 0.001, supports exact resume, and records epoch/validation time and peak VRAM. Formal config is max epochs 8 with all 1399 validation images and all seven prompts.

- [ ] **Step 3: Verify runner tests**

Run: `.venv/bin/python -m pytest tests/test_train_runner.py -q`

Expected: fresh run and resume tests pass.

- [ ] **Step 4: Run positive-only tiny-overfit for three epochs**

Run: `.venv/bin/python scripts/run_tiny_overfit.py --images 64 --epochs 3 --seed 42`

Expected PASS evidence: finite nonzero mask/Dice loss, decreasing total/mask losses, clearly increasing binary IoU, correct gradient groups, no NaN/Inf, and best/last restorable. If learning is not yet conclusive, continue only the same fixed subset/config for enough epochs to classify PASS/FAIL; do not start formal training on FAIL.

- [ ] **Step 5: Measure validation throughput after PASS**

Run: `.venv/bin/python scripts/measure_validation_throughput.py --images 64 --all-prompts --checkpoint checkpoints/tiny_overfit/best.pt`

Expected: 448 measured prompt inferences; report prompts/second, image/7-prompts time, peak VRAM, and extrapolated seconds/hours for 9793 prompt inferences. This measurement changes no training definition.

- [ ] **Step 6: Commit code, configs, and compact reports**

```bash
git add scripts/train.py scripts/run_tiny_overfit.py scripts/measure_validation_throughput.py configs/tiny_overfit_v1.json configs/formal_v1.json tests/test_train_runner.py tiny_overfit/report.md reports/validation_throughput.md
git commit -m "feat: add tiny-overfit and validation throughput gates"
```

---

### Task 9: Formal Launch/Resume Scripts, Read-Only Proof, and Final Handoff

**Files:**
- Create: `scripts/run_formal.sh`
- Create: `scripts/resume_formal.sh`
- Create: `scripts/final_report.py`
- Create: `README.md`
- Create: `reports/FINAL_SUMMARY.md`
- Update: `PATCH_NOTES.md`

**Interfaces:**
- Produces: idempotent tmux launch command; resume command; 28-item final summary.

- [ ] **Step 1: Write shell-contract tests**

Parse both scripts and assert they source project `env.sh`, `cd` to the project root, use named tmux session `aic_sa2va_v1`, log below `runs/formal_v1`, call formal config, and make overwrite impossible without an explicit flag. Assert the resume script requires `checkpoints/formal_v1/last.pt`.

- [ ] **Step 2: Implement launch scripts**

The launch command exposed to the user is:

```bash
cd /root/autodl-tmp/aic/code2/sa2va_qwen3vl4b_sam3_v1
bash scripts/run_formal.sh
```

The resume command exposed to the user is:

```bash
cd /root/autodl-tmp/aic/code2/sa2va_qwen3vl4b_sam3_v1
bash scripts/resume_formal.sh
```

Each script rejects an already-running conflicting session and prints `tmux attach -t aic_sa2va_v1` plus the log path.

- [ ] **Step 3: Run full verification**

```bash
source env.sh
.venv/bin/python -m pytest -q
.venv/bin/python scripts/final_report.py
git diff --check
git status --short
```

Expected: all tests pass with zero failures; report includes source/model revisions, environment, parameters, freezes, loss masking, Background logic, positive-only sampling, zero-shot diagnostic, tiny-overfit result, throughput estimate, checkpoint paths/hashes, patch list, and formal commands.

- [ ] **Step 4: Verify read-only directory invariants**

Re-run top-level stat fingerprints and split hashes from Task 1. Inspect Git status in `code` if it is a repository. Expected: split SHA values unchanged and no evidence of writes to `train`, `test_1`, `splits`, `code`, or `backups`.

- [ ] **Step 5: Commit final handoff**

```bash
git add scripts/run_formal.sh scripts/resume_formal.sh scripts/final_report.py README.md reports/FINAL_SUMMARY.md PATCH_NOTES.md tests
git commit -m "docs: finalize verified Sa2VA V1 training handoff"
git status --short
```

Expected: clean outer project worktree. The nested official source may contain only the documented valid-mask patch represented by the outer Git reference/patch file.
