# DINOv3 Full-Image Batched Evaluation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Evaluate AIC Fold0 by feeding batched original 1024x1024 images directly to frozen DINO.txt while displaying live progress and accumulated metrics.

**Architecture:** Replace the evaluation loop's resize-and-slide path with a small deterministic index-batching helper and a batched whole-image adapter. Keep scoring and safety snapshots unchanged, and add phase/progress reporting around the existing pipeline.

**Tech Stack:** Python 3, PyTorch, torchvision, NumPy, tqdm, pytest, YAML.

## Global Constraints

- Original inputs remain exactly 1024x1024; no resize, crop, or sliding window.
- Default original-image batch size is exactly 4; no silent OOM fallback.
- The interrupted `dinov3_vitl16_zero_v1` output is never overwritten or deleted.
- Formal output is `dinov3_vitl16_zero_v2_full1024_b4`.
- The official eight classes, 80 prompt templates, Fold0 split, and metric code remain unchanged.
- No training, backward, optimizer, TTA, ensemble, Test1 inference, or protected-input mutation.

---

### Task 1: Define full-image batching behavior

**Files:**
- Modify: `dinov3_zero_stage/tests/test_dinotxt_adapter.py`
- Modify: `dinov3_zero_stage/tests/test_evaluate_zero.py`
- Modify: `dinov3_zero_stage/dinotxt_adapter.py`
- Modify: `dinov3_zero_stage/evaluate_zero.py`

**Interfaces:**
- Produces: `predict_whole(model, images: Tensor, text_features: Tensor) -> Tensor` accepting `[B,C,H,W]` and returning `[B,K,h,w]`.
- Produces: `batch_indices(total: int, batch_size: int) -> Iterator[range]`.

- [ ] **Step 1: Write failing adapter and batching tests**

Add tests that pass two 32x32 tensors through a deterministic fake patch-token model and assert a `[2, 8, 2, 2]` output; add batch-index tests asserting `batch_indices(10, 4)` yields `[range(0,4), range(4,8), range(8,10)]` and rejects nonpositive sizes.

- [ ] **Step 2: Run focused tests and verify RED**

Run: `python -m pytest dinov3_zero_stage/tests/test_dinotxt_adapter.py dinov3_zero_stage/tests/test_evaluate_zero.py -q`

Expected: failures because the adapter only accepts one unbatched image and `batch_indices` does not exist.

- [ ] **Step 3: Implement the minimal batched interfaces**

Change `predict_whole` to require rank four, normalize patch features without squeezing batch, and use `torch.einsum("cd,bhwd->bchw", ...)`. Add the validated `batch_indices` generator to `evaluate_zero.py`.

- [ ] **Step 4: Run focused tests and verify GREEN**

Run: `python -m pytest dinov3_zero_stage/tests/test_dinotxt_adapter.py dinov3_zero_stage/tests/test_evaluate_zero.py -q`

Expected: all focused tests pass.

### Task 2: Replace sliding inference and add progress reporting

**Files:**
- Modify: `dinov3_zero_stage/tests/test_evaluate_zero.py`
- Modify: `dinov3_zero_stage/evaluate_zero.py`
- Modify: `dinov3_zero_stage/preflight.py`

**Interfaces:**
- Produces: `running_progress(cm, metrics_from_confusion) -> dict[str, float]` with `miou` and `pixel_accuracy`.
- Consumes: `predict_whole` and `batch_indices` from Task 1.

- [ ] **Step 1: Write failing running-progress tests**

Add a deterministic 8x8 confusion matrix and a simple metric callback; assert the helper returns exactly the callback's cumulative mIoU and pixel accuracy.

- [ ] **Step 2: Run the focused test and verify RED**

Run: `python -m pytest dinov3_zero_stage/tests/test_evaluate_zero.py -q`

Expected: failure because `running_progress` does not exist.

- [ ] **Step 3: Implement full-image batch loop and tqdm**

Build a normalization-only transform, stack each batch of original images, call batched `predict_whole`, bilinearly upsample once per batch, then update per-image rows, samples, and cumulative confusion. Print flushed phase markers and update a `tqdm(total=len(dataset), unit="img")` postfix with accumulated `mIoU`, `PA`, `img/s`, and peak allocated GiB. Emit accumulated per-class IoUs every 50 images and at completion. Add `tqdm` to required modules.

- [ ] **Step 4: Run all local tests and verify GREEN**

Run: `python -m pytest dinov3_zero_stage/tests -q`

Expected: all tests pass with no failures.

### Task 3: Freeze configuration, outputs, and documentation

**Files:**
- Modify: `dinov3_zero_stage/tests/test_evaluate_zero.py`
- Modify: `dinov3_zero_stage/config.yaml`
- Modify: `dinov3_zero_stage/evaluate_zero.py`
- Modify: `dinov3_zero_stage/README.md`

**Interfaces:**
- Produces: CLI option `--batch-size` whose default is `config.inference.batch_size`.
- Produces: formal directory `dinov3_vitl16_zero_v2_full1024_b4` and unique smoke directories.

- [ ] **Step 1: Write failing protocol/output tests**

Assert the formal output uses the new fixed name, smoke output includes `full1024_b4`, and invalid batch sizes are rejected.

- [ ] **Step 2: Run focused tests and verify RED**

Run: `python -m pytest dinov3_zero_stage/tests/test_evaluate_zero.py -q`

Expected: output-name assertions fail against v1 behavior.

- [ ] **Step 3: Update configuration, metadata, report, and CLI**

Set `mode: whole`, `input_size: 1024`, and `batch_size: 4`; remove active resize/window/stride settings. Record effective batch size in runtime/resolved configuration, update report prose to full-image 1024 inference, and document smoke/formal commands with unbuffered output and `OMP_NUM_THREADS=1`.

- [ ] **Step 4: Run the complete local suite**

Run: `python -m pytest dinov3_zero_stage/tests -q`

Expected: all tests pass.

### Task 4: Safely deploy and verify on the GPU server

**Files:**
- Modify: `dinov3_zero_stage/tests/test_upload_code3.py`
- Modify: `upload_code3.py`
- Deploy: changed evaluator files to `/root/autodl-tmp/aic/code3/zero`

**Interfaces:**
- Produces: uploader `--replace` mode that renames each existing remote file to a timestamped backup before uploading the replacement.

- [ ] **Step 1: Write a failing uploader argument/backup-path test**

Test that replacement backup names remain below `/root/autodl-tmp/aic/code3/zero` and contain a stable `.bak-<timestamp>` suffix.

- [ ] **Step 2: Run uploader tests and verify RED**

Run: `python -m pytest dinov3_zero_stage/tests/test_upload_code3.py -q`

Expected: failure because replacement backup resolution does not exist.

- [ ] **Step 3: Implement safe replace and deploy explicit files**

Add `--replace`; before each upload, rename an existing exact target to its timestamped backup. Upload only the explicitly changed files under the dedicated zero directory.

- [ ] **Step 4: Run server CPU verification**

Run from `/root/autodl-tmp/aic/code3`: `python -m pytest zero/tests -q && python -m zero.evaluate_zero --mode preflight`

Expected: tests and static preflight exit 0.

- [ ] **Step 5: Run GPU smoke with batch four**

Run: `OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 python -u -m zero.evaluate_zero --mode smoke --limit 8 --batch-size 4`

Expected: two image batches complete, tqdm reaches 8/8, metrics/artifacts are written, and peak VRAM remains below available GPU memory.

- [ ] **Step 6: Inspect smoke evidence before formal evaluation**

Verify finite metrics, exactly 8 images, runtime batch size 4, equal protected snapshots, `training_executed=false`, no Test1 inference, and an output path distinct from v1. Do not start formal automatically; hand the reviewed formal command to the user.
