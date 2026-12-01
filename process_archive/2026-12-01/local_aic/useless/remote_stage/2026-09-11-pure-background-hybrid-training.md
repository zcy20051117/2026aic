# Pure-Background Hybrid Training Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make AIC training robust to pure-Background masks by applying the approved foreground-first hybrid query policy without changing formal seven-prompt evaluation.

**Architecture:** Add a deterministic `TrainingQuery` selector in the sampling layer, then have both dataset adapters use it to construct foreground-positive, Background-positive, or foreground-absent targets. Keep the Background prompt in a training-only JSON field, preserve the formal evaluator's foreground-only `classes` loop, and extend checkpoint source hashing plus GPU gates so stale artifacts cannot authorize a formal run.

**Tech Stack:** Python 3.11, NumPy, Pillow, PyTorch 2.6, pytest, Sa2VA official dataset/processor path, JSON prompt contracts.

## Global Constraints

- Foreground IDs 2--8 always take priority when any are present.
- Class 1 is queried only when no foreground is present; it never becomes an eighth formal inference prompt.
- Pure-Background samples deterministically alternate between Background-positive and foreground-absent modes by epoch.
- Ignore ID 0 contributes zero mask and Dice loss through `valid_mask = semantic != 0`.
- Masks containing only Ignore or IDs outside 0--8 fail with filename-aware errors.
- Formal Fold0 validation remains seven foreground prompts plus residual Background.
- Existing tiny-overfit and throughput gates are stale and must be rerun from scratch after implementation.

---

### Task 1: Deterministic Hybrid Query Selection

**Files:**
- Modify: `tests/test_sampling.py`
- Modify: `aic_sa2va/sampling.py`

**Interfaces:**
- Produces: `TrainingQuery(class_id: int, positive: bool, mode: str)`.
- Produces: `select_training_query(filename: str, epoch: int, present_ids: Iterable[int], has_background: bool, seed: int = 42) -> TrainingQuery`.
- Preserves: `select_positive_class(...) -> int` for foreground-only callers.

- [ ] **Step 1: Write failing selection tests**

Add tests that assert foreground input always returns `mode="foreground_positive"`, pure Background alternates between `background_positive` and `foreground_absent` on adjacent epochs, absent classes stay in 2--8 and change over repeated absent epochs, and empty valid masks raise a descriptive error.

```python
def test_training_query_prioritizes_present_foreground() -> None:
    query = select_training_query("mixed.png", 0, (2, 7), has_background=True)
    assert query.class_id in (2, 7)
    assert query.positive is True
    assert query.mode == "foreground_positive"


def test_pure_background_query_alternates_deterministically() -> None:
    queries = [select_training_query("bg.png", epoch, (), True) for epoch in range(8)]
    assert {query.mode for query in queries[:2]} == {
        "background_positive", "foreground_absent"
    }
    assert all(query.class_id == 1 for query in queries if query.positive)
    absent = [query.class_id for query in queries if not query.positive]
    assert all(class_id in range(2, 9) for class_id in absent)
    assert len(set(absent)) > 1
```

- [ ] **Step 2: Run the focused tests and verify RED**

Run: `source env.sh && pytest -q tests/test_sampling.py`

Expected: collection fails because `TrainingQuery` and `select_training_query` do not exist.

- [ ] **Step 3: Implement the selector**

Use a frozen dataclass and a stable digest that excludes `epoch` for the base offset:

```python
@dataclass(frozen=True)
class TrainingQuery:
    class_id: int
    positive: bool
    mode: str


def _stable_offset(filename: str, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}:{filename}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def select_training_query(filename, epoch, present_ids, has_background, seed=42):
    if epoch < 0:
        raise ValueError("epoch must be non-negative")
    present = tuple(sorted(set(int(value) for value in present_ids)))
    if any(value not in FOREGROUND_IDS for value in present):
        raise ValueError("present_ids must contain only foreground IDs in 2..8")
    if present:
        return TrainingQuery(
            select_positive_class(filename, epoch, present, seed),
            True,
            "foreground_positive",
        )
    if not has_background:
        raise ValueError("semantic mask has no valid training pixels")
    offset = _stable_offset(filename, seed)
    if (offset + epoch) % 2 == 0:
        return TrainingQuery(1, True, "background_positive")
    class_id = FOREGROUND_IDS[(offset + epoch // 2) % len(FOREGROUND_IDS)]
    return TrainingQuery(class_id, False, "foreground_absent")
```

- [ ] **Step 4: Run the focused tests and verify GREEN**

Run: `source env.sh && pytest -q tests/test_sampling.py`

Expected: all sampling tests pass.

- [ ] **Step 5: Commit the sampling unit**

```bash
git add aic_sa2va/sampling.py tests/test_sampling.py
git commit -m "feat: select hybrid queries for pure background"
```

### Task 2: Dataset Targets and Training-Only Background Prompt

**Files:**
- Modify: `tests/test_dataset.py`
- Modify: `aic_sa2va/dataset.py`
- Modify: `prompts/prompts_v1.json`
- Modify: `configs/sa2va_aic_v1.py`

**Interfaces:**
- Consumes: `select_training_query(...) -> TrainingQuery` from Task 1.
- Changes: `build_targets(semantic_gt, class_id, *, positive=True)` supports class 1 positive and 2--8 absent targets.
- Produces: prompt records keyed by strings `"1"` through `"8"` internally while JSON `classes` remains exactly 2--8.
- Produces: `positive` and `query_mode` metadata in both lightweight and official dataset records.

- [ ] **Step 1: Write failing target, prompt, and dataset tests**

Add separate tests for Background-positive targets, foreground-absent all-zero targets, rejection of an absent Background query, prompt schema `v1.1`, pure-Background epoch alternation, ignore-only failure containing the filename, and official-record metadata.

```python
def test_background_positive_and_foreground_absent_targets() -> None:
    gt = np.array([[0, 1], [1, 1]], dtype=np.uint8)
    background, valid = build_targets(gt, 1, positive=True)
    absent, absent_valid = build_targets(gt, 4, positive=False)
    np.testing.assert_array_equal(background, [[0, 1], [1, 1]])
    np.testing.assert_array_equal(absent, np.zeros_like(gt))
    np.testing.assert_array_equal(valid, absent_valid)
    with pytest.raises(ValueError, match="absent"):
        build_targets(gt, 1, positive=False)
```

Construct a temporary pure-Background image/mask, call `set_epoch(0)` and
`set_epoch(1)`, and assert the two returned `query_mode` values are exactly
`{"background_positive", "foreground_absent"}`.

- [ ] **Step 2: Run the dataset tests and verify RED**

Run: `source env.sh && pytest -q tests/test_dataset.py`

Expected: failures for the new `positive` keyword, missing Background prompt, and the old pure-Background exception.

- [ ] **Step 3: Update the prompt contract**

Change the JSON version to `v1.1` and add this sibling to `classes`:

```json
"background_training": {
  "id": 1,
  "name": "Background",
  "prompt": "This is an aerial image, typically captured from a UAV. Segment all valid background regions across the entire image: areas not belonging to Building, Road, Water, Barren, Vegetation, Agricultural, or Vehicle. Include every disconnected background region. Do not include ignored or unlabeled pixels."
}
```

Keep `classes` exactly IDs 2--8. Update the config docstring and dataset name to
describe the hybrid policy; do not modify model, LoRA, optimizer, or evaluator
settings.

- [ ] **Step 4: Implement target construction and shared query selection**

Validate the semantic mask before selection, call `select_training_query`, and
use one shared helper in both dataset adapters. Build internal prompt records by
combining `classes` with `background_training` after validating version `v1.1`,
class ID 1, and exact foreground keys.

```python
def build_targets(semantic_gt, class_id, *, positive=True):
    semantic = _validated_semantic_mask(semantic_gt)
    if class_id not in (1, *FOREGROUND_IDS):
        raise ValueError("class_id must be in 1..8")
    if not positive and class_id == 1:
        raise ValueError("Background cannot be used as an absent query")
    binary = (
        (semantic == class_id).astype(np.uint8, copy=False)
        if positive
        else np.zeros(semantic.shape, dtype=np.uint8)
    )
    return binary, (semantic != 0).astype(np.bool_, copy=False)
```

The lightweight `AICSample` and official record must expose `positive` and
`query_mode`; the official collator safely ignores these diagnostic keys.

- [ ] **Step 5: Run focused tests and verify GREEN**

Run: `source env.sh && pytest -q tests/test_sampling.py tests/test_dataset.py`

Expected: all focused tests pass, including the server-only real-sample checks.

- [ ] **Step 6: Commit the dataset unit**

```bash
git add aic_sa2va/dataset.py prompts/prompts_v1.json configs/sa2va_aic_v1.py tests/test_dataset.py
git commit -m "feat: train pure background with hybrid targets"
```

### Task 3: Evaluator Robustness, Epoch Observability, and Artifact Hashing

**Files:**
- Modify: `tests/test_train_runner.py`
- Modify: `scripts/train.py`

**Interfaces:**
- Consumes: dataset record keys `query_mode` and `positive`.
- Preserves: all-prompts evaluator loop `for class_id in range(2, 9)`.
- Extends: `INTEGRATION_SOURCE_PATHS` with `aic_sa2va/sampling.py` and `prompts/prompts_v1.json`.

- [ ] **Step 1: Write failing runner tests**

Add a test whose fake dataset returns one record per query mode and whose fake
collator returns only model data. Iterate the factory and assert captured stdout
contains an epoch JSON record with exact counts. Add a source-manifest assertion
that sampling and prompt files are included.

```python
def test_training_factory_logs_query_mode_counts(capsys) -> None:
    list(make_training_factory(dataset, collate, config, torch.device("cpu"))(0))
    output = capsys.readouterr().out
    assert '"foreground_positive": 1' in output
    assert '"background_positive": 1' in output
    assert '"foreground_absent": 1' in output
```

- [ ] **Step 2: Run focused runner tests and verify RED**

Run: `source env.sh && pytest -q tests/test_train_runner.py`

Expected: missing query-mode output and source-manifest assertions fail.

- [ ] **Step 3: Preserve metadata through the local collate wrapper**

Use `collections.Counter` inside `make_training_factory`. Its wrapper reads
`query_mode` before calling the official collator, returns `(data, modes)`, and
the generator prints one deterministic `training_query_counts` JSON record after
the epoch is fully consumed. Do not pass diagnostic strings into the model.

For positive-mode tiny validation, replace the foreground-only selector with
`select_training_query`; load the combined prompt records and call
`build_targets(..., positive=query.positive)`. Keep the formal `all_prompts`
branch unchanged and explicitly indexed from the JSON `classes` field.

- [ ] **Step 4: Hash the complete experiment definition**

Add these paths to `INTEGRATION_SOURCE_PATHS`:

```python
"aic_sa2va/sampling.py",
"prompts/prompts_v1.json",
```

This guarantees old tiny and throughput gates fail metadata comparison.

- [ ] **Step 5: Run runner and full CPU tests and verify GREEN**

Run: `source env.sh && pytest -q tests/test_train_runner.py`

Run: `source env.sh && pytest -q`

Expected: all tests pass with no failures.

- [ ] **Step 6: Commit the runner unit**

```bash
git add scripts/train.py tests/test_train_runner.py
git commit -m "feat: audit hybrid training query modes"
```

### Task 4: Pure-Background GPU Regression Gate

**Files:**
- Modify: `scripts/check_loss_and_gradients.py`
- Create: `tests/test_gradient_gate.py`

**Interfaces:**
- Consumes: official dataset `query_mode` metadata and `set_epoch`.
- Produces: `reports/loss_gradient_gate.json` with `checked_query_modes` containing all three training modes.

- [ ] **Step 1: Write a failing gate-contract test**

Parse or import the gate helper and assert its required modes are exactly:

```python
{
    "foreground_positive",
    "background_positive",
    "foreground_absent",
}
```

- [ ] **Step 2: Run the gate-contract test and verify RED**

Run: `source env.sh && pytest -q tests/test_gradient_gate.py`

Expected: failure because the required mode set/helper is missing.

- [ ] **Step 3: Extend the GPU gate**

Find a pure-Background sample by scanning configured training masks by content,
not filename. Select the two adjacent epochs that cover both pure-Background
modes. For the ordinary sample and both pure-Background modes, collate one record,
run BF16 forward/loss/backward, and assert every reported loss is finite plus the
existing intended-gradient policy holds. Record per-mode loss summaries and the
pure-Background filename in the JSON report.

- [ ] **Step 4: Run unit tests and GPU gate**

Run: `source env.sh && pytest -q`

Run: `source env.sh && python scripts/check_loss_and_gradients.py --config configs/sa2va_aic_v1.py`

Expected: all unit tests pass; the GPU report lists all three modes with finite
losses and valid trainable gradients.

- [ ] **Step 5: Commit the gate unit**

```bash
git add scripts/check_loss_and_gradients.py tests/test_gradient_gate.py
git commit -m "test: gate pure background training gradients"
```

### Task 5: Fresh End-to-End Gates

**Files:**
- Runtime artifacts only under ignored `archives/`, `tiny_overfit/`, `runs/`, `checkpoints/`, and `reports/`.

**Interfaces:**
- Consumes: all completed code changes and the pinned official environment.
- Produces: fresh scheme-3 tiny-overfit and throughput PASS gates.

- [ ] **Step 1: Verify repository state and archive stale runtime artifacts**

Run read-only `git status --short`, resolve exact old artifact directories, and
move only existing `tiny_overfit/gate.json`, `tiny_overfit/runtime_config.json`,
`tiny_overfit/report.md`, `runs/tiny_overfit_v1`,
`checkpoints/tiny_overfit_v1`, and `reports/validation_throughput.json` into one
timestamped `archives/pre_hybrid_gate_<timestamp>/` directory. Do not delete any
artifact and do not touch protected dataset/split directories.

- [ ] **Step 2: Run fresh tiny-overfit**

Run: `source env.sh && python scripts/run_tiny_overfit.py --images 64 --epochs 3`

Expected: `tiny_overfit/gate.json` has `status: PASS`, mask loss decreases, and
binary IoU increases.

- [ ] **Step 3: Run fresh throughput gate**

Run: `source env.sh && python scripts/measure_validation_throughput.py --images 64 --all-prompts`

Expected: `reports/validation_throughput.json` has `status: PASS`, `images: 64`,
and `prompt_count: 448`.

- [ ] **Step 4: Verify formal gates without launching formal training**

Run: `source env.sh && python scripts/verify_formal_gates.py`

Expected: `FORMAL_GATES_PASS`.

- [ ] **Step 5: Perform final source verification**

Run: `source env.sh && pytest -q && git diff --check && git status --short`

Expected: all tests pass, no whitespace errors, and only intentionally ignored
runtime artifacts remain outside Git status.
