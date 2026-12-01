# Barren Small-Area Checkpoint Diagnostic Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add and run a deterministic diagnostic for epoch 34 `best.pth` that quantifies Barren performance by ground-truth area and saves only representative small-area examples.

**Architecture:** Pure NumPy/Pandas-free helpers compute per-image Barren statistics, empirical area groups, and deterministic selections. A standalone CLI reuses the existing evaluation runtime and semantic postprocessor for a full Fold 0 GPU pass, verifies the reproduced confusion matrix, writes CSV/JSON outputs, then reruns only selected samples to render compact PNG galleries.

**Tech Stack:** Python 3.12, PyTorch, NumPy, Pillow, tqdm, pytest.

## Global Constraints

- The checkpoint is `/root/autodl-tmp/aic/code3/baseline_v1/outputs/dinov3_vitl16_m2f_frozen_baseline_v1/checkpoints/best.pth`.
- Production evaluation uses the configured immutable Fold 0 list and exactly 1,399 samples.
- The original checkpoint and training output directory are read-only inputs.
- The diagnostic output directory must be new; existing directories cause a hard failure.
- The full-run confusion matrix must exactly equal `confusion_epoch_034.csv`.
- Save at most 30 validation visualizations and 12 training RGB-plus-GT visualizations.
- Use tqdm for full inference, selected rendering, and training-label scanning.

---

### Task 1: Pure per-image Barren metrics

**Files:**
- Create: `aic_dino_m2f/diagnostics/__init__.py`
- Create: `aic_dino_m2f/diagnostics/barren.py`
- Create: `tests/test_barren_diagnostic.py`

**Interfaces:**
- Produces: `barren_record(filename: str, target: np.ndarray, prediction: np.ndarray) -> dict[str, object]`
- Produces: `safe_divide(numerator: int, denominator: int) -> float`
- Uses internal Barren ID `4` and ignore ID `255` from `data.constants`.

- [ ] **Step 1: Write failing metric tests**

```python
import numpy as np

from aic_dino_m2f.diagnostics.barren import barren_record


def test_barren_record_counts_valid_pixels_and_confusions():
    target = np.array([[4, 4, 4], [0, 6, 255]], dtype=np.uint8)
    prediction = np.array([[4, 0, 6], [4, 4, 2]], dtype=np.uint8)
    record = barren_record("tile.png", target, prediction)
    assert record["valid_pixels"] == 5
    assert record["gt_barren_pixels"] == 3
    assert record["pred_barren_pixels"] == 2
    assert (record["tp"], record["fp"], record["fn"]) == (1, 1, 2)
    assert record["dominant_barren_missed_as"] == "Background"
    assert record["precision"] == 0.5
    assert record["recall"] == 1 / 3
    assert record["iou"] == 0.25


def test_barren_record_uses_zero_for_empty_denominators():
    target = np.zeros((2, 2), dtype=np.uint8)
    prediction = np.zeros((2, 2), dtype=np.uint8)
    record = barren_record("empty.png", target, prediction)
    assert record["gt_barren_pixels"] == 0
    assert record["pred_barren_pixels"] == 0
    assert record["precision"] == 0.0
    assert record["recall"] == 0.0
    assert record["iou"] == 0.0
```

- [ ] **Step 2: Run tests and verify RED**

Run: `pytest -q tests/test_barren_diagnostic.py`

Expected: collection fails with `ModuleNotFoundError: No module named 'aic_dino_m2f.diagnostics'`.

- [ ] **Step 3: Implement the minimal metrics module**

```python
from __future__ import annotations

from collections import Counter

import numpy as np

from aic_dino_m2f.data.constants import CLASS_NAMES, IGNORE_INTERNAL_ID

BARREN_ID = 4


def safe_divide(numerator: int, denominator: int) -> float:
    return float(numerator / denominator) if denominator else 0.0


def barren_record(filename: str, target: np.ndarray, prediction: np.ndarray) -> dict[str, object]:
    target = np.asarray(target)
    prediction = np.asarray(prediction)
    if target.shape != prediction.shape or target.ndim != 2:
        raise ValueError("Target and prediction must be aligned two-dimensional arrays")
    valid = target != IGNORE_INTERNAL_ID
    gt = valid & (target == BARREN_ID)
    pred = valid & (prediction == BARREN_ID)
    tp = int(np.count_nonzero(gt & pred))
    fp = int(np.count_nonzero(~gt & pred))
    fn = int(np.count_nonzero(gt & ~pred))
    missed = prediction[gt & ~pred]
    counts = Counter(int(value) for value in missed.tolist())
    dominant = CLASS_NAMES[counts.most_common(1)[0][0]] if counts else ""
    valid_pixels = int(np.count_nonzero(valid))
    gt_pixels = int(np.count_nonzero(gt))
    pred_pixels = int(np.count_nonzero(pred))
    return {
        "filename": filename,
        "valid_pixels": valid_pixels,
        "gt_barren_pixels": gt_pixels,
        "gt_barren_ratio": safe_divide(gt_pixels, valid_pixels),
        "pred_barren_pixels": pred_pixels,
        "pred_barren_ratio": safe_divide(pred_pixels, valid_pixels),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": safe_divide(tp, tp + fp),
        "recall": safe_divide(tp, tp + fn),
        "iou": safe_divide(tp, tp + fp + fn),
        "dominant_barren_missed_as": dominant,
    }
```

- [ ] **Step 4: Run tests and verify GREEN**

Run: `pytest -q tests/test_barren_diagnostic.py`

Expected: `2 passed`.

### Task 2: Area grouping, aggregation, and deterministic selection

**Files:**
- Modify: `aic_dino_m2f/diagnostics/barren.py`
- Modify: `tests/test_barren_diagnostic.py`

**Interfaces:**
- Produces: `assign_area_groups(records: list[dict[str, object]]) -> tuple[list[dict[str, object]], dict[str, float]]`
- Produces: `summarize_area_groups(records: list[dict[str, object]]) -> list[dict[str, object]]`
- Produces: `select_small_examples(records: list[dict[str, object]], limit: int = 30) -> list[dict[str, object]]`

- [ ] **Step 1: Add failing grouping and selection tests**

```python
from aic_dino_m2f.diagnostics.barren import (
    assign_area_groups,
    select_small_examples,
    summarize_area_groups,
)


def _record(name, ratio, tp, fp, fn):
    union = tp + fp + fn
    return {
        "filename": name,
        "gt_barren_pixels": tp + fn,
        "gt_barren_ratio": ratio,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "iou": tp / union if union else 0.0,
    }


def test_area_groups_use_positive_barren_empirical_quartiles():
    records = [_record(f"{i}.png", float(i), i, 0, 1) for i in range(1, 9)]
    grouped, boundaries = assign_area_groups(records)
    assert set(row["area_group"] for row in grouped) == {
        "small", "medium-small", "medium-large", "large"
    }
    assert boundaries["q25"] < boundaries["q50"] < boundaries["q75"]


def test_group_summary_uses_micro_counts_and_complete_misses():
    records = [_record("a.png", 0.01, 0, 2, 4), _record("b.png", 0.02, 3, 1, 1)]
    for row in records:
        row["area_group"] = "small"
    summary = summarize_area_groups(records)[0]
    assert summary["image_count"] == 2
    assert summary["micro_recall"] == 3 / 8
    assert summary["micro_iou"] == 3 / 11
    assert summary["complete_miss_rate"] == 0.5


def test_small_selection_is_deduplicated_and_bounded():
    records = [_record(f"{i:02d}.png", i / 1000, i % 3, i % 2, 5) for i in range(40)]
    for row in records:
        row["area_group"] = "small"
    selected = select_small_examples(records, limit=30)
    assert len(selected) <= 30
    assert len({row["filename"] for row in selected}) == len(selected)
    assert {row["selection_reason"] for row in selected} <= {
        "lowest_recall", "lowest_iou", "successful_control"
    }
```

- [ ] **Step 2: Run tests and verify RED**

Run: `pytest -q tests/test_barren_diagnostic.py`

Expected: import failure for the three new functions.

- [ ] **Step 3: Implement grouping, summaries, and selection**

```python
AREA_GROUPS = ("small", "medium-small", "medium-large", "large")


def assign_area_groups(records):
    positive = np.array([float(row["gt_barren_ratio"]) for row in records if row["gt_barren_pixels"] > 0])
    if positive.size < 4:
        raise ValueError("At least four Barren-positive images are required")
    q25, q50, q75 = np.quantile(positive, [0.25, 0.50, 0.75]).tolist()
    boundaries = {"q25": q25, "q50": q50, "q75": q75}
    grouped = []
    for source in records:
        row = dict(source)
        ratio = float(row["gt_barren_ratio"])
        if int(row["gt_barren_pixels"]) == 0:
            row["area_group"] = "absent"
        elif ratio <= q25:
            row["area_group"] = "small"
        elif ratio <= q50:
            row["area_group"] = "medium-small"
        elif ratio <= q75:
            row["area_group"] = "medium-large"
        else:
            row["area_group"] = "large"
        grouped.append(row)
    return grouped, boundaries


def summarize_area_groups(records):
    summaries = []
    for name in AREA_GROUPS:
        rows = [row for row in records if row.get("area_group") == name]
        if not rows:
            continue
        tp = sum(int(row["tp"]) for row in rows)
        fp = sum(int(row["fp"]) for row in rows)
        fn = sum(int(row["fn"]) for row in rows)
        summaries.append({
            "area_group": name,
            "image_count": len(rows),
            "gt_barren_pixels": sum(int(row["gt_barren_pixels"]) for row in rows),
            "micro_precision": safe_divide(tp, tp + fp),
            "micro_recall": safe_divide(tp, tp + fn),
            "micro_iou": safe_divide(tp, tp + fp + fn),
            "mean_image_iou": float(np.mean([float(row["iou"]) for row in rows])),
            "complete_miss_rate": float(np.mean([int(row["tp"]) == 0 for row in rows])),
        })
    return summaries


def select_small_examples(records, limit=30):
    small = [dict(row) for row in records if row.get("area_group") == "small"]
    selected = []
    used = set()
    groups = [
        ("lowest_recall", sorted(small, key=lambda row: (row["recall"], row["gt_barren_ratio"], row["filename"])), 15),
        ("lowest_iou", sorted(small, key=lambda row: (row["iou"], row["gt_barren_ratio"], row["filename"])), 10),
        ("successful_control", sorted(small, key=lambda row: (-row["iou"], row["gt_barren_ratio"], row["filename"])), 5),
    ]
    for reason, candidates, quota in groups:
        added = 0
        for row in candidates:
            if row["filename"] in used or len(selected) >= limit or added >= quota:
                continue
            row["selection_reason"] = reason
            row["selection_rank"] = added + 1
            selected.append(row)
            used.add(row["filename"])
            added += 1
    return selected
```

- [ ] **Step 4: Run tests and verify GREEN**

Run: `pytest -q tests/test_barren_diagnostic.py`

Expected: all diagnostic tests pass.

### Task 3: Diagnostic CLI and compact visualizations

**Files:**
- Modify: `aic_dino_m2f/diagnostics/barren.py`
- Create: `scripts/analyze_barren_checkpoint.py`
- Modify: `tests/test_barren_diagnostic.py`

**Interfaces:**
- Produces: `render_validation_panel(image_path, target, prediction, output_path) -> None`
- Produces: `render_training_panel(image_path, target, output_path) -> None`
- CLI arguments: `--config`, `--checkpoint`, `--reference-confusion`, `--output`, and test-only `--limit` plus `--allow-partial`.

- [ ] **Step 1: Write failing tests for output safety and visualization dimensions**

```python
from pathlib import Path
from PIL import Image

from aic_dino_m2f.diagnostics.barren import prepare_new_output, render_validation_panel


def test_prepare_new_output_rejects_existing_directory(tmp_path):
    existing = tmp_path / "existing"
    existing.mkdir()
    with pytest.raises(FileExistsError):
        prepare_new_output(existing)


def test_validation_panel_has_four_equal_width_sections(tmp_path):
    image_path = tmp_path / "tile.png"
    Image.new("RGB", (8, 8), color=(10, 20, 30)).save(image_path)
    target = np.zeros((8, 8), dtype=np.uint8)
    prediction = np.zeros((8, 8), dtype=np.uint8)
    output = tmp_path / "panel.png"
    render_validation_panel(image_path, target, prediction, output)
    with Image.open(output) as panel:
        assert panel.size == (32, 8)
```

- [ ] **Step 2: Run tests and verify RED**

Run: `pytest -q tests/test_barren_diagnostic.py`

Expected: import failure for visualization and output functions.

- [ ] **Step 3: Implement output guards and Pillow renderers**

Use a fixed eight-class palette, render semantic labels to RGB, mark missed Barren pixels red and false Barren pixels cyan, concatenate four equal-size panels, and create the new output directory with `mkdir(parents=True, exist_ok=False)`.

- [ ] **Step 4: Implement the CLI orchestration**

The CLI must:

1. load `load_evaluation_runtime`;
2. run `model.eval()` under `torch.inference_mode()`;
3. call `semantic_scores` exactly as the existing validator does;
4. update `ConfusionMatrix8` and append `barren_record` for each filename;
5. require 1,399 samples unless both `--limit` and `--allow-partial` are supplied;
6. require an exact reference-confusion match on production runs;
7. write CSV with `csv.DictWriter` and JSON with `json.dumps`;
8. derive empirical quartiles and group summaries;
9. build a filename-to-index map for selected second-pass rendering;
10. scan training labels and save the 12 smallest Barren-positive training examples.

- [ ] **Step 5: Run diagnostic tests and full existing unit suite**

Run: `pytest -q tests/test_barren_diagnostic.py`

Expected: all diagnostic tests pass.

Run: `pytest -q`

Expected: all project tests pass with no failures.

### Task 4: Deploy and CPU verification

**Files:**
- Upload: `aic_dino_m2f/diagnostics/__init__.py`
- Upload: `aic_dino_m2f/diagnostics/barren.py`
- Upload: `scripts/analyze_barren_checkpoint.py`
- Upload: `tests/test_barren_diagnostic.py`
- Upload: design and plan documents.

- [ ] **Step 1: Upload only the listed files to the server project**

Target root: `/root/autodl-tmp/aic/code3/baseline_v1`.

- [ ] **Step 2: Compile and run server-side CPU tests**

Run: `python -m compileall -q aic_dino_m2f scripts/analyze_barren_checkpoint.py tests/test_barren_diagnostic.py`

Expected: exit code 0.

Run: `pytest -q tests/test_barren_diagnostic.py`

Expected: all diagnostic tests pass without requiring CUDA.

- [ ] **Step 3: Run the entire server-side suite**

Run: `pytest -q`

Expected: all tests pass; GPU-dependent tests may skip only where the existing suite already marks them to skip.

### Task 5: GPU smoke and full Fold 0 diagnostic

**Files:**
- Create remotely: `outputs/diagnostics/barren_epoch034_small_area_v1/`

- [ ] **Step 1: Ask the user to enable the GPU**

Do not run checkpoint inference until `nvidia-smi` confirms a visible GPU.

- [ ] **Step 2: Run an isolated partial smoke diagnostic**

Run with `--limit 8 --allow-partial` into a temporary, uniquely named output directory. Confirm eight per-image rows, a valid confusion matrix, and at least one generated training-label visualization. Remove no files automatically; report the smoke directory path.

- [ ] **Step 3: Run the production diagnostic**

```bash
python scripts/analyze_barren_checkpoint.py \
  --config artifacts/resolved_config.yaml \
  --checkpoint outputs/dinov3_vitl16_m2f_frozen_baseline_v1/checkpoints/best.pth \
  --reference-confusion outputs/dinov3_vitl16_m2f_frozen_baseline_v1/confusion_epoch_034.csv \
  --output outputs/diagnostics/barren_epoch034_small_area_v1
```

Expected: 1,399 samples, exact reference-confusion equality, mIoU `0.8013101193614892`, pixel accuracy `0.905913023383484`, CSV/JSON outputs, at most 30 validation PNGs, and 12 training PNGs.

- [ ] **Step 4: Inspect outputs and report evidence**

Verify file counts, parse every CSV/JSON file, confirm no NaN/Inf values, summarize area-group recall/IoU and complete-miss rate, and visually inspect a representative subset of saved panels before interpreting the small-area hypothesis.
