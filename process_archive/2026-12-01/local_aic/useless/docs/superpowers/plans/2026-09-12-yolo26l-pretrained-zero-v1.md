# YOLO26l-sem Pretrained Zero-shot Evaluation v1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and run an auditable, inference-only evaluation of the untouched Cityscapes-pretrained `yolo26l-sem.pt` on all 1399 fixed AIC Fold0 validation images.

**Architecture:** Develop an exact local mirror of `code/zero/`, upload only that directory, and reuse `common.metrics.confusion_from_official` plus `save_metrics` after a fixed name-based source-to-target mapping. Guard all protected inputs by identity, test pure behavior before implementation, stream predictions without retaining all masks, and independently verify all formal artifacts and safety claims.

**Tech Stack:** Python 3.12, PyTorch, Ultralytics 8.4.143, NumPy, pandas, Pillow, OpenCV, PyYAML, matplotlib, pytest, Paramiko upload/remote-exec helpers.

## Global Constraints

- Write remotely only below `/root/autodl-tmp/aic/code/zero/`.
- Use `/root/autodl-tmp/aic/code/models/yolo26l-sem.pt` with required SHA-256 `e4dfbd78b4bd54cbcb984aef035248af7e2559d227dc8fbf41b4f1864bc2cd21`.
- Use `/root/autodl-tmp/aic/splits/v1/val.txt`, exactly 1399 unique names, and fold-assignment SHA-256 `6ce1613e15800f5d8a9ef4bbe46eb0997fd587376a94699d2cce523343d92f0a`.
- Use `imgsz=1024`, device 0, single model, single scale, `augment=False`, TTA disabled, and inference mode.
- Never train, fine-tune, resume, backward, instantiate an optimizer, modify weights, modify official data/split/baseline files, run full Test1, generate a submission, or choose mapping/settings from Fold0 scores.
- Read the fine-tuned comparison from the formal `best_metrics.json`; current verified record is epoch 118 and mIoU 0.8133.
- The server code directory and local workspace are not Git repositories; replace commit steps with local/remote SHA-256 snapshot checkpoints.

---

### Task 1: Freeze Mapping and Add Failing Contract Tests

**Files:**
- Create: `D:\aic\remote_zero\zero_class_mapping.yaml`
- Create: `D:\aic\remote_zero\tests\test_zero_evaluation.py`
- Test target: `D:\aic\remote_zero\evaluate_yolo26l_pretrained_zero.py`

**Interfaces:**
- Consumes: expected Cityscapes source names and AIC official IDs.
- Produces: tests for `load_mapping`, `resolve_mapping`, `map_source_mask`, `per_image_row`, `summarize_metrics`, `validate_formal_names`, `require_contained_output`, and `sha256_file`.

- [ ] **Step 1: Create the immutable mapping YAML**

```yaml
version: yolo26l_sem_pretrained_zero_v1
source_dataset: Cityscapes
target_dataset: AIC UAV semantic segmentation
source_to_aic:
  road: {id: 3, name: Road}
  sidewalk: {id: 1, name: Background}
  building: {id: 2, name: Building}
  wall: {id: 1, name: Background}
  fence: {id: 1, name: Background}
  pole: {id: 1, name: Background}
  traffic light: {id: 1, name: Background}
  traffic sign: {id: 1, name: Background}
  vegetation: {id: 6, name: Vegetation}
  terrain: {id: 1, name: Background}
  sky: {id: 1, name: Background}
  person: {id: 1, name: Background}
  rider: {id: 1, name: Background}
  car: {id: 8, name: Vehicle}
  truck: {id: 8, name: Vehicle}
  bus: {id: 8, name: Vehicle}
  train: {id: 8, name: Vehicle}
  motorcycle: {id: 8, name: Vehicle}
  bicycle: {id: 8, name: Vehicle}
aic_classes_without_direct_source:
  - {id: 4, name: Water}
  - {id: 5, name: Barren}
  - {id: 7, name: Agricultural}
shared_foreground_classes: [Building, Road, Vegetation, Vehicle]
```

- [ ] **Step 2: Write failing tests**

Tests must assert exact 19-name coverage, exact source-ID lookup independent of dictionary order, all source IDs mapping to official IDs 1-8, unsupported AIC IDs never being emitted, `person/rider -> Background`, Ignore=0 exclusion through `common.metrics`, exact per-image confusion accounting, means over four shared foreground classes and five background-plus-shared classes, rejection of duplicate/wrong-count validation names, output containment under `code/zero/outputs`, and SHA calculation on known bytes.

```python
EXPECTED = ["road", "sidewalk", "building", "wall", "fence", "pole",
            "traffic light", "traffic sign", "vegetation", "terrain", "sky",
            "person", "rider", "car", "truck", "bus", "train",
            "motorcycle", "bicycle"]

def test_mapping_is_complete_and_conservative(mapping_path):
    cfg = load_mapping(mapping_path)
    lut, resolved = resolve_mapping({i: n for i, n in enumerate(EXPECTED)}, cfg)
    assert lut.tolist() == [3, 1, 2, 1, 1, 1, 1, 1, 6, 1, 1, 1, 1, 8, 8, 8, 8, 8, 8]
    assert {x["id"] for x in cfg["aic_classes_without_direct_source"]} == {4, 5, 7}
    assert resolved["source_to_aic"]["person"]["name"] == "Background"

def test_mapping_never_emits_unsupported_targets(mapping_path):
    lut, _ = resolve_mapping({i: n for i, n in enumerate(EXPECTED)}, load_mapping(mapping_path))
    pred = map_source_mask(np.arange(19, dtype=np.uint8).reshape(1, 19), lut)
    assert set(np.unique(pred)) <= {1, 2, 3, 6, 8}
    assert not ({4, 5, 7} & set(np.unique(pred)))

def test_ignore_is_excluded_and_metrics_are_exact():
    gt = np.array([[0, 1, 2], [3, 6, 8]], dtype=np.uint8)
    pred = np.array([[8, 1, 1], [3, 6, 8]], dtype=np.uint8)
    cm = confusion_from_official(gt, pred)
    assert cm.sum() == 5
    assert cm[1, 0] == 1
    row = per_image_row("x.png", cm)
    assert row["valid_pixels"] == 5

def test_formal_name_and_output_guards(tmp_path):
    names = [f"{i}.png" for i in range(1399)]
    validate_formal_names(names, formal=True)
    with pytest.raises(ValueError):
        validate_formal_names(names + [names[0]], formal=True)
    root = tmp_path / "zero" / "outputs"
    require_contained_output(root / "run", root)
    with pytest.raises(ValueError):
        require_contained_output(tmp_path / "outside", root)
```

- [ ] **Step 3: Run the focused tests and observe RED**

Run remotely after uploading only mapping/tests:

```bash
. /root/autodl-tmp/aic/code/env.sh
cd /root/autodl-tmp/aic/code
pytest -q zero/tests/test_zero_evaluation.py
```

Expected: collection fails because `zero.evaluate_yolo26l_pretrained_zero` does not yet exist. This is the required RED evidence.

- [ ] **Step 4: Record the test/mapping snapshot**

```bash
sha256sum zero/zero_class_mapping.yaml zero/tests/test_zero_evaluation.py
```

Expected: two hashes saved in the work log; no files outside `zero/` changed.

---

### Task 2: Implement Pure Guards, Mapping, and Metric Summaries

**Files:**
- Create: `D:\aic\remote_zero\__init__.py`
- Create: `D:\aic\remote_zero\evaluate_yolo26l_pretrained_zero.py`
- Modify: `D:\aic\remote_zero\tests\test_zero_evaluation.py`

**Interfaces:**
- `sha256_file(path: Path) -> str`
- `load_mapping(path: Path) -> dict`
- `resolve_mapping(model_names: dict[int, str] | list[str], config: dict) -> tuple[np.ndarray, dict]`
- `map_source_mask(mask: np.ndarray, lut: np.ndarray) -> np.ndarray`
- `validate_formal_names(names: list[str], formal: bool) -> None`
- `require_contained_output(output: Path, root: Path) -> Path`
- `per_image_row(name: str, cm: np.ndarray) -> dict[str, object]`
- `summarize_metrics(cm: np.ndarray) -> dict[str, object]`

- [ ] **Step 1: Add the minimal pure implementation**

Implement SHA-256 streaming, safe YAML loading, exact set equality between actual names and YAML keys, LUT construction by numerical source ID, official-ID validation, name-count/uniqueness checks, resolved-path containment, per-image TP/union/IoU fields, and shared metrics derived from `common.metrics.metrics_from_confusion`.

```python
def map_source_mask(mask: np.ndarray, lut: np.ndarray) -> np.ndarray:
    source = np.asarray(mask)
    if source.size and (source.min() < 0 or source.max() >= len(lut)):
        raise ValueError(f"Source prediction IDs outside 0..{len(lut) - 1}")
    mapped = lut[source.astype(np.int64)]
    if np.any((mapped < 1) | (mapped > 8)):
        raise ValueError("Mapped prediction contains IDs outside 1..8")
    if np.any(np.isin(mapped, [4, 5, 7])):
        raise ValueError("Mapping emitted an AIC class with no direct source")
    return mapped.astype(np.uint8)

def summarize_metrics(cm: np.ndarray) -> dict[str, object]:
    payload = metrics_from_confusion(cm)
    iou = payload["per_class_iou"]
    payload["shared_foreground_classes"] = ["Building", "Road", "Vegetation", "Vehicle"]
    payload["shared_foreground_miou"] = float(np.mean([iou[n] for n in payload["shared_foreground_classes"]]))
    payload["background_plus_shared_miou"] = float(np.mean([iou[n] for n in ["Background", *payload["shared_foreground_classes"]]]))
    payload["confusion_matrix"] = np.asarray(cm, dtype=np.int64).tolist()
    return payload
```

- [ ] **Step 2: Run tests and observe GREEN**

```bash
. /root/autodl-tmp/aic/code/env.sh
cd /root/autodl-tmp/aic/code
pytest -q zero/tests/test_zero_evaluation.py
```

Expected: all focused pure tests pass with zero warnings or failures.

- [ ] **Step 3: Add edge-case tests and refactor**

Add tests for list-style `model.names`, missing/extra source class, source ID 19, zero-union IoU, empty confusion matrix, and symlink/path traversal containment. Refactor only after the suite stays green.

- [ ] **Step 4: Record the green snapshot**

```bash
sha256sum zero/evaluate_yolo26l_pretrained_zero.py zero/tests/test_zero_evaluation.py
```

Expected: hashes recorded and `pytest` remains green.

---

### Task 3: Add Checkpoint Inspection and Streaming Evaluation CLI

**Files:**
- Create: `D:\aic\remote_zero\inspect_pretrained_classes.py`
- Complete: `D:\aic\remote_zero\evaluate_yolo26l_pretrained_zero.py`
- Create: `D:\aic\remote_zero\README.md`

**Interfaces:**
- Inspector CLI: `python zero/inspect_pretrained_classes.py --checkpoint ...`
- Evaluator CLI smoke: `python zero/evaluate_yolo26l_pretrained_zero.py --mode smoke --limit 16 --batch 8`
- Evaluator CLI formal: `python zero/evaluate_yolo26l_pretrained_zero.py --mode formal --batch 8`

- [ ] **Step 1: Add failing CLI/metadata/report tests**

Tests use a small fake model/result only at the inference boundary and real pure mapping/metric code. Assert parser defaults (`imgsz=1024`, device `0`, augment false), required identity constants, final artifact names, exact safety statements, baseline delta sign `zero - fine_tuned`, and rejection of Test1 source paths.

- [ ] **Step 2: Observe RED for missing CLI behavior**

```bash
pytest -q zero/tests/test_zero_evaluation.py -k 'cli or report or metadata or test1'
```

Expected: failures identify missing parser/report/metadata functions rather than syntax/import errors.

- [ ] **Step 3: Implement inspector and evaluator**

The inspector loads `YOLO(checkpoint, task="semantic")`, prints JSON with `checkpoint`, `checkpoint_sha256`, `ultralytics_version`, `task`, `params`, and normalized `source_classes`, and exits nonzero on SHA/task/name mismatch.

The evaluator must:

```python
with torch.inference_mode():
    results = model.predict(
        source=image_paths,
        imgsz=1024,
        batch=batch,
        device="0",
        augment=False,
        verbose=False,
        stream=True,
    )
```

For each result, require `semantic_mask`, map its Cityscapes IDs through the frozen LUT, resize only with `cv2.INTER_NEAREST`, accumulate `confusion_from_official`, add one `per_image_metrics.csv` row, and update CUDA peak-memory/timing measurements. Use `save_metrics(cm, output_dir, extra)` for the official CSV/JSON base, then extend JSON with shared metrics, model metadata, mapping metadata, timing, baseline comparison, protected pre/post hashes, and safety fields. Render `confusion_matrix.png` from the same matrix, dump the resolved YAML, and generate `ZERO_SHOT_REPORT.md` directly from the saved JSON and formal baseline file.

- [ ] **Step 4: Run the complete local-contract suite**

```bash
pytest -q zero/tests/test_zero_evaluation.py
python -m py_compile zero/evaluate_yolo26l_pretrained_zero.py zero/inspect_pretrained_classes.py
grep -RniE 'train\(|backward\(|optimizer|resume|test_1|submission' zero --include='*.py'
```

Expected: tests and compilation pass. Static scan returns only explicit safety guards/messages, never training or submission calls.

- [ ] **Step 5: Write reproducibility README and snapshot**

README includes exact inspect/test/smoke/formal/verify commands, fixed mapping table, official/shared metric distinction, absence of Water/Barren/Agricultural source classes, closed-vocabulary interpretation boundary, and safety constraints. Record SHA-256 for every source/config/test/doc file.

---

### Task 4: Upload, Inspect the Real Checkpoint, and Run Smoke Evaluation

**Files:**
- Upload local `D:\aic\remote_zero\` to remote `/root/autodl-tmp/aic/code/zero/`
- Create remotely: `zero/outputs/smoke/` only during smoke

**Interfaces:**
- Uses the existing authorized Paramiko upload and remote-exec helpers.
- Produces real checkpoint metadata and smoke artifacts without protected writes.

- [ ] **Step 1: Capture protected pre-run evidence**

Hash the original checkpoint, `fold_assignment.csv`, `val.txt`, `official_data_manifest.json`, baseline `best.pt`, and baseline `best_metrics.json`; record train/mask/split file counts and mtimes; confirm no training/Test1 process is active.

- [ ] **Step 2: Upload only the new zero directory**

Use the established upload helper with explicit local-to-remote file mappings. After upload, list remote paths and reject any destination not rooted at `/root/autodl-tmp/aic/code/zero/`.

- [ ] **Step 3: Reproduce RED then GREEN remotely if staging permits**

If the upload process preserved the Task 1 pre-implementation snapshot, run it once and archive the expected import failure. Restore the completed snapshot and run the full suite. If only the completed snapshot is uploaded, retain the locally observed RED transcript and require fresh remote GREEN evidence.

- [ ] **Step 4: Inspect the real checkpoint**

```bash
. /root/autodl-tmp/aic/code/env.sh
cd /root/autodl-tmp/aic/code
python zero/inspect_pretrained_classes.py --checkpoint models/yolo26l-sem.pt
```

Expected: SHA matches `e4df...cd21`, task is semantic, actual `model.names` has exactly the expected 19 Cityscapes classes, parameter count is recorded, and no weight file changes.

- [ ] **Step 5: Run 16-image smoke**

```bash
python zero/evaluate_yolo26l_pretrained_zero.py --mode smoke --limit 16 --batch 8
```

Expected: 16 results, 1024x1024 mapped predictions, legal IDs, unsupported target prediction totals 0, official evaluator output, timing/VRAM recorded, no training behavior, and output confined to `zero/outputs/smoke/`. Only on a real CUDA OOM may batch be changed to 4 before retrying smoke.

- [ ] **Step 6: Recheck protected identities**

Expected: every protected hash/count/mtime matches the pre-run evidence.

---

### Task 5: Run Formal Fold0 and Independently Verify Results

**Files:**
- Create remotely under `zero/outputs/yolo26l_sem_pretrained_zero_v1/`:
  `metrics.json`, `per_class_iou.csv`, `confusion_matrix.csv`, `confusion_matrix.png`, `zero_class_mapping_resolved.yaml`, `per_image_metrics.csv`, `ZERO_SHOT_REPORT.md`, and optional `samples/`.

**Interfaces:**
- Consumes: smoke-approved fixed code/config/batch and 1399-name Fold0.
- Produces: final official/shared metrics, comparison, performance, and safety evidence.

- [ ] **Step 1: Ensure the formal directory is absent or empty**

Resolve the absolute path and require it to equal `/root/autodl-tmp/aic/code/zero/outputs/yolo26l_sem_pretrained_zero_v1`. Do not delete or overwrite an unknown/non-empty directory; stop for investigation instead.

- [ ] **Step 2: Run the formal evaluation exactly once**

```bash
. /root/autodl-tmp/aic/code/env.sh
cd /root/autodl-tmp/aic/code
python zero/evaluate_yolo26l_pretrained_zero.py --mode formal --batch 8
```

Use batch 4 only if smoke established that fixed batch. Do not inspect intermediate Fold0 scores to change mapping or settings.

- [ ] **Step 3: Independently recompute artifact invariants**

Run a separate read-only Python verification command that loads the confusion CSV and metrics JSON, requires shape 8x8 and nonnegative integer counts, recomputes all eight IoUs/mIoU/pixel accuracy/shared means within `1e-12`, checks 1399 unique per-image rows, reconciles per-image valid pixels with the global matrix, checks predicted columns 4/5/7 are zero, verifies readable PNG/YAML/Markdown artifacts, and confirms baseline deltas equal zero-shot minus the live formal baseline values.

- [ ] **Step 4: Run fresh final tests and static safety scans**

```bash
pytest -q zero/tests/test_zero_evaluation.py
python -m py_compile zero/evaluate_yolo26l_pretrained_zero.py zero/inspect_pretrained_classes.py
find zero -type f -print
```

Expected: tests and compilation pass and required files are present. Confirm there is no `submission.zip`, Test1 prediction tree, optimizer state, new checkpoint, or training log under `zero/`.

- [ ] **Step 5: Verify protected post-run state**

Recompute every Task 4 protected hash/count/mtime and compare byte-for-byte. Confirm no active or completed training process was started by this task.

- [ ] **Step 6: Deliver evidence-backed final report**

Report actual checkpoint path/SHA/task/dataset/classes/params; every mapping entry and absent AIC source class; 1399 images/imgsz/batch/VRAM/time/ms per image; all eight IoUs; official and shared mIoUs; full live Baseline v1 comparison; interpretation separating vocabulary mismatch, domain shift, and fine-tuning gain; and the exact five-line safety statement.

---

## Plan Self-Review

- Every prompt-required artifact is owned by Task 3 or Task 5.
- The only remote write root is `code/zero/`.
- Source mapping is frozen before scored inference and cannot be score-tuned.
- Formal comparison reads current server evidence rather than prompt examples.
- RED, GREEN, smoke, formal, independent metric verification, and protected-state verification are distinct checkpoints.
- No plan step trains, touches Test1, mutates weights/data/split/baseline, saves all predictions, or creates a submission.
