# DINOv3 DINO.txt Zero-shot v2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a zero-training AIC Fold0 evaluator around Meta's official DINOv3 ViT-L/16 DINO.txt segmentation implementation.

**Architecture:** Develop and test the code in `D:\aic\dinov3_zero_stage`, then upload only the verified files to `/root/autodl-tmp/aic/code3/zero`. A thin adapter imports the untouched official repository, while a dataset layer and evaluator reuse the existing AIC split and `common.metrics` implementation.

**Tech Stack:** Python 3.12, PyTorch 2.8, torchvision, PyYAML, NumPy, Pillow, Meta DINOv3/DINO.txt.

## Global Constraints

- Do not train, fine-tune, create an optimizer, call backward, derive prototypes from AIC labels, tune prompts from Fold0, run Test1, or modify any model weight.
- Only `/root/autodl-tmp/aic/code3/zero` may receive new experiment code or output.
- Keep `/root/autodl-tmp/aic/code3/models/dinov3-main` and `/root/autodl-tmp/aic/code3/models/dinov3` unchanged.
- Use Fold0 `/root/autodl-tmp/aic/splits/v1/val.txt`, exactly 1399 images.
- Use the official 80 prompt templates and fixed inference values: resize 512, slide 384, stride 192, ImageNet normalization.
- Use the eight class strings from the approved design and the existing `/root/autodl-tmp/aic/code/common/metrics.py` scorer.
- The workspace is not a Git repository; replace commit steps with local/remote SHA manifests and test logs.

---

### Task 1: Configuration and preflight contract

**Files:**
- Create: `D:\aic\dinov3_zero_stage\__init__.py`
- Create: `D:\aic\dinov3_zero_stage\config.yaml`
- Create: `D:\aic\dinov3_zero_stage\preflight.py`
- Test: `D:\aic\dinov3_zero_stage\tests\test_preflight.py`

**Interfaces:**
- Produces: `load_config(path: Path) -> dict`, `sha256_file(path: Path) -> str`, `run_preflight(config: dict, require_cuda: bool) -> dict`.
- Records the exact expected hashes from the approved design.

- [ ] **Step 1: Write failing tests for immutable paths, expected hashes, Fold0 cardinality, and optional CUDA**

```python
def test_preflight_accepts_no_cuda_for_static_mode(tmp_path, monkeypatch):
    cfg = make_fixture_config(tmp_path)
    monkeypatch.setattr(preflight.torch.cuda, "is_available", lambda: False)
    result = preflight.run_preflight(cfg, require_cuda=False)
    assert result["cuda_available"] is False

def test_preflight_rejects_no_cuda_for_inference(tmp_path, monkeypatch):
    cfg = make_fixture_config(tmp_path)
    monkeypatch.setattr(preflight.torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        preflight.run_preflight(cfg, require_cuda=True)
```

- [ ] **Step 2: Run the tests and verify RED**

Run: `python -m pytest D:\aic\dinov3_zero_stage\tests\test_preflight.py -q`

Expected: import failure because `preflight.py` does not yet exist.

- [ ] **Step 3: Implement strict configuration loading and preflight checks**

```python
EXPECTED = {
    "backbone": "8aa4cbddda325040fc78db2c272754af6ebe8ff2c55f6ec4f1964d8890f66035",
    "dinotxt": "a442d8f52a3a7ad715bf6b7d8117fb3a84d54249389b0a13f6956cd0d2eca4f0",
    "bpe": "924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a",
}

def run_preflight(config: dict, require_cuda: bool) -> dict:
    paths = {name: Path(value).resolve() for name, value in config["paths"].items()}
    for name in ("backbone", "dinotxt", "bpe"):
        path = paths[name]
        if not path.is_file():
            raise FileNotFoundError(path)
        actual = sha256_file(path)
        if actual != EXPECTED[name]:
            raise ValueError(f"{name} SHA mismatch: {actual}")
    names = [line.strip() for line in paths["val_list"].read_text(
        encoding="utf-8-sig"
    ).splitlines() if line.strip()]
    if len(names) != 1399 or len(set(names)) != 1399:
        raise ValueError("Fold0 must contain 1399 unique names")
    if any("test1" in part.lower() or "test_1" in part.lower()
           for path in paths.values() for part in path.parts):
        raise ValueError("Test1 path is forbidden")
    cuda_available = torch.cuda.is_available()
    if require_cuda and not cuda_available:
        raise RuntimeError("CUDA is required for smoke/formal inference")
    return {"cuda_available": cuda_available, "fold0_images": len(names)}
```

- [ ] **Step 4: Run preflight tests and verify GREEN**

Run: `python -m pytest D:\aic\dinov3_zero_stage\tests\test_preflight.py -q`

Expected: all Task 1 tests pass.

- [ ] **Step 5: Save a local SHA manifest instead of a Git commit**

Run: `Get-FileHash D:\aic\dinov3_zero_stage\config.yaml,D:\aic\dinov3_zero_stage\preflight.py -Algorithm SHA256`

Expected: one SHA-256 row per file.

### Task 2: Fixed Fold0 dataset and official metric bridge

**Files:**
- Create: `D:\aic\dinov3_zero_stage\aic_dataset.py`
- Test: `D:\aic\dinov3_zero_stage\tests\test_aic_dataset.py`

**Interfaces:**
- Consumes: fixed path configuration from Task 1.
- Produces: `AICFold0Dataset`, `official_to_internal(mask)`, `per_image_metrics(cm)`.

- [ ] **Step 1: Write failing tests for class IDs, Ignore conversion, duplicates, and image/mask pairing**

```python
def test_official_to_internal_excludes_ignore():
    mask = np.array([[0, 1, 8]], dtype=np.uint8)
    converted = official_to_internal(mask)
    np.testing.assert_array_equal(converted, [[255, 0, 7]])

def test_dataset_rejects_duplicate_names(tmp_path):
    val = tmp_path / "val.txt"
    val.write_text("0000.png\n0000.png\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        AICFold0Dataset.from_paths(val, tmp_path, tmp_path, formal=False)
```

- [ ] **Step 2: Run dataset tests and verify RED**

Run: `python -m pytest D:\aic\dinov3_zero_stage\tests\test_aic_dataset.py -q`

Expected: import failure for the missing dataset module.

- [ ] **Step 3: Implement a read-only dataset returning RGB PIL images and uint8 official masks**

```python
CLASS_NAMES = (
    "background", "building", "road", "water",
    "barren land", "vegetation", "agricultural land", "vehicle",
)

def official_to_internal(mask: np.ndarray) -> np.ndarray:
    out = np.full(mask.shape, 255, dtype=np.uint8)
    valid = (mask >= 1) & (mask <= 8)
    out[valid] = mask[valid] - 1
    return out
```

- [ ] **Step 4: Run dataset tests and verify GREEN**

Run: `python -m pytest D:\aic\dinov3_zero_stage\tests\test_aic_dataset.py -q`

Expected: all Task 2 tests pass.

### Task 3: Official DINO.txt inference adapter

**Files:**
- Create: `D:\aic\dinov3_zero_stage\dinotxt_adapter.py`
- Test: `D:\aic\dinov3_zero_stage\tests\test_dinotxt_adapter.py`

**Interfaces:**
- Produces: `ShortSideResize`, `sliding_windows`, `predict_whole`, `predict_slide`, `encode_text_features`, `load_official_dinotxt`.
- `load_official_dinotxt` imports the official hub function after adding only the configured repository root to `sys.path`.

- [ ] **Step 1: Write failing pure-CPU tests for resize geometry, complete window coverage, overlap averaging, and 80 frozen templates**

```python
def test_square_1024_resizes_to_512():
    resize = ShortSideResize(512, InterpolationMode.BICUBIC)
    assert resize(torch.zeros(3, 1024, 1024)).shape == (3, 512, 512)

def test_slide_grid_covers_512_square():
    windows = sliding_windows(512, 512, side=384, stride=192)
    assert windows == [(0, 384, 0, 384), (0, 384, 128, 512),
                       (128, 512, 0, 384), (128, 512, 128, 512)]

def test_templates_are_frozen():
    assert len(PROMPT_TEMPLATES) == 80
    assert PROMPT_TEMPLATES[32] == "a photo of the {0}."
```

- [ ] **Step 2: Run adapter tests and verify RED**

Run: `python -m pytest D:\aic\dinov3_zero_stage\tests\test_dinotxt_adapter.py -q`

Expected: import failure for the missing adapter.

- [ ] **Step 3: Port the official notebook protocol without changing model math**

```python
def load_official_dinotxt(repo, backbone, dinotxt, bpe, device):
    sys.path.insert(0, str(repo))
    from dinov3.hub.dinotxt import dinov3_vitl16_dinotxt_tet1280d20h24l
    model, tokenizer = dinov3_vitl16_dinotxt_tet1280d20h24l(
        weights=str(dinotxt), backbone_weights=str(backbone),
        bpe_path_or_url=str(bpe), check_hash=True,
    )
    model.requires_grad_(False).eval().to(device)
    return model, tokenizer.tokenize
```

Copy `encode_image`, cosine similarity, softmax overlap averaging, and all 80 templates exactly from the server notebook. Allocate tensors on `img.device`, not on a hard-coded CUDA string, so CPU unit tests remain possible.

- [ ] **Step 4: Run adapter tests and verify GREEN**

Run: `python -m pytest D:\aic\dinov3_zero_stage\tests\test_dinotxt_adapter.py -q`

Expected: all Task 3 tests pass without loading checkpoints.

### Task 4: Smoke/formal evaluator and artifacts

**Files:**
- Create: `D:\aic\dinov3_zero_stage\evaluate_zero.py`
- Test: `D:\aic\dinov3_zero_stage\tests\test_evaluate_zero.py`

**Interfaces:**
- Consumes: Tasks 1–3 plus `common.metrics.confusion_from_official`, `metrics_from_confusion`, `save_metrics`.
- Produces: CLI modes `preflight`, `smoke`, `formal` and all output artifacts from the design.

- [ ] **Step 1: Write failing tests for output isolation, exact mIoU arithmetic, non-finite rejection, and formal-size enforcement**

```python
def test_miou_is_arithmetic_mean_of_eight_iou():
    payload = finalize_metrics(np.eye(8, dtype=np.int64))
    assert payload["miou"] == pytest.approx(
        sum(payload["per_class_iou"].values()) / 8
    )

def test_formal_output_is_fixed():
    assert resolve_output("formal", None).name == "dinov3_vitl16_zero_v1"
```

- [ ] **Step 2: Run evaluator tests and verify RED**

Run: `python -m pytest D:\aic\dinov3_zero_stage\tests\test_evaluate_zero.py -q`

Expected: import failure for the missing evaluator.

- [ ] **Step 3: Implement the evaluator with inference-only guards**

```python
with torch.inference_mode():
    text_features = encode_text_features(model, tokenizer, CLASS_NAMES, PROMPT_TEMPLATES, device)
    for image, gt, name in dataset:
        logits = predict_slide(model, transform(image).to(device), text_features, 384, 192)
        logits = F.interpolate(logits[None], gt.shape, mode="bilinear", align_corners=False)[0]
        if not torch.isfinite(logits).all():
            raise RuntimeError(f"Non-finite prediction: {name}")
        pred_internal = logits.argmax(0).cpu().numpy().astype(np.uint8)
        pred_official = pred_internal + 1
        image_cm = confusion_from_official(gt, pred_official)
```

Use deterministic sample indices, update an 8×8 int64 confusion matrix, record per-image metrics, runtime and peak VRAM, and compare protected SHA/tree snapshots before and after.

- [ ] **Step 4: Run evaluator tests and the full CPU suite**

Run: `python -m pytest D:\aic\dinov3_zero_stage\tests -q`

Expected: all tests pass and no checkpoint is loaded.

### Task 5: Documentation and feasibility behavior

**Files:**
- Create: `D:\aic\dinov3_zero_stage\README.md`
- Extend: `D:\aic\dinov3_zero_stage\preflight.py`
- Extend test: `D:\aic\dinov3_zero_stage\tests\test_preflight.py`

**Interfaces:**
- Produces: `ZERO_SHOT_FEASIBILITY_REPORT.md` only when official artifacts cannot support inference.

- [ ] **Step 1: Add a failing test that missing DINO.txt weights produce a factual feasibility report and no metrics**

```python
def test_missing_component_writes_feasibility_not_metrics(tmp_path):
    report = write_feasibility_report(tmp_path, missing=["dinotxt_weights"])
    assert report.name == "ZERO_SHOT_FEASIBILITY_REPORT.md"
    assert not (tmp_path / "metrics.json").exists()
```

- [ ] **Step 2: Run the focused test and verify RED**

Run: `python -m pytest D:\aic\dinov3_zero_stage\tests\test_preflight.py -q`

Expected: failure because `write_feasibility_report` is not defined.

- [ ] **Step 3: Implement the report and exact operator commands**

README commands:

```bash
. /root/autodl-tmp/aic/code/env.sh
cd /root/autodl-tmp/aic/code3
PYTHONPATH=/root/autodl-tmp/aic/code3:/root/autodl-tmp/aic/code \
  python -m zero.evaluate_zero --mode preflight

# Run only after GPU is enabled:
PYTHONPATH=/root/autodl-tmp/aic/code3:/root/autodl-tmp/aic/code \
  CUDA_VISIBLE_DEVICES=0 python -m zero.evaluate_zero --mode smoke --limit 8
```

- [ ] **Step 4: Run the full CPU suite again**

Run: `python -m pytest D:\aic\dinov3_zero_stage\tests -q`

Expected: all tests pass.

### Task 6: Safe upload and server CPU verification

**Files:**
- Create: `D:\aic\upload_code3.py`
- Upload verified staging files to: `/root/autodl-tmp/aic/code3/zero`

**Interfaces:**
- Upload helper accepts only explicit `local_path::zero_relative_path` mappings and refuses destinations outside `/root/autodl-tmp/aic/code3/zero`.

- [ ] **Step 1: Create a constrained uploader based on the existing AIC uploader**

```python
REMOTE_ROOT = PurePosixPath("/root/autodl-tmp/aic/code3/zero")
if relative.is_absolute() or ".." in relative.parts:
    raise ValueError(f"Unsafe upload mapping: {raw}")
```

- [ ] **Step 2: Compile all local Python files**

Run: `python -m compileall -q D:\aic\dinov3_zero_stage D:\aic\upload_code3.py`

Expected: exit code 0.

- [ ] **Step 3: Upload only the explicit files**

Run: `python D:\aic\upload_code3.py D:\aic\ssh2.txt <explicit mappings>`

Expected: every destination begins with `/root/autodl-tmp/aic/code3/zero/`.

- [ ] **Step 4: Run server-side CPU tests and static preflight**

Run:

```bash
. /root/autodl-tmp/aic/code/env.sh
cd /root/autodl-tmp/aic/code3
PYTHONPATH=/root/autodl-tmp/aic/code3:/root/autodl-tmp/aic/code python -m pytest zero/tests -q
PYTHONPATH=/root/autodl-tmp/aic/code3:/root/autodl-tmp/aic/code python -m zero.evaluate_zero --mode preflight
```

Expected: tests pass; preflight verifies all artifacts and reports `cuda_available: false` without treating that as a static-check failure.

- [ ] **Step 5: Stop and ask the user to enable GPU**

Do not execute smoke or formal evaluation until the user confirms GPU resources are enabled.

### Task 7: Deferred GPU smoke and formal gate

**Files:**
- Output after GPU enablement: `/root/autodl-tmp/aic/code3/zero/outputs/`

**Interfaces:**
- Smoke is the only permitted next runtime step; formal remains gated on smoke success.

- [ ] **Step 1: Run 8-image GPU smoke after explicit GPU confirmation**

Run:

```bash
. /root/autodl-tmp/aic/code/env.sh
cd /root/autodl-tmp/aic/code3
PYTHONPATH=/root/autodl-tmp/aic/code3:/root/autodl-tmp/aic/code \
CUDA_VISIBLE_DEVICES=0 python -m zero.evaluate_zero --mode smoke --limit 8
```

Expected: model and tokenizer load, eight 1024×1024 predictions complete, no NaN/Inf or OOM, and safety hashes match before/after.

- [ ] **Step 2: Inspect smoke artifacts and report runtime/VRAM**

Run: inspect `metrics.json`, `runtime.json`, `model_info.json`, and samples; recompute mIoU from the eight IoUs.

Expected: internally consistent outputs. Ask before running the 1399-image formal evaluation.
