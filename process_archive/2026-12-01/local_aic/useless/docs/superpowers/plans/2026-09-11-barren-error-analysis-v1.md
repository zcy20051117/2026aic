# Barren Error Analysis v1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and run a reproducible, read-only Fold0 Barren error analysis for the frozen YOLO26l-sem Baseline v1.

**Architecture:** Keep pure metric/ranking logic separate from Ultralytics inference and rendering. Run one complete fixed-order inference pass, save official-ID predictions under an isolated output root, aggregate with the project’s existing label and confusion helpers, then generate review artifacts and a fact/inference-separated report.

**Tech Stack:** Python 3.12, PyTorch 2.8, Ultralytics 8.4.143, NumPy, pandas, Pillow, OpenCV, tqdm, pytest.

## Global Constraints

- Use only the `ssh2.txt` server; never print or copy credentials.
- Never train/resume, modify baseline code/weights/data/split, run Test1, produce a submission, or create pseudo-labels.
- Require checkpoint SHA `0d97be6fb3b8bea7cdf2c022b960bbbc9c89b4db4689a75ed8b4e1451eb30074` and split SHA `6ce1613e15800f5d8a9ef4bbe46eb0997fd587376a94699d2cce523343d92f0a`.
- Require exactly 1399 unique Fold0 names and 1024x1024 predictions/GT.
- Write only below `/root/autodl-tmp/aic/code/outputs/analysis/barren_error_v1` plus the new isolated `analysis/` and `tests/` files.
- Both local and remote project directories are non-Git; retain specs, logs, hashes, and before/after integrity checks instead of commits.

---

### Task 1: Pure Barren metric and ranking core

**Files:**
- Create: `analysis/__init__.py`
- Create: `analysis/barren_metrics.py`
- Create: `tests/test_barren_analysis.py`

- [ ] Write pytest cases with tiny official-ID arrays that assert Ignore exclusion, exact TP/FP/FN, `0.0` zero-denominator policy, both confusion directions, all five bin boundaries, deterministic top-k ordering, and multi-group deduplication.
- [ ] Run `pytest -q tests/test_barren_analysis.py` and confirm import/test failures before implementation.
- [ ] Implement focused pure functions: `safe_divide`, `per_image_record`, `barren_confusion_tables`, `assign_area_bin`, `area_bin_statistics`, and `select_review_groups`.
- [ ] Re-run the test file and require zero failures.

### Task 2: Validated inference and artifact runner

**Files:**
- Create: `analysis/analyze_barren_errors.py`
- Extend: `tests/test_barren_analysis.py`

- [ ] Add failing tests for identity validation, output containment, required 1399-count checks, and aggregate consistency.
- [ ] Implement CLI arguments `--model`, `--output`, `--batch`, `--device`, `--limit`, and `--overwrite`, with formal defaults fixed to the confirmed baseline.
- [ ] Reuse `common.paths`, `common.labels.yolo_to_official`, and `common.metrics.confusion_from_official`; run `torch.inference_mode()` and Ultralytics streaming prediction at `imgsz=1024`, `augment=False`.
- [ ] Save official-ID prediction PNGs, per-image rows, global confusion tables, pair summary, area-bin statistics, visual statistics, summary JSON, and run metadata with hashes/configuration.
- [ ] Run unit tests and `python analysis/analyze_barren_errors.py --limit 1 --output outputs/analysis/barren_error_v1_smoke --overwrite`; require a readable prediction and internally consistent metrics, then remove only that explicitly named smoke output.

### Task 3: Review panels, contact sheets, and report

**Files:**
- Modify: `analysis/analyze_barren_errors.py`
- Extend: `tests/test_barren_analysis.py`

- [ ] Add failing tests for panel dimensions/readability, review CSV flags, and contact-sheet pagination.
- [ ] Render canonical 4-panel images using one fixed palette for GT/prediction and green/red/blue overlays for Barren TP/FN/FP; annotate every required metric and dominant confusion class.
- [ ] Populate `worst_iou`, `highest_fn`, `highest_fp`, and `best_iou`, generate paginated contact sheets, and write `manual_review_priority.csv` with group flags.
- [ ] Generate the Chinese Markdown report with separate sections for directly measured facts, numerical inferences, and visual questions requiring manual review.
- [ ] Run the full unit suite and require zero failures.

### Task 4: Full Fold0 execution and independent acceptance

**Files:**
- Create during execution: `outputs/analysis/barren_error_v1/**`

- [ ] Record pre-run hashes/counts for `best.pt`, split assignment, official images/masks, and absence of Test1/training processes.
- [ ] Run `python analysis/analyze_barren_errors.py --batch 8 --device 0` to completion and preserve stdout/stderr in the analysis output.
- [ ] Run an independent validation command that checks: 1399 per-image rows and predictions; nonnegative TP/FP/FN; confusion totals; Barren row/column reconciliation; exact area-bin coverage; expected group maxima; readable panels/contact sheets; and global Barren IoU within the evidence-backed `1e-4` tolerance of `0.5058454275131226`.
- [ ] Recompute checkpoint/split/data hashes/counts and confirm they match pre-run values; confirm no training/Test1/submission artifacts were created.
- [ ] Read the generated CSV/JSON/report and manually inspect representative contact sheets before reporting conclusions; label any visual interpretation as manual evidence rather than program fact.
