# Barren Error Analysis v1 Design

## Goal

Use the frozen YOLO26l-sem Baseline v1 `best.pt` to rerun the complete fixed Fold0 validation set and produce an auditable offline diagnosis of the low Barren IoU without training, Test1 inference, pseudo-labeling, or mutation of the baseline, split, or official data.

## Confirmed identity

- Server project: `/root/autodl-tmp/aic/code` on the host referenced only by `D:\aic\ssh2.txt`.
- Checkpoint: `outputs/train/yolo26l_sem_baseline_v1/weights/best.pt`, SHA-256 `0d97be6fb3b8bea7cdf2c022b960bbbc9c89b4db4689a75ed8b4e1451eb30074`.
- Split: `/root/autodl-tmp/aic/splits/v1`, Fold0 `val.txt` contains 1399 unique names; assignment SHA-256 `6ce1613e15800f5d8a9ef4bbe46eb0997fd587376a94699d2cce523343d92f0a`.
- Recorded metrics: overall mIoU `0.80734`, Barren IoU `0.5058454275`.
- Official IDs are Ignore=0 and classes 1..8; YOLO predictions 0..7 are converted with the existing `yolo_to_official`; Barren official ID is 5.

## Architecture and data flow

Add an isolated `analysis` package plus tests. `barren_metrics.py` contains pure, unit-tested aggregation, binning, ranking, and report-table logic. `analyze_barren_errors.py` validates immutable inputs, runs `YOLO(..., task="semantic").predict` once over all 1399 Fold0 images at 1024, batch 8, no augmentation/TTA, resizes semantic IDs with nearest-neighbor only when required, saves each official-ID prediction as a PNG under the analysis output, and accumulates the existing official 8x8 confusion matrix.

After inference, the runner writes stable CSV/JSON artifacts, selects 50 worst-IoU, 50 highest-FN, 50 highest-FP, and 25 best-IoU cases, renders a single canonical 4-panel JPEG per deduplicated image, copies it into every applicable review group, and creates paginated contact sheets. It also computes simple RGB brightness, contrast, and saturation features for GT-Barren images, but treats correlations as descriptive rather than causal.

## Metric and selection policy

- All `GT==0` pixels are excluded before every TP/FP/FN or confusion calculation.
- Zero denominators return numeric `0.0`; presence flags preserve the distinction between absence and failure.
- Global Barren TP/FP/FN come from row/column 4 of the accumulated official 8x8 matrix. The observed fused/batched inference result differs from the frozen training-validator result by `5.42e-5`; the acceptance tolerance is therefore `1e-4`, tight enough to reject mapping errors while allowing this measured boundary-pixel variance.
- Area bins are `(0,1%]`, `(1%,5%]`, `(5%,20%]`, `(20%,50%]`, `(50%,100%]`, each GT-Barren image appearing exactly once.
- Stable tie-breaking is filename ascending after the primary numeric sort.
- “Small-area is harder” is reported only when the pixel-weighted IoU for `(0,1%]` and `(1%,5%]` is lower than all bins above 5%; otherwise the report states that the evidence does not support a clear monotonic small-area effect.

## Outputs and safety

All generated content lives under `code/outputs/analysis/barren_error_v1/`, including raw prediction PNGs, required tables, JSON summary, review panels/group folders, contact sheets, and `BARREN_ERROR_ANALYSIS_REPORT.md`. The runner refuses checkpoint/split hash mismatches, duplicate/missing validation names, non-1024 GT, illegal IDs, output paths outside the fixed analysis root, and a non-empty output directory unless `--overwrite` is explicitly supplied. It never imports or invokes training or Test1 entry points.

## Verification

Pure unit tests cover mapping/Ignore behavior, TP/FP/FN, zero denominators, confusion accounting, area boundaries, stable group selection, and deduplication. A one-image smoke run verifies model-result extraction without writing to official data. The formal run is accepted only after a separate verifier checks all required files, 1399 CSV rows and predictions, hashes, aggregate identities, bin coverage, group sizes, readable images/contact sheets, exact Barren IoU agreement, and unchanged checkpoint/split/official-data manifests.
