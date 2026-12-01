# Barren Small-Area Checkpoint Diagnostic Design

## Goal

Evaluate the frozen Fold 0 validation set with the epoch 34 `best.pth` checkpoint, quantify how Barren accuracy changes with ground-truth area, and save a compact set of representative small-area examples without changing the model or training outputs.

## Scope and safety

- Load `/root/autodl-tmp/aic/code3/baseline_v1/outputs/dinov3_vitl16_m2f_frozen_baseline_v1/checkpoints/best.pth` in evaluation mode.
- Use the configured immutable Fold 0 list containing 1,399 images.
- Reuse the existing model construction, checkpoint metadata checks, preprocessing, semantic postprocessing, class mapping, and query chunking.
- Do not train, update parameters, load optimizer state, overwrite checkpoints, or overwrite the original epoch output directory.
- Create a separate diagnostic output directory and fail if that directory already exists.

## Architecture

Add `scripts/analyze_barren_checkpoint.py` as a thin diagnostic entry point. Pure helper functions will calculate per-image Barren counts and metrics, assign area groups, rank representative samples, and create deterministic four-panel visualizations. The GPU loop will reuse `load_evaluation_runtime` and `semantic_scores` so its predictions match the existing validator.

The diagnostic uses two passes:

1. Run all 1,399 validation images once, accumulate the global confusion matrix, and write one per-image record per sample.
2. Rank Barren-positive images from the first-pass table, then run only the selected sample indices again to create visualizations.

The second pass is limited to at most 30 validation images and avoids storing all prediction masks.

## Metrics and grouping

For each validation image, record:

- filename and valid pixel count;
- ground-truth and predicted Barren pixels and ratios;
- Barren TP, FP, FN, precision, recall, and IoU;
- the dominant predicted class among missed Barren pixels.

Among images with nonzero ground-truth Barren pixels, define area groups from empirical quartiles of `gt_barren_ratio`: `small`, `medium-small`, `medium-large`, and `large`. Preserve the numerical quartile boundaries in the summary JSON so the grouping is reproducible.

For each area group, report image count, total GT Barren pixels, micro precision, micro recall, micro IoU, mean per-image IoU, and complete-miss rate. A complete miss means an image contains GT Barren but has zero true-positive Barren pixels.

## Selected visualizations

Restrict the candidate pool to the `small` area group. Select and deduplicate up to 30 validation images:

- up to 15 with the lowest Barren recall;
- up to 10 with the lowest Barren IoU not already selected;
- up to 5 successful controls with the highest Barren IoU not already selected.

Each PNG contains the RGB image, ground-truth semantic mask, epoch 34 prediction, and an error overlay emphasizing missed Barren and false Barren pixels. Filenames include selection reason, rank, original stem, ground-truth Barren ratio, recall, and IoU.

Separately scan training labels on CPU, rank images by nonzero Barren ratio, and save 12 smallest examples as RGB-plus-ground-truth visualizations. No training-set inference is performed.

## Outputs

The new output directory contains:

- `metrics.json`: global metrics, checkpoint metadata, and validation duration;
- `confusion.csv`: raw 8-by-8 global pixel confusion matrix;
- `per_image_barren_metrics.csv`: one row per validation image;
- `barren_area_group_summary.csv`: metrics by empirical area quartile;
- `selection_manifest.csv`: selected validation examples and selection reasons;
- `visualizations/`: at most 30 validation four-panel PNGs;
- `train_small_barren_manifest.csv`: 12 smallest Barren-positive training samples;
- `train_small_barren/`: RGB-plus-label PNGs for those training samples.

## Correctness and failure handling

- Require exactly 1,399 validation samples and reject any alternate split.
- Verify the new global confusion matrix exactly matches `confusion_epoch_034.csv`; fail on any pixel difference.
- Verify global mIoU and pixel accuracy match the saved epoch 34 values within numerical tolerance.
- Handle zero denominators with explicit zero metrics rather than NaN.
- Check that every selected filename belongs to the configured split and every image/mask pair exists.
- Use tqdm for both the full validation pass and selected-image rendering.

## Testing

Add unit tests for per-image TP/FP/FN calculations, zero-Barren handling, empirical quartile grouping, group aggregation, deterministic deduplicated selection, and output-name safety. Run the existing project test suite after the new tests. Before full Fold 0 execution, run the script against a small validation limit in a temporary diagnostic directory; the production invocation does not permit a limit and must process all 1,399 samples.
