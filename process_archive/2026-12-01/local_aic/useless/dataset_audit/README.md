# Dataset Audit

This directory contains a reproducible, read-only audit of the UAV semantic-segmentation dataset. The program never writes to `../dataset`; every generated file is placed under `outputs/` beside the script.

## Requirements

- Python 3.10+
- `numpy`
- `pandas`
- `Pillow`
- `opencv-python`
- `matplotlib`
- `tqdm`

The current project environment already provides these dependencies.

## Run

From `aic/dataset_audit`:

```bash
python audit_dataset.py --components vehicle
```

This is the practical default and fully scans every train mask and every Train/Test1 image. It performs connected-component analysis only for Vehicle.

For the complete 8-connectivity component scan of Building, Road, Water, Barren, Vegetation, Agricultural, and Vehicle:

```bash
python audit_dataset.py --components all
```

To skip connected components while retaining all pixel-, image-, co-occurrence-, integrity-, and domain-level statistics:

```bash
python audit_dataset.py --components none
```

The full component mode is the expensive stage because it can run up to seven binary connected-component passes per 1024×1024 mask. Its actual runtime depends on CPU and storage. Progress bars are shown for the full mask and image scans; the analysis is never silently sampled.

## Input paths

The script starts from `../dataset` and detects the actual directories. In this project it resolves:

- Train images: `../dataset/train/train/images`
- Train masks: `../dataset/train/train/masks`
- Test1 images: `../dataset/test_1/images`

Explicit overrides are available:

```bash
python audit_dataset.py --dataset-root ../dataset --train-images PATH --train-masks PATH --test1-images PATH --components all
```

All resolved input directories must remain below `--dataset-root`.

## Outputs

`outputs/csv/` contains:

- `integrity_report.csv`: one row per source file, including readability, dimensions, mode, pairing, and invalid mask IDs.
- `class_statistics.csv`: class image/pixel frequencies and per-present-image ratio quantiles.
- `per_image_statistics.csv`: exact per-mask pixel counts and ratios used for later split design.
- `class_cooccurrence_counts.csv`: image-level co-occurrence counts for IDs 1–8.
- `class_cooccurrence_probability.csv`: `P(column present | row/condition present)`.
- `component_statistics.csv`: one row per selected foreground connected component.
- `component_summary.csv`: component-area summaries and quantiles by analyzed class.
- `train_image_statistics.csv` and `test1_image_statistics.csv`: per-image color, brightness, contrast, saturation, hue, and edge statistics.
- `train_test1_distribution_summary.csv`: Train/Test1 aggregate differences and standardized mean differences.

`outputs/plots/` contains class-frequency, pixel-distribution, co-occurrence, component-scale, and Train/Test1 distribution plots.

`outputs/samples/` contains fixed-seed contact sheets. They use resized copies in the output only; official source images are never changed.

`outputs/audit_summary.json` contains machine-readable overview, integrity, class, per-image, component, domain, validation, and output-inventory data.

`outputs/DATASET_AUDIT_REPORT.md` is the generated human-readable report based on the current scan.

## Metric definitions

- `image_ratio`: images containing at least one pixel of the class divided by the number of train images.
- `pixel_ratio`: class pixels divided by all pixels in readable single-channel train masks.
- Ratio quantiles in `class_statistics.csv`: calculated only across images where the class is present.
- `num_present_classes`: count of effective IDs 1–8 in a mask. Ignore is excluded.
- `dominant_class`: largest effective class (IDs 1–8). Ignore cannot be dominant.
- Connected components: 8-connectivity; Background and Ignore are excluded.
- `component_area_ratio`: component pixels divided by the full mask area.
- `component_fill_ratio`: component pixels divided by its axis-aligned bounding-box area.
- `overall_brightness`: Rec. 709 weighted RGB mean on a 0–255 scale.
- `contrast`: grayscale pixel standard deviation (RMS contrast) on a 0–255 scale.
- Saturation: OpenCV HSV saturation normalized to 0–1.
- `edge_density`: fraction of pixels selected by Canny thresholds 100/200.
- `standardized_mean_difference`: Test1 mean minus Train mean divided by their pooled per-image standard deviation.

Mask IDs are fixed as: 0 Ignore, 1 Background, 2 Building, 3 Road, 4 Water, 5 Barren, 6 Vegetation, 7 Agricultural, and 8 Vehicle. Ignore is audited but marked `official_miou_included=False`.

## Reproducibility and validation

- Fixed default seed: 42.
- Files are processed one at a time rather than loaded into RAM together.
- The script reconciles the class pixel total to all analyzed mask pixels.
- It verifies every per-image class-ratio sum is 1 within numerical tolerance.
- It compares dataset file count, size, and nanosecond modification time before and after the run to detect any accidental source change.
- Existing output files are replaced on rerun; official dataset files are not.
