# Dataset Audit Report

This report was generated from a full scan of the files listed below. It does not use Test1 labels, pseudo-labels, external data, or modified source data.

## 1. Dataset Overview

- Dataset root: `D:\aic\dataset`
- Resolved train images: `D:\aic\dataset\train\train\images`
- Resolved train masks: `D:\aic\dataset\train\train\masks`
- Resolved Test1 images: `D:\aic\dataset\test_1\images`
- Train image count: 6,996
- Train mask count: 6,996
- Strict same-filename pairs: 6,996
- Test1 image count: 500

The actual training directory contains an extra `train` level: `dataset/train/train/images` and `dataset/train/train/masks`.

## 2. Integrity

- Overall integrity status: **PASS**
- Train images without masks: 0
- Train masks without images: 0
- Corrupt train images: 0
- Corrupt train masks: 0
- Corrupt Test1 images: 0
- Masks containing invalid class IDs: 0
- Train image size distribution: `{'(1024, 1024)': 6996}`
- Train mask size distribution: `{'(1024, 1024)': 6996}`
- Test1 image size distribution: `{'(1024, 1024)': 500}`
- Train image mode distribution: `{'RGB': 6996}`
- Train mask mode distribution: `{'L': 6996}`
- Test1 image mode distribution: `{'RGB': 500}`
- Source metadata unchanged during the run: **True**

Any file-level issue is recorded in `csv/integrity_report.csv`. No source file was rewritten.

## 3. Class Distribution

Percentiles and mean/median ratios in `class_statistics.csv` are computed across images in which that class is present. Overall pixel ratios use all pixels in readable single-channel train masks.

| ID | Class | mIoU | Images | Image ratio | Pixels | Pixel ratio | Mean ratio when present | Median ratio when present |
|---:|---|:---:|---:|---:|---:|---:|---:|---:|
| 0 | Ignore | No | 415 | 5.9320% | 99,632,059 | 1.3582% | 22.8956% | 22.1976% |
| 1 | Background | Yes | 6,777 | 96.8696% | 2,026,922,868 | 27.6304% | 28.5233% | 22.7689% |
| 2 | Building | Yes | 4,592 | 65.6375% | 1,322,537,272 | 18.0284% | 27.4667% | 21.0571% |
| 3 | Road | Yes | 4,367 | 62.4214% | 645,526,498 | 8.7996% | 14.0971% | 9.8586% |
| 4 | Water | Yes | 2,537 | 36.2636% | 455,228,715 | 6.2055% | 17.1123% | 8.3331% |
| 5 | Barren | Yes | 1,098 | 15.6947% | 132,748,857 | 1.8096% | 11.5300% | 4.7090% |
| 6 | Vegetation | Yes | 6,094 | 87.1069% | 2,082,563,464 | 28.3889% | 32.5909% | 26.3819% |
| 7 | Agricultural | Yes | 1,192 | 17.0383% | 514,001,335 | 7.0067% | 41.1233% | 42.4156% |
| 8 | Vehicle | Yes | 1,846 | 26.3865% | 56,676,628 | 0.7726% | 2.9280% | 1.5386% |

Ignore (ID 0) is counted for auditing but excluded from official mIoU. IDs 1–8 are marked as included.

## 4. Class Imbalance

Image-level rarity and pixel-level rarity are different measures. The ordered statistics below make both explicit.

- Vehicle: present in 1,846 images (26.387%) but accounts for 0.77260% of all mask pixels. Its mean share when present is 2.928%.
- Barren: present in 1,098 images (15.695%) but accounts for 1.80959% of all mask pixels. Its mean share when present is 11.530%.
- Water: present in 2,537 images (36.264%) but accounts for 6.20555% of all mask pixels. Its mean share when present is 17.112%.
- Agricultural: present in 1,192 images (17.038%) but accounts for 7.00672% of all mask pixels. Its mean share when present is 41.123%.
- Road: present in 4,367 images (62.421%) but accounts for 8.79963% of all mask pixels. Its mean share when present is 14.097%.
- Building: present in 4,592 images (65.638%) but accounts for 18.02844% of all mask pixels. Its mean share when present is 27.467%.
- Background: present in 6,777 images (96.870%) but accounts for 27.63042% of all mask pixels. Its mean share when present is 28.523%.
- Vegetation: present in 6,094 images (87.107%) but accounts for 28.38890% of all mask pixels. Its mean share when present is 32.591%.

Vehicle is present in 1,846 images (26.3865%) and occupies 0.772599% of all mask pixels. When present, its mean image share is 2.9280% and median share is 1.5386%. This distinguishes its image frequency from its much smaller pixel footprint.

Agricultural is present in 1,192 images (17.0383%), occupies 7.0067% of all pixels, and averages 41.1233% when present. This supports the pattern “less frequent but spatially large when present”.

Water is present in 2,537 images (36.2636%), occupies 6.2055% of all pixels, and averages 17.1123% when present. This supports a “less frequent but spatially large when present” pattern.

Barren is present in 1,098 images (15.6947%), occupies 1.8096% of all pixels, and averages 11.5300% when present. It is rare at both image and pixel level, although less pixel-sparse than Vehicle when it occurs.

## 5. Object / Region Scale

Components use 8-connectivity. Background and Ignore are excluded.

| Class | Components | Median area | P90 | P95 | P99 | Max area |
|---|---:|---:|---:|---:|---:|---:|
| Building | 38,224 | 4,454.00 | 49,846.90 | 190,443.55 | 681,140.70 | 1,022,832.00 |
| Road | 20,832 | 5.00 | 106,059.70 | 203,329.70 | 447,127.81 | 1,001,373.00 |
| Water | 7,525 | 11,339.00 | 146,583.80 | 378,383.20 | 810,624.84 | 1,048,576.00 |
| Barren | 3,564 | 6,563.50 | 93,167.50 | 184,465.50 | 537,161.50 | 1,044,755.00 |
| Vegetation | 45,698 | 939.00 | 114,795.20 | 302,942.40 | 748,016.66 | 1,048,576.00 |
| Agricultural | 6,459 | 19,515.00 | 239,301.80 | 386,778.00 | 729,153.82 | 1,039,694.00 |
| Vehicle | 10,873 | 3,294.00 | 11,809.00 | 15,765.40 | 37,157.28 | 268,691.00 |

The component CSV contains one row per region with area, bounding box, and fill ratio. Vehicle deserves special handling in later modeling because its component-area distribution can be compared directly with all other foreground categories here.

- Agricultural has the largest median component area in the full scan, while Water is also dominated by relatively large regions.
- Vehicle has a median component area of 3,294 pixels, but P10 is 1 pixel and P25 is 8 pixels. This very small lower tail is important even though vehicle-dense parking/bus patches raise its median.
- Road has a 5-pixel median but a P90 above 100,000 pixels. Vegetation shows a similarly broad span. The raw 8-connected regions therefore include both tiny fragments and very large structures; one-pixel components may reflect narrow boundaries, annotation fragments, or noise and should not automatically be treated as physical objects.

## 6. Per-image Distribution

`dominant_class` is selected from effective classes 1–8; Ignore never becomes the dominant class. `num_present_classes` also covers IDs 1–8.

- Effective classes per image: mean 4.074, median 4.0.
- Count distribution: 1 classes: 28 images, 2 classes: 602 images, 3 classes: 1848 images, 4 classes: 1928 images, 5 classes: 1775 images, 6 classes: 565 images, 7 classes: 250 images.
- Nearly pure Background patches (Background ratio >=95%): 15.
- Background ratio >=99%: 4.
- Ignore appears in 415 images (5.9320%) and occupies 1.3582% of all pixels.
- The ten highest-Ignore masks are `2430.png` (53.4052%), `6377.png` (53.4018%), `0599.png` (53.3991%), `5024.png` (53.3931%), `3847.png` (53.3598%), `4947.png` (53.3108%), `4925.png` (53.0667%), `5886.png` (52.8016%), `4170.png` (52.7600%), and `1858.png` (52.6038%). The full set is recoverable from `per_image_statistics.csv`.

Patches dominated by each effective class:

| Class | >50% patches | >70% patches | >90% patches |
|---|---:|---:|---:|
| Background | 1,275 | 397 | 29 |
| Building | 931 | 373 | 17 |
| Road | 149 | 46 | 2 |
| Water | 264 | 119 | 10 |
| Barren | 54 | 14 | 3 |
| Vegetation | 1,683 | 811 | 64 |
| Agricultural | 505 | 237 | 24 |
| Vehicle | 0 | 0 | 0 |

## 7. Class Co-occurrence

The probability matrix is oriented as `P(column class present | row/condition class present)`. Diagonal values are 1 for classes that occur.

Highest pair counts:

- Background + Vegetation: 5,889 images.
- Background + Building: 4,583 images.
- Background + Road: 4,206 images.
- Building + Vegetation: 3,879 images.
- Road + Vegetation: 3,780 images.
- Building + Road: 3,058 images.
- Background + Water: 2,489 images.
- Water + Vegetation: 2,042 images.
- Background + Vehicle: 1,823 images.
- Vegetation + Vehicle: 1,777 images.

Highest directional conditional probabilities:

- P(Background present | Building present) = 99.80%.
- P(Background present | Agricultural present) = 99.50%.
- P(Background present | Vehicle present) = 98.75%.
- P(Background present | Barren present) = 98.45%.
- P(Background present | Water present) = 98.11%.
- P(Background present | Vegetation present) = 96.64%.
- P(Background present | Road present) = 96.31%.
- P(Vegetation present | Vehicle present) = 96.26%.
- P(Water present | Agricultural present) = 91.28%.
- P(Vegetation present | Background present) = 86.90%.

Ignoring Background to expose scene relationships, the largest foreground pair counts are Building–Vegetation (3,879), Road–Vegetation (3,780), and Building–Road (3,058). Strong directional relations include P(Vegetation | Vehicle) = 96.26% and P(Water | Agricultural) = 91.28%; these are presence relationships, not causal statements.

## 8. Train vs Test1 Domain Characteristics

Only image statistics are compared. No Test1 class distribution or ground truth is claimed.

- `rgb_mean_r`: Train mean 102.891, Test1 mean 96.391, standardized difference -0.202 (small).
- `rgb_mean_g`: Train mean 104.913, Test1 mean 99.992, standardized difference -0.175 (very small).
- `rgb_mean_b`: Train mean 97.081, Test1 mean 94.238, standardized difference -0.102 (very small).
- `overall_brightness`: Train mean 103.918, Test1 mean 98.811, standardized difference -0.178 (very small).
- `contrast`: Train mean 38.842, Test1 mean 37.760, standardized difference -0.098 (very small).
- `saturation_mean`: Train mean 0.205, Test1 mean 0.224, standardized difference +0.219 (small).

Standardized differences are descriptive effect sizes across per-image statistics, not hypothesis tests. Manual review of the fixed-seed contact sheets shows substantial within-split variation in scene type, apparent flight altitude/scale, orientation, and tone. A small number of sampled Train and Test1 tiles also show black no-data/border regions. This is direct visual evidence of heterogeneous imagery; attributing it to particular data sources or asserting a specific source mixture remains an inference.

All reported mean shifts are small in standardized magnitude (largest absolute value among all recorded metrics: 0.227). On these global image-level descriptors, the audit does **not** find a large overall Train/Test1 shift. Local scene-mixture differences may still exist and are not ruled out by global means.

## 9. Important Findings

- The integrity result above is based on every source file, not a sample.
- Pixel imbalance is substantial when the smallest effective-class pixel ratio is compared with the largest; see the exact ratios in Section 3.
- Vehicle rarity must be treated at two levels: 26.3865% image frequency versus 0.772599% pixel frequency.
- Region scales span from small connected components to very large contiguous regions; exact quantiles are in `component_summary.csv`.
- Train/Test1 image-domain differences should be judged from both standardized statistics and the two random contact sheets. Any multi-source conclusion remains an inference.

## 10. Implications for Validation Split

- Preserve rare-class coverage at the image level, especially Vehicle and other low-frequency classes.
- Balance splits using per-image class ratios, not presence flags alone, because Agricultural and Water can occupy large fractions when present.
- Consider grouping visually similar or source-like images before splitting if later duplicate/source analysis identifies leakage risk.
- Compare train/validation image-domain statistics so validation does not accidentally represent only one visual domain.
- No split was created by this audit.

## 11. Implications for Model Training

- Use imbalance-aware sampling or losses only after checking both image frequency and pixel frequency; they call for different interventions.
- Retain sufficient output resolution or multi-scale features for small Vehicle components.
- Large contiguous regions and tiny objects coexist, supporting multi-scale training and evaluation diagnostics.
- Train/Test1 color and contrast differences support testing conservative domain-robust preprocessing, without using Test1 labels or pseudo-labels.
- This audit did not train a model or choose a final architecture.

## Validation Checks

- Sum of class pixel counts equals analyzed mask pixels: **True** (7,335,837,696 vs 7,335,837,696).
- Maximum absolute per-image class-ratio sum error: 0.000e+00.
- All per-image class ratios sum to 1 within tolerance: **True**.
- Generated output files checked: 31.
