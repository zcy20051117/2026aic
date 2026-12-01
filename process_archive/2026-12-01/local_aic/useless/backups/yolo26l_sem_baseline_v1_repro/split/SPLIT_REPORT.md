# Dataset Split Report

## 1. Strategy

The 6,996 audited training images are assigned to five fixed folds. Fold 0 is the current Validation set; Folds 1–4 form the current Train set. A plain random split or a single-label stratification would not control Agricultural-heavy images, Vehicle pixel scarcity, rare-class ratio distributions, or Ignore concentration.

The deterministic optimizer uses normalized feature groups for class presence, class pixel mass, nonzero ratio quantile bins for Water/Barren/Agricultural/Vehicle, dominant class, effective-class count, and Ignore. Rare/heavy samples are assigned first by greedy minimum objective increase. Fixed-size cross-fold swaps then reduce the same objective without changing fold sizes. Multiple deterministic starts are compared, and the lowest objective is retained.

## 2. Fold Sizes

| Subset | Images |
|---|---:|
| Whole Dataset | 6,996 |
| Fold 0 | 1,399 |
| Fold 1 | 1,399 |
| Fold 2 | 1,399 |
| Fold 3 | 1,399 |
| Fold 4 | 1,400 |
| Current Train | 5,597 |
| Current Val | 1,399 |

## 3. Class Image Frequency

| Class | Whole Dataset | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---:|---:|---:|---:|---:|---:|
| Ignore | 5.9320% | 5.9328% | 5.9328% | 5.9328% | 5.9328% | 5.9286% |
| Background | 96.8696% | 96.5690% | 96.7834% | 96.9979% | 96.9264% | 97.0714% |
| Building | 65.6375% | 65.6183% | 65.6898% | 65.6183% | 65.6898% | 65.5714% |
| Road | 62.4214% | 62.5447% | 62.4017% | 62.4017% | 62.4732% | 62.2857% |
| Water | 36.2636% | 36.3117% | 36.2402% | 36.2402% | 36.2402% | 36.2857% |
| Barren | 15.6947% | 15.7255% | 15.6540% | 15.7255% | 15.6540% | 15.7143% |
| Vegetation | 87.1069% | 87.0622% | 87.2766% | 86.9192% | 87.2051% | 87.0714% |
| Agricultural | 17.0383% | 17.0836% | 17.0836% | 17.0122% | 17.0122% | 17.0000% |
| Vehicle | 26.3865% | 26.3760% | 26.3760% | 26.3760% | 26.3760% | 26.4286% |

Fold 0 maximum absolute class-frequency deviation from Overall is 0.3007%, for Background.

## 4. Class Pixel Distribution

| Class | Whole Dataset | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---:|---:|---:|---:|---:|---:|
| Ignore | 1.3582% | 1.3632% | 1.3545% | 1.3561% | 1.3591% | 1.3578% |
| Background | 27.6304% | 27.6507% | 27.6277% | 27.6128% | 27.6215% | 27.6395% |
| Building | 18.0284% | 18.0408% | 18.0250% | 18.0298% | 18.0215% | 18.0252% |
| Road | 8.7996% | 8.8020% | 8.7961% | 8.8053% | 8.7960% | 8.7987% |
| Water | 6.2055% | 6.1951% | 6.2123% | 6.2190% | 6.2038% | 6.1975% |
| Barren | 1.8096% | 1.8078% | 1.8098% | 1.8116% | 1.8133% | 1.8055% |
| Vegetation | 28.3889% | 28.3886% | 28.3873% | 28.3896% | 28.3920% | 28.3870% |
| Agricultural | 7.0067% | 6.9794% | 7.0146% | 7.0034% | 7.0208% | 7.0154% |
| Vehicle | 0.7726% | 0.7724% | 0.7727% | 0.7723% | 0.7721% | 0.7734% |

Fold 0 maximum absolute class pixel-ratio deviation from Overall is 0.0273%, for Agricultural. Absolute differences are the primary diagnostic; relative errors are also retained in `split_class_statistics.csv` but can look large for small classes.

## 5. Rare Classes

- **Water:** overall image/pixel frequency 36.2636% / 6.2055%; Train 36.2516% / 6.2082%; Validation 36.3117% / 6.1951%.
- **Barren:** overall image/pixel frequency 15.6947% / 1.8096%; Train 15.6870% / 1.8100%; Validation 15.7255% / 1.8078%.
- **Agricultural:** overall image/pixel frequency 17.0383% / 7.0067%; Train 17.0270% / 7.0135%; Validation 17.0836% / 6.9794%.
- **Vehicle:** overall image/pixel frequency 26.3865% / 0.7726%; Train 26.3891% / 0.7726%; Validation 26.3760% / 0.7724%.

Vehicle remains distinct: its image frequency is not extremely low, but its pixel ratio is the smallest effective-class pixel mass. Agricultural presence is low while its within-image coverage is often large. Water and Barren are controlled by both presence and nonzero-ratio quantile bin.

Rare-class nonzero ratio bins:

| Class | Bin | Overall count | Train count | Val count | Overall share | Train share | Val share |
|---|---:|---:|---:|---:|---:|---:|---:|
| Water | Q1 | 635 | 508 | 127 | 25.03% | 25.04% | 25.00% |
| Water | Q2 | 634 | 507 | 127 | 24.99% | 24.99% | 25.00% |
| Water | Q3 | 634 | 507 | 127 | 24.99% | 24.99% | 25.00% |
| Water | Q4 | 634 | 507 | 127 | 24.99% | 24.99% | 25.00% |
| Barren | Q1 | 275 | 220 | 55 | 25.05% | 25.06% | 25.00% |
| Barren | Q2 | 274 | 219 | 55 | 24.95% | 24.94% | 25.00% |
| Barren | Q3 | 274 | 219 | 55 | 24.95% | 24.94% | 25.00% |
| Barren | Q4 | 275 | 220 | 55 | 25.05% | 25.06% | 25.00% |
| Agricultural | Q1 | 298 | 239 | 59 | 25.00% | 25.08% | 24.69% |
| Agricultural | Q2 | 298 | 238 | 60 | 25.00% | 24.97% | 25.10% |
| Agricultural | Q3 | 298 | 238 | 60 | 25.00% | 24.97% | 25.10% |
| Agricultural | Q4 | 298 | 238 | 60 | 25.00% | 24.97% | 25.10% |
| Vehicle | Q1 | 462 | 369 | 93 | 25.03% | 24.98% | 25.20% |
| Vehicle | Q2 | 461 | 369 | 92 | 24.97% | 24.98% | 24.93% |
| Vehicle | Q3 | 461 | 369 | 92 | 24.97% | 24.98% | 24.93% |
| Vehicle | Q4 | 462 | 370 | 92 | 25.03% | 25.05% | 24.93% |

Quantile edges and duplicate-edge handling are recorded in `split_config.json`. Bin shares above are conditional on that class being present.

## 6. Current Train vs Validation

| Class | Train image freq | Val image freq | Train pixel ratio | Val pixel ratio |
|---|---:|---:|---:|---:|
| Ignore | 5.9317% | 5.9328% | 1.3569% | 1.3632% |
| Background | 96.9448% | 96.5690% | 27.6254% | 27.6507% |
| Building | 65.6423% | 65.6183% | 18.0253% | 18.0408% |
| Road | 62.3906% | 62.5447% | 8.7990% | 8.8020% |
| Water | 36.2516% | 36.3117% | 6.2082% | 6.1951% |
| Barren | 15.6870% | 15.7255% | 1.8100% | 1.8078% |
| Vegetation | 87.1181% | 87.0622% | 28.3890% | 28.3886% |
| Agricultural | 17.0270% | 17.0836% | 7.0135% | 6.9794% |
| Vehicle | 26.3891% | 26.3760% | 0.7726% | 0.7724% |

Ignore comparison:

- Train: 332 images (5.9317%), pixel ratio 1.3569%.
- Validation: 83 images (5.9328%), pixel ratio 1.3632%.

Dominant-class distribution:

| Dominant class | Train | Validation |
|---|---:|---:|
| Background | 28.4438% | 28.5919% |
| Building | 19.6177% | 19.6569% |
| Road | 4.3237% | 4.3603% |
| Water | 4.8597% | 4.8606% |
| Barren | 1.3400% | 1.3581% |
| Vegetation | 31.5348% | 31.6655% |
| Agricultural | 9.8446% | 9.5068% |
| Vehicle | 0.0357% | 0.0000% |

Vehicle is the dominant class in only 2 images in the entire dataset, so this dominant-class category cannot appear in all five folds. Fold 0 contains 0 such images. This does not mean Vehicle is absent: Fold 0 contains 369 Vehicle-present images and its Vehicle pixel ratio is matched to Overall. The unavoidable dominant-class discreteness is not a reason to regenerate the split.

Effective-class-count distribution:

| Effective classes/image | Train | Validation |
|---:|---:|---:|
| 1 | 0.3931% | 0.4289% |
| 2 | 8.6118% | 8.5776% |
| 3 | 26.4070% | 26.4475% |
| 4 | 27.5505% | 27.5911% |
| 5 | 25.3886% | 25.3038% |
| 6 | 8.0758% | 8.0772% |
| 7 | 3.5733% | 3.5740% |

The maximum Validation deviation in rare-bin conditional share is 0.3138%; dominant-class frequency is 0.2702%; effective-class-count frequency is 0.0679%.

## 7. Validation Quality Assessment

**Fold 0 is sufficiently representative for the current fixed validation set.**

- All 6,996 filenames are assigned exactly once: True.
- Fold sizes match 1,399/1,399/1,399/1,399/1,400: True.
- Train and Validation are disjoint and cover all filenames: True.
- Every class, including Ignore, occurs in every fold: True.
- Fold 0 image-frequency maximum absolute difference <=0.5 percentage points: True.
- Fold 0 pixel-ratio maximum absolute difference <=0.5 percentage points: True.
- Fold 0 rare-bin share maximum absolute difference <=3 percentage points: True.

No discrepancy is hidden: signed, absolute, and relative differences for every class/subset are in `split_class_statistics.csv`.

## 8. Reproducibility

- Version: `v1`
- Algorithm: `normalized_multiobjective_greedy_swap_v1`
- Base seed: 42
- Selected start seed: 5087
- Starts: 8
- Swap iterations per start: 60,000
- Validation fold: 0
- Objective weights: `{"class_pixel_mass": 5.0, "class_presence": 4.0, "dominant_class": 1.5, "fold_size": 5.0, "ignore_extra": 2.0, "num_present_classes": 1.0, "rare_ratio_bins": 4.0}`
- Fold 0 focus weight: 0.25
- Dataset Audit CSV SHA-256: `7f6e6a9ad7517b8194c0d3d85a3a7cb7baf520748b7f57890428b5c21a2d82c3`
- Script SHA-256: `6d6003b4940486ddc5275c39edeb0d540986705034e65b55fa45f10467b7c9f4`

The assignment is deterministic for the recorded input hash, script, seed, start count, swap count, and objective settings. No image or mask was copied, moved, renamed, or modified.
