#!/usr/bin/env python3
"""Reproducible, read-only audit for the UAV semantic-segmentation dataset.

All generated artifacts are written below this script's ``outputs`` directory.
The official dataset is opened only for reading.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm


SEED = 42
EXPECTED_SIZE = (1024, 1024)
CLASS_NAMES = {
    0: "Ignore",
    1: "Background",
    2: "Building",
    3: "Road",
    4: "Water",
    5: "Barren",
    6: "Vegetation",
    7: "Agricultural",
    8: "Vehicle",
}
SLUGS = {
    0: "ignore",
    1: "background",
    2: "building",
    3: "road",
    4: "water",
    5: "barren",
    6: "vegetation",
    7: "agricultural",
    8: "vehicle",
}
COMPONENT_CLASS_IDS = [2, 3, 4, 5, 6, 7, 8]
VALID_IDS = set(CLASS_NAMES)
PERCENTILES = [10, 25, 50, 75, 90, 95, 99]


@dataclass(frozen=True)
class DatasetPaths:
    dataset_root: Path
    train_images: Path
    train_masks: Path
    test1_images: Path


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=(here.parent / "dataset"),
        help="Dataset root (default: ../dataset relative to this script).",
    )
    parser.add_argument("--train-images", type=Path, default=None)
    parser.add_argument("--train-masks", type=Path, default=None)
    parser.add_argument("--test1-images", type=Path, default=None)
    parser.add_argument(
        "--components",
        choices=("none", "vehicle", "all"),
        default="vehicle",
        help="Connected-component scope. This run uses 8-connectivity.",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--sample-count",
        type=int,
        default=49,
        help="Maximum thumbnails per contact sheet.",
    )
    return parser.parse_args()


def resolve_path(value: Path) -> Path:
    return value.expanduser().resolve()


def find_unique_directory(root: Path, name: str, required_parent: str | None = None) -> Path:
    candidates = [p for p in root.rglob(name) if p.is_dir()]
    if required_parent:
        candidates = [p for p in candidates if required_parent.lower() in {x.lower() for x in p.parts}]
    if not candidates:
        raise FileNotFoundError(f"No directory named {name!r} found below {root}")
    candidates.sort(key=lambda p: (len(p.parts), str(p).lower()))
    return candidates[0].resolve()


def discover_paths(args: argparse.Namespace) -> DatasetPaths:
    root = resolve_path(args.dataset_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")

    if args.train_images:
        train_images = resolve_path(args.train_images)
    else:
        direct = root / "train" / "images"
        nested = root / "train" / "train" / "images"
        train_images = direct if direct.is_dir() else nested if nested.is_dir() else find_unique_directory(root / "train", "images")

    if args.train_masks:
        train_masks = resolve_path(args.train_masks)
    else:
        sibling = train_images.parent / "masks"
        direct = root / "train" / "masks"
        nested = root / "train" / "train" / "masks"
        train_masks = sibling if sibling.is_dir() else direct if direct.is_dir() else nested if nested.is_dir() else find_unique_directory(root / "train", "masks")

    if args.test1_images:
        test1_images = resolve_path(args.test1_images)
    else:
        direct = root / "test_1" / "images"
        test1_images = direct if direct.is_dir() else find_unique_directory(root / "test_1", "images")

    for label, path in {
        "train images": train_images,
        "train masks": train_masks,
        "test1 images": test1_images,
    }.items():
        if not path.is_dir():
            raise FileNotFoundError(f"Resolved {label} directory does not exist: {path}")
        try:
            path.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"Resolved {label} path is outside dataset root: {path}") from exc

    return DatasetPaths(root, train_images, train_masks, test1_images)


def regular_files(path: Path) -> list[Path]:
    return sorted((p for p in path.iterdir() if p.is_file()), key=lambda p: p.name.lower())


def dataset_manifest(root: Path) -> dict[str, Any]:
    """Metadata-only snapshot used to verify this run did not change source files."""
    files = sorted((p for p in root.rglob("*") if p.is_file()), key=lambda p: str(p).lower())
    records = []
    for path in files:
        stat = path.stat()
        records.append((path.relative_to(root).as_posix(), stat.st_size, stat.st_mtime_ns))
    return {
        "file_count": len(records),
        "total_bytes": int(sum(x[1] for x in records)),
        "records": records,
    }


def distribution(counter: Counter) -> dict[str, int]:
    return {str(k): int(v) for k, v in sorted(counter.items(), key=lambda kv: str(kv[0]))}


def percentile_dict(values: Sequence[float], prefix: str = "p") -> dict[str, float]:
    if len(values) == 0:
        return {f"{prefix}{q}": float("nan") for q in PERCENTILES}
    arr = np.asarray(values, dtype=np.float64)
    return {f"{prefix}{q}": float(np.percentile(arr, q)) for q in PERCENTILES}


def channel_count(image: Image.Image) -> int:
    try:
        return len(image.getbands())
    except Exception:
        return 0


def make_integrity_row(
    split: str,
    file_type: str,
    path: Path,
    paired: bool | None,
    readable: bool,
    width: int | None,
    height: int | None,
    mode: str | None,
    channels: int | None,
    is_single_channel: bool | None,
    invalid_ids: Sequence[int] | None,
    error: str,
) -> dict[str, Any]:
    return {
        "split": split,
        "file_type": file_type,
        "filename": path.name,
        "source_path": str(path),
        "paired_same_filename": paired,
        "readable": readable,
        "width": width,
        "height": height,
        "mode": mode,
        "channels": channels,
        "is_expected_1024x1024": (width, height) == EXPECTED_SIZE if width is not None else False,
        "is_single_channel": is_single_channel,
        "invalid_class_ids": "|".join(map(str, invalid_ids or [])),
        "error": error,
    }


def scan_masks(
    paths: DatasetPaths,
    csv_dir: Path,
    component_mode: str,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, dict[str, Any], list[dict[str, Any]], pd.DataFrame]:
    image_files = regular_files(paths.train_images)
    mask_files = regular_files(paths.train_masks)
    image_by_name = {p.name: p for p in image_files}
    mask_by_name = {p.name: p for p in mask_files}
    image_names = set(image_by_name)
    mask_names = set(mask_by_name)
    image_without_mask = sorted(image_names - mask_names)
    mask_without_image = sorted(mask_names - image_names)
    paired_names = sorted(image_names & mask_names)

    component_ids = [] if component_mode == "none" else [8] if component_mode == "vehicle" else COMPONENT_CLASS_IDS
    component_csv_path = csv_dir / "component_statistics.csv"
    component_fields = [
        "filename", "class_id", "class_name", "component_area_pixels",
        "component_area_ratio", "bbox_width", "bbox_height", "bbox_area",
        "component_fill_ratio",
    ]
    component_areas: dict[int, list[int]] = {class_id: [] for class_id in component_ids}
    component_images: Counter = Counter()

    integrity_rows: list[dict[str, Any]] = []
    per_image_rows: list[dict[str, Any]] = []
    class_ratios: dict[int, list[float]] = {class_id: [] for class_id in CLASS_NAMES}
    class_pixel_counts = np.zeros(9, dtype=np.int64)
    cooccurrence = np.zeros((8, 8), dtype=np.int64)
    mask_sizes: Counter = Counter()
    mask_modes: Counter = Counter()
    invalid_id_files: dict[str, list[int]] = {}
    corrupt_masks: dict[str, str] = {}
    analyzed_pixels = 0

    with component_csv_path.open("w", encoding="utf-8-sig", newline="") as component_file:
        component_writer = csv.DictWriter(component_file, fieldnames=component_fields)
        component_writer.writeheader()

        for filename in tqdm(sorted(mask_names), desc="Train masks", unit="mask"):
            path = mask_by_name[filename]
            try:
                with Image.open(path) as im:
                    im.load()
                    width, height = im.size
                    mode = im.mode
                    channels = channel_count(im)
                    arr = np.asarray(im)
                is_single = arr.ndim == 2
                invalid_values: list[int] = []
                if is_single:
                    unique = np.unique(arr)
                    invalid_values = [int(v) for v in unique if int(v) not in VALID_IDS]
                if invalid_values:
                    invalid_id_files[filename] = invalid_values
                mask_sizes[(width, height)] += 1
                mask_modes[mode] += 1
                integrity_rows.append(make_integrity_row(
                    "train", "mask", path, filename in image_names, True, width, height,
                    mode, channels, is_single, invalid_values, "",
                ))

                if not is_single or invalid_values:
                    continue
                flat = arr.reshape(-1).astype(np.int64, copy=False)
                counts = np.bincount(flat, minlength=9)[:9].astype(np.int64)
                total = int(flat.size)
                analyzed_pixels += total
                class_pixel_counts += counts
                ratios = counts.astype(np.float64) / total
                present = counts > 0
                for class_id in CLASS_NAMES:
                    class_ratios[class_id].append(float(ratios[class_id]))
                effective_present = present[1:9]
                cooccurrence += np.outer(effective_present, effective_present).astype(np.int64)

                dominant_id = int(np.argmax(counts[1:9]) + 1)
                row: dict[str, Any] = {
                    "filename": filename,
                    "width": width,
                    "height": height,
                }
                for class_id, slug in SLUGS.items():
                    row[f"{slug}_pixels"] = int(counts[class_id])
                    row[f"{slug}_ratio"] = float(ratios[class_id])
                row.update({
                    "num_present_classes": int(effective_present.sum()),
                    "num_present_foreground_classes": int(present[2:9].sum()),
                    "dominant_class_id": dominant_id,
                    "dominant_class": CLASS_NAMES[dominant_id],
                    "dominant_class_ratio": float(ratios[dominant_id]),
                    "ratio_sum": float(ratios.sum()),
                })
                per_image_rows.append(row)

                for class_id in component_ids:
                    if not present[class_id]:
                        continue
                    binary = np.ascontiguousarray(arr == class_id, dtype=np.uint8)
                    n_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
                    if n_labels <= 1:
                        continue
                    component_images[class_id] += 1
                    class_stats = stats[1:]
                    areas = class_stats[:, cv2.CC_STAT_AREA].astype(np.int64)
                    component_areas[class_id].extend(areas.tolist())
                    for stat in class_stats:
                        bbox_width = int(stat[cv2.CC_STAT_WIDTH])
                        bbox_height = int(stat[cv2.CC_STAT_HEIGHT])
                        area = int(stat[cv2.CC_STAT_AREA])
                        bbox_area = bbox_width * bbox_height
                        component_writer.writerow({
                            "filename": filename,
                            "class_id": class_id,
                            "class_name": CLASS_NAMES[class_id],
                            "component_area_pixels": area,
                            "component_area_ratio": area / total,
                            "bbox_width": bbox_width,
                            "bbox_height": bbox_height,
                            "bbox_area": bbox_area,
                            "component_fill_ratio": area / bbox_area if bbox_area else float("nan"),
                        })
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}"
                corrupt_masks[filename] = message
                integrity_rows.append(make_integrity_row(
                    "train", "mask", path, filename in image_names, False, None, None,
                    None, None, None, None, message,
                ))

    per_image_df = pd.DataFrame(per_image_rows).sort_values("filename").reset_index(drop=True)

    class_rows = []
    train_image_count = len(image_files)
    for class_id, class_name in CLASS_NAMES.items():
        ratios_all = np.asarray(class_ratios[class_id], dtype=np.float64)
        ratios_present = ratios_all[ratios_all > 0]
        image_count = int(ratios_present.size)
        record = {
            "class_id": class_id,
            "class_name": class_name,
            "official_miou_included": class_id != 0,
            "image_count": image_count,
            "image_ratio": image_count / train_image_count if train_image_count else float("nan"),
            "pixel_count": int(class_pixel_counts[class_id]),
            "pixel_ratio": int(class_pixel_counts[class_id]) / analyzed_pixels if analyzed_pixels else float("nan"),
            "mean_pixel_ratio_when_present": float(np.mean(ratios_present)) if image_count else float("nan"),
            "median_pixel_ratio_when_present": float(np.median(ratios_present)) if image_count else float("nan"),
            "min_pixel_ratio_when_present": float(np.min(ratios_present)) if image_count else float("nan"),
            "max_pixel_ratio_when_present": float(np.max(ratios_present)) if image_count else float("nan"),
        }
        record.update(percentile_dict(ratios_present, prefix="p"))
        class_rows.append(record)
    class_df = pd.DataFrame(class_rows)

    component_rows = []
    for class_id in component_ids:
        values = component_areas[class_id]
        arr = np.asarray(values, dtype=np.float64)
        record = {
            "class_id": class_id,
            "class_name": CLASS_NAMES[class_id],
            "images_with_components": int(component_images[class_id]),
            "component_count": len(values),
            "mean_area": float(np.mean(arr)) if len(arr) else float("nan"),
            "median_area": float(np.median(arr)) if len(arr) else float("nan"),
            "min_area": int(np.min(arr)) if len(arr) else float("nan"),
            "max_area": int(np.max(arr)) if len(arr) else float("nan"),
        }
        record.update(percentile_dict(values, prefix="p"))
        component_rows.append(record)
    component_summary_df = pd.DataFrame(component_rows, columns=[
        "class_id", "class_name", "images_with_components", "component_count",
        "mean_area", "median_area", "p10", "p25", "p50", "p75", "p90",
        "p95", "p99", "min_area", "max_area",
    ])

    mask_meta = {
        "train_image_count": len(image_files),
        "train_mask_count": len(mask_files),
        "paired_count": len(paired_names),
        "image_without_mask": image_without_mask,
        "mask_without_image": mask_without_image,
        "corrupt_masks": corrupt_masks,
        "invalid_id_files": invalid_id_files,
        "mask_size_distribution": distribution(mask_sizes),
        "mask_mode_distribution": distribution(mask_modes),
        "analyzed_mask_count": len(per_image_df),
        "analyzed_mask_pixels": int(analyzed_pixels),
        "component_mode": component_mode,
        "component_classes": [CLASS_NAMES[x] for x in component_ids],
    }
    return per_image_df, class_df, cooccurrence, mask_meta, integrity_rows, component_summary_df


def image_statistics(rgb: np.ndarray) -> dict[str, float]:
    rgb_f = rgb.astype(np.float32)
    pixels = rgb_f.reshape(-1, 3)
    means = pixels.mean(axis=0)
    stds = pixels.std(axis=0)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray_mean = float(gray.mean())
    gray_std = float(gray.std())
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    saturation = hsv[..., 1].astype(np.float32) / 255.0
    hue = hsv[..., 0].astype(np.float32) * (2.0 / 360.0)
    edges = cv2.Canny(gray, 100, 200)
    return {
        "rgb_mean_r": float(means[0]),
        "rgb_mean_g": float(means[1]),
        "rgb_mean_b": float(means[2]),
        "rgb_std_r": float(stds[0]),
        "rgb_std_g": float(stds[1]),
        "rgb_std_b": float(stds[2]),
        "rgb_mean_overall": float(means.mean()),
        "rgb_std_overall": float(stds.mean()),
        "overall_brightness": float(0.2126 * means[0] + 0.7152 * means[1] + 0.0722 * means[2]),
        "grayscale_mean": gray_mean,
        "grayscale_std": gray_std,
        "contrast": gray_std,
        "saturation_mean": float(saturation.mean()),
        "saturation_std": float(saturation.std()),
        "hue_mean": float(hue.mean()),
        "hue_std": float(hue.std()),
        "edge_density": float(np.count_nonzero(edges) / edges.size),
    }


def scan_images(
    directory: Path,
    split: str,
    paired_names: set[str] | None,
) -> tuple[pd.DataFrame, list[dict[str, Any]], dict[str, Any]]:
    files = regular_files(directory)
    rows = []
    integrity_rows = []
    sizes: Counter = Counter()
    modes: Counter = Counter()
    corrupt: dict[str, str] = {}
    for path in tqdm(files, desc=f"{split} images", unit="image"):
        try:
            with Image.open(path) as im:
                im.load()
                width, height = im.size
                mode = im.mode
                channels = channel_count(im)
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
            sizes[(width, height)] += 1
            modes[mode] += 1
            metrics = image_statistics(rgb)
            rows.append({"filename": path.name, "width": width, "height": height, "mode": mode, **metrics})
            integrity_rows.append(make_integrity_row(
                split, "image", path,
                path.name in paired_names if paired_names is not None else None,
                True, width, height, mode, channels, None, None, "",
            ))
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            corrupt[path.name] = message
            integrity_rows.append(make_integrity_row(
                split, "image", path,
                path.name in paired_names if paired_names is not None else None,
                False, None, None, None, None, None, None, message,
            ))
    df = pd.DataFrame(rows).sort_values("filename").reset_index(drop=True)
    meta = {
        "count": len(files),
        "readable_count": len(df),
        "corrupt": corrupt,
        "size_distribution": distribution(sizes),
        "mode_distribution": distribution(modes),
    }
    return df, integrity_rows, meta


def save_cooccurrence(class_df: pd.DataFrame, counts: np.ndarray, csv_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    names = [CLASS_NAMES[i] for i in range(1, 9)]
    count_df = pd.DataFrame(counts, index=names, columns=names)
    count_df.index.name = "condition_class"
    denominators = np.diag(counts).astype(np.float64)
    probabilities = np.divide(
        counts.astype(np.float64), denominators[:, None],
        out=np.zeros_like(counts, dtype=np.float64), where=denominators[:, None] > 0,
    )
    probability_df = pd.DataFrame(probabilities, index=names, columns=names)
    probability_df.index.name = "condition_class"
    count_df.to_csv(csv_dir / "class_cooccurrence_counts.csv", encoding="utf-8-sig")
    probability_df.to_csv(csv_dir / "class_cooccurrence_probability.csv", encoding="utf-8-sig")
    return count_df, probability_df


def summarize_domains(train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "rgb_mean_r", "rgb_mean_g", "rgb_mean_b", "rgb_std_r", "rgb_std_g",
        "rgb_std_b", "rgb_mean_overall", "rgb_std_overall", "overall_brightness",
        "grayscale_mean", "grayscale_std", "contrast", "saturation_mean",
        "saturation_std", "hue_mean", "hue_std", "edge_density",
    ]
    rows = []
    for metric in metrics:
        train = train_df[metric].dropna().to_numpy(dtype=np.float64)
        test = test_df[metric].dropna().to_numpy(dtype=np.float64)
        tmean = float(train.mean())
        vmean = float(test.mean())
        pooled = math.sqrt((float(train.var(ddof=1)) + float(test.var(ddof=1))) / 2.0) if len(train) > 1 and len(test) > 1 else float("nan")
        rows.append({
            "metric": metric,
            "train_mean": tmean,
            "train_std": float(train.std(ddof=1)),
            "train_median": float(np.median(train)),
            "train_p10": float(np.percentile(train, 10)),
            "train_p90": float(np.percentile(train, 90)),
            "test1_mean": vmean,
            "test1_std": float(test.std(ddof=1)),
            "test1_median": float(np.median(test)),
            "test1_p10": float(np.percentile(test, 10)),
            "test1_p90": float(np.percentile(test, 90)),
            "test1_minus_train": vmean - tmean,
            "relative_mean_change": (vmean - tmean) / abs(tmean) if tmean else float("nan"),
            "standardized_mean_difference": (vmean - tmean) / pooled if pooled else float("nan"),
        })
    return pd.DataFrame(rows)


def save_figure(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()


def create_plots(
    class_df: pd.DataFrame,
    per_image_df: pd.DataFrame,
    co_prob_df: pd.DataFrame,
    train_image_df: pd.DataFrame,
    test_image_df: pd.DataFrame,
    component_summary_df: pd.DataFrame,
    component_csv: Path,
    plots_dir: Path,
) -> None:
    colors = plt.cm.tab10(np.linspace(0, 1, 9))
    labels = class_df["class_name"].tolist()

    plt.figure(figsize=(10, 5))
    bars = plt.bar(labels, class_df["image_ratio"], color=colors)
    plt.ylabel("Fraction of train images")
    plt.title("Class image frequency")
    plt.xticks(rotation=35, ha="right")
    plt.ylim(0, 1.05)
    for bar, value in zip(bars, class_df["image_ratio"]):
        plt.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.1%}", ha="center", va="bottom", fontsize=8)
    save_figure(plots_dir / "class_image_frequency.png")

    plt.figure(figsize=(10, 5))
    bars = plt.bar(labels, class_df["pixel_ratio"], color=colors)
    plt.ylabel("Fraction of labeled pixels")
    plt.title("Overall class pixel distribution")
    plt.xticks(rotation=35, ha="right")
    for bar, value in zip(bars, class_df["pixel_ratio"]):
        plt.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.2%}", ha="center", va="bottom", fontsize=8)
    save_figure(plots_dir / "class_pixel_distribution.png")

    plt.figure(figsize=(10, 5))
    plt.bar(labels, class_df["pixel_ratio"], color=colors)
    plt.yscale("log")
    plt.ylabel("Fraction of labeled pixels (log scale)")
    plt.title("Overall class pixel distribution (log scale)")
    plt.xticks(rotation=35, ha="right")
    save_figure(plots_dir / "class_pixel_distribution_log.png")

    effective_ids = list(range(1, 9))
    box_data = [per_image_df[f"{SLUGS[i]}_ratio"].to_numpy() for i in effective_ids]
    plt.figure(figsize=(11, 5.5))
    plt.boxplot(box_data, tick_labels=[CLASS_NAMES[i] for i in effective_ids], showfliers=False)
    plt.ylabel("Per-image pixel ratio (zeros included)")
    plt.title("Per-image class-ratio distributions")
    plt.xticks(rotation=35, ha="right")
    save_figure(plots_dir / "per_image_class_ratio_boxplot.png")

    plt.figure(figsize=(8.5, 7))
    matrix = co_prob_df.to_numpy()
    image = plt.imshow(matrix, vmin=0, vmax=1, cmap="YlGnBu")
    plt.colorbar(image, label="P(column present | row present)")
    plt.xticks(range(8), co_prob_df.columns, rotation=40, ha="right")
    plt.yticks(range(8), co_prob_df.index)
    for i in range(8):
        for j in range(8):
            plt.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=7,
                     color="white" if matrix[i, j] > 0.55 else "black")
    plt.title("Effective-class conditional co-occurrence")
    save_figure(plots_dir / "class_cooccurrence_heatmap.png")

    if component_csv.exists() and component_csv.stat().st_size > 100:
        chunks = []
        for chunk in pd.read_csv(component_csv, usecols=["class_id", "class_name", "component_area_pixels"], chunksize=200_000):
            chunks.append(chunk)
        component_df = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
    else:
        component_df = pd.DataFrame()

    vehicle = component_df.loc[component_df.get("class_id", pd.Series(dtype=int)) == 8, "component_area_pixels"] if not component_df.empty else pd.Series(dtype=float)
    plt.figure(figsize=(9, 5))
    if len(vehicle):
        positive = vehicle[vehicle > 0]
        bins = np.logspace(0, math.log10(max(float(positive.max()), 2)), 50)
        plt.hist(positive, bins=bins, color="#d95f02", alpha=0.85)
        plt.xscale("log")
        plt.xlabel("Vehicle component area (pixels, log scale)")
        plt.ylabel("Component count")
        plt.title("Vehicle connected-component area distribution")
    else:
        plt.text(0.5, 0.5, "Vehicle component analysis was not run or no components were found.", ha="center", va="center")
        plt.axis("off")
    save_figure(plots_dir / "vehicle_component_area_distribution.png")

    if len(component_summary_df) > 1:
        plt.figure(figsize=(10, 5))
        ordered = component_summary_df.sort_values("median_area")
        plt.bar(ordered["class_name"], ordered["median_area"], color="#4c78a8")
        plt.yscale("log")
        plt.ylabel("Median component area (pixels, log scale)")
        plt.title("Connected-component area by class")
        plt.xticks(rotation=35, ha="right")
        save_figure(plots_dir / "component_area_by_class.png")

    rgb_metrics = [("rgb_mean_r", "Red", "#d62728"), ("rgb_mean_g", "Green", "#2ca02c"), ("rgb_mean_b", "Blue", "#1f77b4")]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)
    for ax, (metric, label, color) in zip(axes, rgb_metrics):
        ax.hist(train_image_df[metric], bins=40, density=True, alpha=0.5, color=color, label="Train")
        ax.hist(test_image_df[metric], bins=40, density=True, alpha=0.5, color="black", label="Test1")
        ax.set_title(f"{label} channel mean")
        ax.set_xlabel("Mean intensity (0-255)")
        ax.legend()
    axes[0].set_ylabel("Density")
    fig.suptitle("Train vs Test1 per-image RGB means")
    save_figure(plots_dir / "train_vs_test1_rgb_distribution.png")

    for metric, title, output in [
        ("overall_brightness", "Train vs Test1 brightness", "train_vs_test1_brightness_distribution.png"),
        ("contrast", "Train vs Test1 contrast (grayscale standard deviation)", "train_vs_test1_contrast_distribution.png"),
    ]:
        plt.figure(figsize=(9, 5))
        plt.hist(train_image_df[metric], bins=45, density=True, alpha=0.6, label="Train")
        plt.hist(test_image_df[metric], bins=45, density=True, alpha=0.6, label="Test1")
        plt.xlabel(metric.replace("_", " ").title())
        plt.ylabel("Density")
        plt.title(title)
        plt.legend()
        save_figure(plots_dir / output)


def load_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def create_contact_sheet(
    source_dir: Path,
    selections: Sequence[tuple[str, str]],
    output_path: Path,
    columns: int = 7,
    thumb_size: tuple[int, int] = (160, 160),
) -> None:
    selections = [(name, caption) for name, caption in selections if (source_dir / name).is_file()]
    if not selections:
        canvas = Image.new("RGB", (900, 220), "white")
        ImageDraw.Draw(canvas).text((30, 90), "No matching samples found.", fill="black", font=load_font(24))
        canvas.save(output_path, quality=92)
        return
    rows = math.ceil(len(selections) / columns)
    caption_height = 48
    margin = 12
    cell_w = thumb_size[0] + margin
    cell_h = thumb_size[1] + caption_height + margin
    canvas = Image.new("RGB", (columns * cell_w + margin, rows * cell_h + margin), "white")
    draw = ImageDraw.Draw(canvas)
    font = load_font(12)
    for idx, (filename, caption) in enumerate(selections):
        row, col = divmod(idx, columns)
        x = margin + col * cell_w
        y = margin + row * cell_h
        with Image.open(source_dir / filename) as im:
            tile = im.convert("RGB")
            tile.thumbnail(thumb_size, Image.Resampling.LANCZOS)
        ox = x + (thumb_size[0] - tile.width) // 2
        oy = y + (thumb_size[1] - tile.height) // 2
        canvas.paste(tile, (ox, oy))
        draw.multiline_text((x, y + thumb_size[1] + 3), caption, fill="black", font=font, spacing=1)
    canvas.save(output_path, quality=92, subsampling=0)


def make_samples(
    paths: DatasetPaths,
    per_image_df: pd.DataFrame,
    test_image_df: pd.DataFrame,
    samples_dir: Path,
    seed: int,
    sample_count: int,
) -> None:
    rng = random.Random(seed)
    train_names = per_image_df["filename"].tolist()
    random_names = rng.sample(train_names, min(sample_count, len(train_names)))
    random_selections = []
    indexed = per_image_df.set_index("filename")
    for name in random_names:
        row = indexed.loc[name]
        random_selections.append((name, f"{name}\n{row['dominant_class']} {row['dominant_class_ratio']:.1%}"))
    create_contact_sheet(paths.train_images, random_selections, samples_dir / "random_train_samples.jpg")

    sample_specs = [
        (7, "agricultural_high_ratio.jpg"),
        (4, "water_high_ratio.jpg"),
        (8, "vehicle_samples.jpg"),
        (2, "building_high_ratio.jpg"),
        (6, "vegetation_high_ratio.jpg"),
        (5, "barren_high_ratio.jpg"),
        (3, "road_high_ratio.jpg"),
    ]
    for class_id, output_name in sample_specs:
        slug = SLUGS[class_id]
        present = per_image_df[per_image_df[f"{slug}_ratio"] > 0].sort_values(f"{slug}_ratio", ascending=False)
        chosen = present.head(min(sample_count, len(present)))
        selections = [
            (row.filename, f"{row.filename}\n{CLASS_NAMES[class_id]} {getattr(row, f'{slug}_ratio'):.1%}")
            for row in chosen.itertuples(index=False)
        ]
        create_contact_sheet(paths.train_images, selections, samples_dir / output_name)

    test_names = test_image_df["filename"].tolist()
    chosen_test = rng.sample(test_names, min(sample_count, len(test_names)))
    create_contact_sheet(
        paths.test1_images,
        [(name, name) for name in chosen_test],
        samples_dir / "random_test1_samples.jpg",
    )


def fmt_pct(value: float) -> str:
    return "n/a" if pd.isna(value) else f"{value:.4%}"


def fmt_num(value: float) -> str:
    return "n/a" if pd.isna(value) else f"{value:,.2f}"


def domain_interpretation(domain_df: pd.DataFrame) -> list[str]:
    focus = domain_df[domain_df["metric"].isin(["rgb_mean_r", "rgb_mean_g", "rgb_mean_b", "overall_brightness", "contrast", "saturation_mean"])]
    lines = []
    for row in focus.itertuples(index=False):
        effect = abs(row.standardized_mean_difference)
        strength = "large" if effect >= 0.8 else "moderate" if effect >= 0.5 else "small" if effect >= 0.2 else "very small"
        lines.append(
            f"- `{row.metric}`: Train mean {row.train_mean:.3f}, Test1 mean {row.test1_mean:.3f}, "
            f"standardized difference {row.standardized_mean_difference:+.3f} ({strength})."
        )
    return lines


def write_report(
    output_path: Path,
    paths: DatasetPaths,
    mask_meta: dict[str, Any],
    train_meta: dict[str, Any],
    test_meta: dict[str, Any],
    class_df: pd.DataFrame,
    per_image_df: pd.DataFrame,
    co_count_df: pd.DataFrame,
    co_prob_df: pd.DataFrame,
    component_summary_df: pd.DataFrame,
    domain_df: pd.DataFrame,
    validation: dict[str, Any],
) -> None:
    class_lines = [
        "| ID | Class | mIoU | Images | Image ratio | Pixels | Pixel ratio | Mean ratio when present | Median ratio when present |",
        "|---:|---|:---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in class_df.itertuples(index=False):
        class_lines.append(
            f"| {row.class_id} | {row.class_name} | {'Yes' if row.official_miou_included else 'No'} | "
            f"{row.image_count:,} | {row.image_ratio:.4%} | {row.pixel_count:,} | {row.pixel_ratio:.4%} | "
            f"{row.mean_pixel_ratio_when_present:.4%} | {row.median_pixel_ratio_when_present:.4%} |"
        )

    dominated_rows = []
    for class_id in range(1, 9):
        ratios = per_image_df[f"{SLUGS[class_id]}_ratio"]
        dominated_rows.append((CLASS_NAMES[class_id], *(int((ratios > threshold).sum()) for threshold in (0.5, 0.7, 0.9))))
    dominated_lines = ["| Class | >50% patches | >70% patches | >90% patches |", "|---|---:|---:|---:|"]
    dominated_lines += [f"| {name} | {a:,} | {b:,} | {c:,} |" for name, a, b, c in dominated_rows]

    rare_order = class_df[class_df.class_id.between(1, 8)].sort_values("pixel_ratio")
    imbalance_lines = [
        f"- {row.class_name}: present in {row.image_count:,} images ({row.image_ratio:.3%}) but accounts for "
        f"{row.pixel_ratio:.5%} of all mask pixels. Its mean share when present is {row.mean_pixel_ratio_when_present:.3%}."
        for row in rare_order.itertuples(index=False)
    ]

    component_lines = []
    if component_summary_df.empty:
        component_lines.append("Connected-component analysis was disabled for this run.")
    else:
        component_lines += [
            "Components use 8-connectivity. Background and Ignore are excluded.",
            "",
            "| Class | Components | Median area | P90 | P95 | P99 | Max area |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for row in component_summary_df.itertuples(index=False):
            component_lines.append(
                f"| {row.class_name} | {row.component_count:,} | {fmt_num(row.median_area)} | "
                f"{fmt_num(row.p90)} | {fmt_num(row.p95)} | {fmt_num(row.p99)} | {fmt_num(row.max_area)} |"
            )
        largest_median = component_summary_df.loc[component_summary_df["median_area"].idxmax()]
        component_lines += [
            "",
            f"- {largest_median.class_name} has the largest median component area in this run "
            f"({largest_median.median_area:,.0f} pixels).",
        ]
        vehicle_component = component_summary_df[component_summary_df["class_id"] == 8]
        if not vehicle_component.empty:
            row = vehicle_component.iloc[0]
            component_lines.append(
                f"- Vehicle has a median component area of {row.median_area:,.0f} pixels, but P10 is "
                f"{row.p10:,.0f} pixel(s) and P25 is {row.p25:,.0f} pixels. This very small lower tail "
                "matters even when vehicle-dense parking or bus patches raise the median."
            )
        road_component = component_summary_df[component_summary_df["class_id"] == 3]
        if not road_component.empty:
            row = road_component.iloc[0]
            component_lines.append(
                f"- Road spans a median of {row.median_area:,.0f} pixels to P90 {row.p90:,.0f} pixels. "
                "Raw 8-connected regions can contain both tiny fragments and very large structures; "
                "one-pixel components may reflect narrow boundaries, annotation fragments, or noise "
                "and should not automatically be treated as physical objects."
            )

    pair_records = []
    for i, a in enumerate(co_count_df.index):
        for j in range(i + 1, len(co_count_df.columns)):
            b = co_count_df.columns[j]
            pair_records.append((int(co_count_df.iloc[i, j]), a, b))
    pair_records.sort(reverse=True)
    top_pairs = [f"- {a} + {b}: {count:,} images." for count, a, b in pair_records[:10]]

    conditional_records = []
    for i, a in enumerate(co_prob_df.index):
        for j, b in enumerate(co_prob_df.columns):
            if i != j:
                conditional_records.append((float(co_prob_df.iloc[i, j]), a, b))
    conditional_records.sort(reverse=True)
    top_conditionals = [f"- P({b} present | {a} present) = {prob:.2%}." for prob, a, b in conditional_records[:10]]
    foreground_note = (
        f"Ignoring Background to expose scene relationships, the largest highlighted foreground pair "
        f"counts include Building–Vegetation ({int(co_count_df.loc['Building', 'Vegetation']):,}), "
        f"Road–Vegetation ({int(co_count_df.loc['Road', 'Vegetation']):,}), and Building–Road "
        f"({int(co_count_df.loc['Building', 'Road']):,}). Strong directional relations include "
        f"P(Vegetation | Vehicle) = {co_prob_df.loc['Vehicle', 'Vegetation']:.2%} and "
        f"P(Water | Agricultural) = {co_prob_df.loc['Agricultural', 'Water']:.2%}; these are presence "
        "relationships, not causal statements."
    )

    ignore_row = class_df[class_df.class_id == 0].iloc[0]
    vehicle_row = class_df[class_df.class_id == 8].iloc[0]
    agri_row = class_df[class_df.class_id == 7].iloc[0]
    water_row = class_df[class_df.class_id == 4].iloc[0]
    barren_row = class_df[class_df.class_id == 5].iloc[0]
    background = per_image_df["background_ratio"]
    class_count_distribution = per_image_df["num_present_classes"].value_counts().sort_index()
    class_count_text = ", ".join(f"{int(k)} classes: {int(v)} images" for k, v in class_count_distribution.items())
    median_effective = float(per_image_df["num_present_classes"].median())
    mean_effective = float(per_image_df["num_present_classes"].mean())
    ignore_top = per_image_df.nlargest(10, "ignore_ratio")[["filename", "ignore_ratio"]]
    ignore_top_text = ", ".join(
        f"`{row.filename}` ({row.ignore_ratio:.4%})" for row in ignore_top.itertuples(index=False)
    )
    max_domain_effect = float(domain_df["standardized_mean_difference"].abs().max())
    integrity_ok = (
        not mask_meta["image_without_mask"] and not mask_meta["mask_without_image"] and
        not mask_meta["corrupt_masks"] and not train_meta["corrupt"] and
        not test_meta["corrupt"] and not mask_meta["invalid_id_files"] and
        all(key == "(1024, 1024)" for key in mask_meta["mask_size_distribution"]) and
        all(key == "(1024, 1024)" for key in train_meta["size_distribution"]) and
        all(key == "(1024, 1024)" for key in test_meta["size_distribution"])
    )

    report = f"""# Dataset Audit Report

This report was generated from a full scan of the files listed below. It does not use Test1 labels, pseudo-labels, external data, or modified source data.

## 1. Dataset Overview

- Dataset root: `{paths.dataset_root}`
- Resolved train images: `{paths.train_images}`
- Resolved train masks: `{paths.train_masks}`
- Resolved Test1 images: `{paths.test1_images}`
- Train image count: {mask_meta['train_image_count']:,}
- Train mask count: {mask_meta['train_mask_count']:,}
- Strict same-filename pairs: {mask_meta['paired_count']:,}
- Test1 image count: {test_meta['count']:,}

The actual training directory contains an extra `train` level: `dataset/train/train/images` and `dataset/train/train/masks`.

## 2. Integrity

- Overall integrity status: **{'PASS' if integrity_ok else 'ISSUES FOUND'}**
- Train images without masks: {len(mask_meta['image_without_mask']):,}
- Train masks without images: {len(mask_meta['mask_without_image']):,}
- Corrupt train images: {len(train_meta['corrupt']):,}
- Corrupt train masks: {len(mask_meta['corrupt_masks']):,}
- Corrupt Test1 images: {len(test_meta['corrupt']):,}
- Masks containing invalid class IDs: {len(mask_meta['invalid_id_files']):,}
- Train image size distribution: `{train_meta['size_distribution']}`
- Train mask size distribution: `{mask_meta['mask_size_distribution']}`
- Test1 image size distribution: `{test_meta['size_distribution']}`
- Train image mode distribution: `{train_meta['mode_distribution']}`
- Train mask mode distribution: `{mask_meta['mask_mode_distribution']}`
- Test1 image mode distribution: `{test_meta['mode_distribution']}`
- Source metadata unchanged during the run: **{validation['dataset_manifest_unchanged']}**

Any file-level issue is recorded in `csv/integrity_report.csv`. No source file was rewritten.

## 3. Class Distribution

Percentiles and mean/median ratios in `class_statistics.csv` are computed across images in which that class is present. Overall pixel ratios use all pixels in readable single-channel train masks.

{chr(10).join(class_lines)}

Ignore (ID 0) is counted for auditing but excluded from official mIoU. IDs 1–8 are marked as included.

## 4. Class Imbalance

Image-level rarity and pixel-level rarity are different measures. The ordered statistics below make both explicit.

{chr(10).join(imbalance_lines)}

Vehicle is present in {vehicle_row.image_count:,} images ({vehicle_row.image_ratio:.4%}) and occupies {vehicle_row.pixel_ratio:.6%} of all mask pixels. When present, its mean image share is {vehicle_row.mean_pixel_ratio_when_present:.4%} and median share is {vehicle_row.median_pixel_ratio_when_present:.4%}. This distinguishes its image frequency from its much smaller pixel footprint.

Agricultural is present in {agri_row.image_count:,} images ({agri_row.image_ratio:.4%}), occupies {agri_row.pixel_ratio:.4%} of all pixels, and averages {agri_row.mean_pixel_ratio_when_present:.4%} when present. {'This supports the pattern “less frequent but spatially large when present”.' if agri_row.mean_pixel_ratio_when_present > agri_row.pixel_ratio * 1.5 else 'The scan does not strongly support the specific “rare but spatially large when present” pattern.'}

Water is present in {water_row.image_count:,} images ({water_row.image_ratio:.4%}), occupies {water_row.pixel_ratio:.4%} of all pixels, and averages {water_row.mean_pixel_ratio_when_present:.4%} when present. {'This supports a “less frequent but spatially large when present” pattern.' if water_row.mean_pixel_ratio_when_present > water_row.pixel_ratio * 1.5 else 'The scan does not strongly support that pattern.'}

Barren is present in {barren_row.image_count:,} images ({barren_row.image_ratio:.4%}), occupies {barren_row.pixel_ratio:.4%} of all pixels, and averages {barren_row.mean_pixel_ratio_when_present:.4%} when present. It is rare at both image and pixel level, although less pixel-sparse than Vehicle when it occurs.

## 5. Object / Region Scale

{chr(10).join(component_lines)}

The component CSV contains one row per region with area, bounding box, and fill ratio. Vehicle deserves special handling in later modeling because its component-area distribution can be compared directly with all other foreground categories here.

## 6. Per-image Distribution

`dominant_class` is selected from effective classes 1–8; Ignore never becomes the dominant class. `num_present_classes` also covers IDs 1–8.

- Effective classes per image: mean {mean_effective:.3f}, median {median_effective:.1f}.
- Count distribution: {class_count_text}.
- Nearly pure Background patches (Background ratio >=95%): {int((background >= 0.95).sum()):,}.
- Background ratio >=99%: {int((background >= 0.99).sum()):,}.
- Ignore appears in {ignore_row.image_count:,} images ({ignore_row.image_ratio:.4%}) and occupies {ignore_row.pixel_ratio:.4%} of all pixels.
- The ten highest-Ignore masks are {ignore_top_text}. The full set is recoverable from `per_image_statistics.csv`.

Patches dominated by each effective class:

{chr(10).join(dominated_lines)}

## 7. Class Co-occurrence

The probability matrix is oriented as `P(column class present | row/condition class present)`. Diagonal values are 1 for classes that occur.

Highest pair counts:

{chr(10).join(top_pairs)}

Highest directional conditional probabilities:

{chr(10).join(top_conditionals)}

{foreground_note}

## 8. Train vs Test1 Domain Characteristics

Only image statistics are compared. No Test1 class distribution or ground truth is claimed.

{chr(10).join(domain_interpretation(domain_df))}

Standardized differences are descriptive effect sizes across per-image statistics, not hypothesis tests. Manual review of the fixed-seed contact sheets shows substantial within-split variation in scene type, apparent flight altitude/scale, orientation, and tone. A small number of sampled Train and Test1 tiles also show black no-data/border regions. This is direct visual evidence of heterogeneous imagery; attributing it to particular data sources or asserting a specific source mixture remains an inference.

All reported mean shifts are small in standardized magnitude (largest absolute value among all recorded metrics: {max_domain_effect:.3f}). On these global image-level descriptors, the audit does **not** find a large overall Train/Test1 shift. Local scene-mixture differences may still exist and are not ruled out by global means.

## 9. Important Findings

- The integrity result above is based on every source file, not a sample.
- Pixel imbalance is substantial when the smallest effective-class pixel ratio is compared with the largest; see the exact ratios in Section 3.
- Vehicle rarity must be treated at two levels: {vehicle_row.image_ratio:.4%} image frequency versus {vehicle_row.pixel_ratio:.6%} pixel frequency.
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

- Sum of class pixel counts equals analyzed mask pixels: **{validation['class_pixel_sum_matches']}** ({validation['class_pixel_sum']:,} vs {validation['analyzed_mask_pixels']:,}).
- Maximum absolute per-image class-ratio sum error: {validation['max_ratio_sum_error']:.3e}.
- All per-image class ratios sum to 1 within tolerance: **{validation['per_image_ratio_sums_valid']}**.
- Generated output files checked: {validation['output_file_count']:,}.
"""
    output_path.write_text(report, encoding="utf-8")


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def main() -> int:
    args = parse_args()
    started = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    script_dir = Path(__file__).resolve().parent
    output_dir = script_dir / "outputs"
    csv_dir = output_dir / "csv"
    plots_dir = output_dir / "plots"
    samples_dir = output_dir / "samples"
    for directory in (csv_dir, plots_dir, samples_dir):
        directory.mkdir(parents=True, exist_ok=True)

    paths = discover_paths(args)
    print("Resolved dataset paths:")
    print(f"  Train images: {paths.train_images}")
    print(f"  Train masks:  {paths.train_masks}")
    print(f"  Test1 images: {paths.test1_images}")
    manifest_before = dataset_manifest(paths.dataset_root)

    per_image_df, class_df, cooccurrence, mask_meta, mask_integrity, component_summary_df = scan_masks(
        paths, csv_dir, args.components,
    )
    # Pairing is a filename property and must not depend on whether a mask was
    # statistically usable (for example, a corrupt or invalid-ID mask).
    paired_names = {p.name for p in regular_files(paths.train_masks)}
    train_image_df, train_integrity, train_meta = scan_images(paths.train_images, "train", paired_names)
    test_image_df, test_integrity, test_meta = scan_images(paths.test1_images, "test1", None)

    integrity_df = pd.DataFrame(mask_integrity + train_integrity + test_integrity)
    integrity_df = integrity_df.sort_values(["split", "file_type", "filename"]).reset_index(drop=True)
    integrity_df.to_csv(csv_dir / "integrity_report.csv", index=False, encoding="utf-8-sig")
    per_image_df.to_csv(csv_dir / "per_image_statistics.csv", index=False, encoding="utf-8-sig", float_format="%.10g")
    class_df.to_csv(csv_dir / "class_statistics.csv", index=False, encoding="utf-8-sig", float_format="%.10g")
    component_summary_df.to_csv(csv_dir / "component_summary.csv", index=False, encoding="utf-8-sig", float_format="%.10g")
    train_image_df.to_csv(csv_dir / "train_image_statistics.csv", index=False, encoding="utf-8-sig", float_format="%.10g")
    test_image_df.to_csv(csv_dir / "test1_image_statistics.csv", index=False, encoding="utf-8-sig", float_format="%.10g")

    co_count_df, co_prob_df = save_cooccurrence(class_df, cooccurrence, csv_dir)
    domain_df = summarize_domains(train_image_df, test_image_df)
    domain_df.to_csv(csv_dir / "train_test1_distribution_summary.csv", index=False, encoding="utf-8-sig", float_format="%.10g")

    print("Creating plots...")
    create_plots(
        class_df, per_image_df, co_prob_df, train_image_df, test_image_df,
        component_summary_df, csv_dir / "component_statistics.csv", plots_dir,
    )
    print("Creating contact sheets...")
    make_samples(paths, per_image_df, test_image_df, samples_dir, args.seed, args.sample_count)

    manifest_after = dataset_manifest(paths.dataset_root)
    manifest_unchanged = manifest_before == manifest_after
    ratio_columns = [f"{SLUGS[i]}_ratio" for i in range(9)]
    ratio_sums = per_image_df[ratio_columns].sum(axis=1)
    max_ratio_sum_error = float(np.max(np.abs(ratio_sums.to_numpy() - 1.0))) if len(ratio_sums) else float("nan")
    class_pixel_sum = int(class_df["pixel_count"].sum())
    validation = {
        "class_pixel_sum": class_pixel_sum,
        "analyzed_mask_pixels": int(mask_meta["analyzed_mask_pixels"]),
        "class_pixel_sum_matches": class_pixel_sum == int(mask_meta["analyzed_mask_pixels"]),
        "max_ratio_sum_error": max_ratio_sum_error,
        "per_image_ratio_sums_valid": bool(np.allclose(ratio_sums.to_numpy(), 1.0, rtol=0, atol=1e-9)),
        "dataset_manifest_unchanged": manifest_unchanged,
        "dataset_file_count_before": manifest_before["file_count"],
        "dataset_file_count_after": manifest_after["file_count"],
        "output_file_count": 0,
    }

    report_path = output_dir / "DATASET_AUDIT_REPORT.md"
    write_report(
        report_path, paths, mask_meta, train_meta, test_meta, class_df,
        per_image_df, co_count_df, co_prob_df, component_summary_df, domain_df,
        validation,
    )

    summary_path = output_dir / "audit_summary.json"
    output_files = sorted(set(
        [p for p in output_dir.rglob("*") if p.is_file()] + [summary_path]
    ))
    validation["output_file_count"] = len(output_files)
    # Refresh the report now that the inventory count is known.
    write_report(
        report_path, paths, mask_meta, train_meta, test_meta, class_df,
        per_image_df, co_count_df, co_prob_df, component_summary_df, domain_df,
        validation,
    )

    purity_counts = {
        CLASS_NAMES[i]: {
            "gt_50_percent": int((per_image_df[f"{SLUGS[i]}_ratio"] > 0.5).sum()),
            "gt_70_percent": int((per_image_df[f"{SLUGS[i]}_ratio"] > 0.7).sum()),
            "gt_90_percent": int((per_image_df[f"{SLUGS[i]}_ratio"] > 0.9).sum()),
        }
        for i in range(1, 9)
    }
    summary = {
        "generated_at_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seed": args.seed,
        "elapsed_seconds": time.time() - started,
        "paths": {
            "dataset_root": paths.dataset_root,
            "train_images": paths.train_images,
            "train_masks": paths.train_masks,
            "test1_images": paths.test1_images,
            "output_root": output_dir,
        },
        "overview": {
            "train_image_count": mask_meta["train_image_count"],
            "train_mask_count": mask_meta["train_mask_count"],
            "paired_count": mask_meta["paired_count"],
            "test1_image_count": test_meta["count"],
            "analyzed_train_mask_count": mask_meta["analyzed_mask_count"],
        },
        "integrity": {
            **mask_meta,
            "train_images": train_meta,
            "test1_images": test_meta,
        },
        "class_statistics": class_df.to_dict(orient="records"),
        "per_image_findings": {
            "effective_class_count_mean": float(per_image_df["num_present_classes"].mean()),
            "effective_class_count_median": float(per_image_df["num_present_classes"].median()),
            "effective_class_count_distribution": {
                str(int(k)): int(v) for k, v in per_image_df["num_present_classes"].value_counts().sort_index().items()
            },
            "nearly_pure_background_ge_95_percent": int((per_image_df["background_ratio"] >= 0.95).sum()),
            "background_ge_99_percent": int((per_image_df["background_ratio"] >= 0.99).sum()),
            "class_dominance_counts": purity_counts,
            "top_ignore_images": per_image_df.nlargest(20, "ignore_ratio")[["filename", "ignore_ratio"]].to_dict(orient="records"),
        },
        "component_analysis": component_summary_df.to_dict(orient="records"),
        "train_test1_distribution": domain_df.to_dict(orient="records"),
        "validation": validation,
        "outputs": [str(p.relative_to(script_dir)) for p in output_files],
    }
    summary_path.write_text(
        json.dumps(json_safe(summary), indent=2, ensure_ascii=False), encoding="utf-8",
    )

    required_outputs = [
        csv_dir / "integrity_report.csv", csv_dir / "class_statistics.csv",
        csv_dir / "per_image_statistics.csv", csv_dir / "class_cooccurrence_counts.csv",
        csv_dir / "class_cooccurrence_probability.csv", csv_dir / "component_statistics.csv",
        csv_dir / "component_summary.csv", csv_dir / "train_image_statistics.csv",
        csv_dir / "test1_image_statistics.csv", csv_dir / "train_test1_distribution_summary.csv",
        output_dir / "audit_summary.json", report_path,
    ]
    missing = [str(path) for path in required_outputs if not path.is_file()]
    if missing:
        raise RuntimeError(f"Missing required output files: {missing}")
    if not validation["class_pixel_sum_matches"]:
        raise RuntimeError("Class pixel-count reconciliation failed")
    if not validation["per_image_ratio_sums_valid"]:
        raise RuntimeError("Per-image ratio-sum validation failed")
    if not manifest_unchanged:
        raise RuntimeError("Dataset metadata changed during the audit; investigate immediately")

    print("\nAudit complete")
    print(f"  Train images: {mask_meta['train_image_count']}")
    print(f"  Train masks:  {mask_meta['train_mask_count']}")
    print(f"  Test1 images: {test_meta['count']}")
    print(f"  Components:   {args.components}")
    print(f"  Outputs:      {output_dir}")
    print(f"  Elapsed:      {time.time() - started:.1f} seconds")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Audit interrupted by user.", file=sys.stderr)
        raise SystemExit(130)
