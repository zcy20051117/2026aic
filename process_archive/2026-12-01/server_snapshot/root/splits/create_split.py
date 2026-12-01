#!/usr/bin/env python3
"""Create a deterministic, auditable five-fold split from Dataset Audit CSVs.

The script reads per-image statistics only. It never reads, writes, copies, or
moves official image/mask contents.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


VERSION = "v1"
ALGORITHM_VERSION = "normalized_multiobjective_greedy_swap_v1"
BASE_SEED = 42
NUM_FOLDS = 5
VALIDATION_FOLD = 0
FOLD_TARGETS = np.array([1399, 1399, 1399, 1399, 1400], dtype=np.int64)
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
RARE_CLASS_IDS = [4, 5, 7, 8]
GROUP_WEIGHTS = {
    "fold_size": 5.0,
    "class_presence": 4.0,
    "class_pixel_mass": 5.0,
    "rare_ratio_bins": 4.0,
    "dominant_class": 1.5,
    "num_present_classes": 1.0,
    "ignore_extra": 2.0,
}
VALIDATION_FOCUS_WEIGHT = 0.25


@dataclass
class FeatureSpace:
    matrix: np.ndarray
    names: list[str]
    groups: list[str]
    weights: np.ndarray
    targets: np.ndarray
    scales: np.ndarray


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stats-csv",
        type=Path,
        default=project_root / "dataset_audit" / "outputs" / "csv" / "per_image_statistics.csv",
        help="Dataset Audit per-image CSV.",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=project_root / "dataset",
        help="Official dataset root; used only for before/after metadata checks.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=script_dir / VERSION,
        help="Output directory (default: v1 beside this script).",
    )
    parser.add_argument("--seed", type=int, default=BASE_SEED)
    parser.add_argument("--starts", type=int, default=8)
    parser.add_argument("--swap-iterations", type=int, default=60_000)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Optimize and validate in memory without writing files.",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_manifest(root: Path) -> dict[str, Any]:
    records = []
    if root.is_dir():
        for path in sorted((p for p in root.rglob("*") if p.is_file()), key=lambda p: str(p).lower()):
            stat = path.stat()
            records.append((path.relative_to(root).as_posix(), stat.st_size, stat.st_mtime_ns))
    return {
        "file_count": len(records),
        "total_bytes": int(sum(item[1] for item in records)),
        "records": records,
    }


def validate_input(df: pd.DataFrame) -> pd.DataFrame:
    required = ["filename", "dominant_class", "dominant_class_id", "num_present_classes"]
    for class_id, slug in SLUGS.items():
        required.extend([f"{slug}_pixels", f"{slug}_ratio"])
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {missing}")
    if len(df) != int(FOLD_TARGETS.sum()):
        raise ValueError(f"Expected {FOLD_TARGETS.sum()} rows, found {len(df)}")
    if df["filename"].isna().any() or df["filename"].duplicated().any():
        raise ValueError("filename must be non-null and unique")
    numeric = [column for column in required if column != "filename" and column != "dominant_class"]
    if df[numeric].isna().any().any():
        raise ValueError("Required numeric fields contain null values")
    ratio_columns = [f"{SLUGS[i]}_ratio" for i in range(9)]
    ratio_error = (df[ratio_columns].sum(axis=1) - 1.0).abs().max()
    if ratio_error > 1e-8:
        raise ValueError(f"Per-image class ratios do not sum to one; max error={ratio_error}")
    expected_ids = set(range(1, 9))
    if not set(df["dominant_class_id"].astype(int)).issubset(expected_ids):
        raise ValueError("dominant_class_id must be in 1..8; Ignore cannot be dominant")
    return df.sort_values("filename").reset_index(drop=True)


def add_quantile_bins(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    result = df.copy()
    config: dict[str, Any] = {}
    for class_id in RARE_CLASS_IDS:
        slug = SLUGS[class_id]
        ratio_column = f"{slug}_ratio"
        bin_column = f"{slug}_ratio_bin"
        present = result[ratio_column] > 0
        values = result.loc[present, ratio_column]
        labels, edges = pd.qcut(values, q=4, labels=False, retbins=True, duplicates="drop")
        result[bin_column] = -1
        result.loc[present, bin_column] = labels.astype(int).to_numpy()
        bin_count = int(len(edges) - 1)
        counts = result.loc[present, bin_column].value_counts().sort_index()
        config[slug] = {
            "class_id": class_id,
            "method": "pandas.qcut_nonzero_duplicates_drop",
            "requested_bins": 4,
            "actual_bins": bin_count,
            "edges": [float(value) for value in edges],
            "overall_counts": {str(int(k)): int(v) for k, v in counts.items()},
            "duplicate_edge_reduction": bin_count < 4,
        }
    return result, config


def build_feature_space(df: pd.DataFrame) -> FeatureSpace:
    blocks: list[np.ndarray] = []
    names: list[str] = []
    groups: list[str] = []
    weights: list[float] = []

    def add_group(group: str, block: np.ndarray, block_names: Iterable[str]) -> None:
        block = np.asarray(block, dtype=np.float64)
        if block.ndim == 1:
            block = block[:, None]
        block_names_list = list(block_names)
        if block.shape[1] != len(block_names_list):
            raise ValueError(f"Feature name mismatch for group {group}")
        nonzero = block.sum(axis=0) > 0
        block = block[:, nonzero]
        block_names_list = [name for name, keep in zip(block_names_list, nonzero) if keep]
        if not block_names_list:
            return
        per_feature_weight = GROUP_WEIGHTS[group] / len(block_names_list)
        blocks.append(block)
        names.extend(block_names_list)
        groups.extend([group] * len(block_names_list))
        weights.extend([per_feature_weight] * len(block_names_list))

    add_group("fold_size", np.ones(len(df)), ["image_count"])

    presence = np.column_stack([
        (df[f"{SLUGS[class_id]}_pixels"].to_numpy() > 0).astype(float)
        for class_id in range(9)
    ])
    add_group("class_presence", presence, [f"presence_{SLUGS[i]}" for i in range(9)])

    pixel_mass = df[[f"{SLUGS[i]}_ratio" for i in range(9)]].to_numpy(dtype=float)
    add_group("class_pixel_mass", pixel_mass, [f"pixel_mass_{SLUGS[i]}" for i in range(9)])

    rare_blocks = []
    rare_names = []
    for class_id in RARE_CLASS_IDS:
        slug = SLUGS[class_id]
        values = df[f"{slug}_ratio_bin"].to_numpy(dtype=int)
        for bin_id in sorted(value for value in np.unique(values) if value >= 0):
            rare_blocks.append((values == bin_id).astype(float))
            rare_names.append(f"{slug}_ratio_bin_{bin_id}")
    add_group("rare_ratio_bins", np.column_stack(rare_blocks), rare_names)

    dominant_ids = df["dominant_class_id"].to_numpy(dtype=int)
    add_group(
        "dominant_class",
        np.column_stack([(dominant_ids == class_id).astype(float) for class_id in range(1, 9)]),
        [f"dominant_{SLUGS[i]}" for i in range(1, 9)],
    )

    class_counts = df["num_present_classes"].to_numpy(dtype=int)
    observed_counts = sorted(np.unique(class_counts).tolist())
    add_group(
        "num_present_classes",
        np.column_stack([(class_counts == value).astype(float) for value in observed_counts]),
        [f"num_present_classes_{value}" for value in observed_counts],
    )

    ignore_presence = (df["ignore_pixels"].to_numpy() > 0).astype(float)
    ignore_ratio = df["ignore_ratio"].to_numpy(dtype=float)
    add_group(
        "ignore_extra",
        np.column_stack([ignore_presence, ignore_ratio]),
        ["ignore_presence_extra", "ignore_pixel_mass_extra"],
    )

    matrix = np.column_stack(blocks)
    feature_weights = np.asarray(weights, dtype=np.float64)
    totals = matrix.sum(axis=0)
    targets = np.outer(FOLD_TARGETS / FOLD_TARGETS.sum(), totals)
    scales = np.maximum(targets, 1e-12)
    return FeatureSpace(matrix, names, groups, feature_weights, targets, scales)


def objective(feature_sums: np.ndarray, space: FeatureSpace) -> float:
    squared = ((feature_sums - space.targets) / space.scales) ** 2
    fold_multipliers = np.ones(NUM_FOLDS, dtype=float)
    fold_multipliers[VALIDATION_FOLD] += VALIDATION_FOCUS_WEIGHT
    return float(np.sum(squared * space.weights[None, :] * fold_multipliers[:, None]))


def greedy_assignment(space: FeatureSpace, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = space.matrix.shape[0]
    feature_sums = np.zeros_like(space.targets)
    sizes = np.zeros(NUM_FOLDS, dtype=np.int64)
    assignment = np.full(n, -1, dtype=np.int8)

    target_mean = np.maximum(space.matrix.sum(axis=0) / NUM_FOLDS, 1e-12)
    difficulty = np.sum(
        np.abs(space.matrix) * space.weights[None, :] / target_mean[None, :], axis=1
    )
    # Small deterministic perturbation diversifies starts while retaining the
    # rare/heavy-first ordering.
    priority = difficulty * (1.0 + rng.normal(0.0, 0.035, size=n))
    tie_breaker = rng.random(n)
    order = np.lexsort((tie_breaker, -priority))

    fold_multipliers = np.ones(NUM_FOLDS, dtype=float)
    fold_multipliers[VALIDATION_FOLD] += VALIDATION_FOCUS_WEIGHT
    for sample_index in order:
        x = space.matrix[sample_index]
        candidate_scores = np.full(NUM_FOLDS, np.inf)
        for fold in range(NUM_FOLDS):
            if sizes[fold] >= FOLD_TARGETS[fold]:
                continue
            before = ((feature_sums[fold] - space.targets[fold]) / space.scales[fold]) ** 2
            after = ((feature_sums[fold] + x - space.targets[fold]) / space.scales[fold]) ** 2
            candidate_scores[fold] = fold_multipliers[fold] * np.sum((after - before) * space.weights)
        best_value = np.min(candidate_scores)
        best_folds = np.flatnonzero(np.isclose(candidate_scores, best_value, rtol=0, atol=1e-14))
        fold = int(best_folds[rng.integers(len(best_folds))])
        assignment[sample_index] = fold
        sizes[fold] += 1
        feature_sums[fold] += x

    if not np.array_equal(sizes, FOLD_TARGETS):
        raise RuntimeError(f"Greedy assignment produced incorrect fold sizes: {sizes.tolist()}")
    return assignment, feature_sums


def improve_by_swaps(
    assignment: np.ndarray,
    feature_sums: np.ndarray,
    space: FeatureSpace,
    seed: int,
    iterations: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    rng = np.random.default_rng(seed ^ 0x5DEECE66D)
    members = [np.flatnonzero(assignment == fold).tolist() for fold in range(NUM_FOLDS)]
    accepted = 0
    fold_multipliers = np.ones(NUM_FOLDS, dtype=float)
    fold_multipliers[VALIDATION_FOLD] += VALIDATION_FOCUS_WEIGHT

    for _ in range(iterations):
        fold_a = int(rng.integers(NUM_FOLDS))
        fold_b_raw = int(rng.integers(NUM_FOLDS - 1))
        fold_b = fold_b_raw + (fold_b_raw >= fold_a)
        pos_a = int(rng.integers(len(members[fold_a])))
        pos_b = int(rng.integers(len(members[fold_b])))
        index_a = members[fold_a][pos_a]
        index_b = members[fold_b][pos_b]
        delta = space.matrix[index_b] - space.matrix[index_a]
        if not np.any(delta):
            continue

        old_a = ((feature_sums[fold_a] - space.targets[fold_a]) / space.scales[fold_a]) ** 2
        old_b = ((feature_sums[fold_b] - space.targets[fold_b]) / space.scales[fold_b]) ** 2
        new_a = ((feature_sums[fold_a] + delta - space.targets[fold_a]) / space.scales[fold_a]) ** 2
        new_b = ((feature_sums[fold_b] - delta - space.targets[fold_b]) / space.scales[fold_b]) ** 2
        change = (
            fold_multipliers[fold_a] * np.sum((new_a - old_a) * space.weights)
            + fold_multipliers[fold_b] * np.sum((new_b - old_b) * space.weights)
        )
        if change < -1e-15:
            feature_sums[fold_a] += delta
            feature_sums[fold_b] -= delta
            assignment[index_a] = fold_b
            assignment[index_b] = fold_a
            members[fold_a][pos_a] = index_b
            members[fold_b][pos_b] = index_a
            accepted += 1
    return assignment, feature_sums, accepted


def optimize(df: pd.DataFrame, space: FeatureSpace, seed: int, starts: int, swap_iterations: int) -> tuple[np.ndarray, list[dict[str, Any]], int]:
    if starts < 1:
        raise ValueError("--starts must be at least 1")
    if swap_iterations < 0:
        raise ValueError("--swap-iterations cannot be negative")
    best_assignment = None
    best_score = float("inf")
    best_seed = seed
    run_records = []
    for start_index in range(starts):
        start_seed = seed + start_index * 1009
        assignment, sums = greedy_assignment(space, start_seed)
        greedy_score = objective(sums, space)
        assignment, sums, accepted = improve_by_swaps(
            assignment, sums, space, start_seed, swap_iterations,
        )
        final_score = objective(sums, space)
        run_records.append({
            "start_index": start_index,
            "start_seed": start_seed,
            "greedy_objective": greedy_score,
            "final_objective": final_score,
            "accepted_swaps": accepted,
        })
        print(
            f"Start {start_index + 1}/{starts}: seed={start_seed}, "
            f"objective={greedy_score:.8f} -> {final_score:.8f}, swaps={accepted}"
        )
        if final_score < best_score:
            best_score = final_score
            best_assignment = assignment.copy()
            best_seed = start_seed
    assert best_assignment is not None
    return best_assignment, run_records, best_seed


def subset_definitions(assignment: np.ndarray) -> list[tuple[str, np.ndarray]]:
    definitions: list[tuple[str, np.ndarray]] = [("Whole Dataset", np.ones(len(assignment), dtype=bool))]
    definitions.extend((f"Fold {fold}", assignment == fold) for fold in range(NUM_FOLDS))
    definitions.extend([
        ("Current Train", assignment != VALIDATION_FOLD),
        ("Current Val", assignment == VALIDATION_FOLD),
    ])
    return definitions


def build_statistics(
    df: pd.DataFrame,
    assignment: np.ndarray,
    rare_bin_config: dict[str, Any],
) -> dict[str, pd.DataFrame]:
    definitions = subset_definitions(assignment)
    whole_pixels = np.array([df[f"{SLUGS[i]}_pixels"].sum() for i in range(9)], dtype=np.float64)
    whole_total_pixels = float(whole_pixels.sum())
    whole_presence = np.array([(df[f"{SLUGS[i]}_pixels"] > 0).sum() for i in range(9)], dtype=np.float64)
    whole_image_frequency = whole_presence / len(df)
    whole_pixel_ratio = whole_pixels / whole_total_pixels

    summary_rows = []
    class_rows = []
    rare_rows = []
    dominant_rows = []
    num_class_rows = []
    ignore_rows = []

    for subset_name, mask in definitions:
        subset = df.loc[mask]
        image_count = len(subset)
        summary_rows.append({"subset": subset_name, "image_count": image_count})
        pixel_counts = np.array([subset[f"{SLUGS[i]}_pixels"].sum() for i in range(9)], dtype=np.float64)
        total_pixels = float(pixel_counts.sum())
        for class_id, class_name in CLASS_NAMES.items():
            presence_count = int((subset[f"{SLUGS[class_id]}_pixels"] > 0).sum())
            image_frequency = presence_count / image_count
            pixel_ratio = pixel_counts[class_id] / total_pixels
            image_abs = image_frequency - whole_image_frequency[class_id]
            pixel_abs = pixel_ratio - whole_pixel_ratio[class_id]
            class_rows.append({
                "subset": subset_name,
                "image_count_total": image_count,
                "class_id": class_id,
                "class_name": class_name,
                "class_image_count": presence_count,
                "class_image_frequency": image_frequency,
                "class_pixel_count": int(pixel_counts[class_id]),
                "class_pixel_ratio": pixel_ratio,
                "image_frequency_diff": image_abs,
                "image_frequency_absolute_difference": abs(image_abs),
                "image_frequency_relative_difference": image_abs / whole_image_frequency[class_id] if whole_image_frequency[class_id] else float("nan"),
                "pixel_ratio_diff": pixel_abs,
                "pixel_ratio_absolute_difference": abs(pixel_abs),
                "pixel_ratio_relative_difference": pixel_abs / whole_pixel_ratio[class_id] if whole_pixel_ratio[class_id] else float("nan"),
            })

        for class_id in RARE_CLASS_IDS:
            slug = SLUGS[class_id]
            bin_column = f"{slug}_ratio_bin"
            present_count = int((subset[bin_column] >= 0).sum())
            overall_present = int((df[bin_column] >= 0).sum())
            for bin_id in range(rare_bin_config[slug]["actual_bins"]):
                count = int((subset[bin_column] == bin_id).sum())
                overall_count = int((df[bin_column] == bin_id).sum())
                share = count / present_count if present_count else float("nan")
                overall_share = overall_count / overall_present if overall_present else float("nan")
                edges = rare_bin_config[slug]["edges"]
                rare_rows.append({
                    "subset": subset_name,
                    "class_id": class_id,
                    "class_name": CLASS_NAMES[class_id],
                    "ratio_bin": bin_id,
                    "lower_edge": edges[bin_id],
                    "upper_edge": edges[bin_id + 1],
                    "class_present_count": present_count,
                    "bin_image_count": count,
                    "bin_share_within_class_present": share,
                    "overall_bin_share_within_class_present": overall_share,
                    "bin_share_diff": share - overall_share,
                    "bin_share_absolute_difference": abs(share - overall_share),
                })

        dominant_counts = subset["dominant_class_id"].astype(int).value_counts()
        overall_dominant = df["dominant_class_id"].astype(int).value_counts()
        for class_id in range(1, 9):
            count = int(dominant_counts.get(class_id, 0))
            overall_frequency = int(overall_dominant.get(class_id, 0)) / len(df)
            frequency = count / image_count
            dominant_rows.append({
                "subset": subset_name, "class_id": class_id,
                "class_name": CLASS_NAMES[class_id], "image_count": count,
                "frequency": frequency, "overall_frequency": overall_frequency,
                "frequency_diff": frequency - overall_frequency,
                "frequency_absolute_difference": abs(frequency - overall_frequency),
            })

        observed_counts = sorted(df["num_present_classes"].astype(int).unique())
        for count_value in observed_counts:
            count = int((subset["num_present_classes"] == count_value).sum())
            overall_frequency = float((df["num_present_classes"] == count_value).mean())
            frequency = count / image_count
            num_class_rows.append({
                "subset": subset_name, "num_present_classes": count_value,
                "image_count": count, "frequency": frequency,
                "overall_frequency": overall_frequency,
                "frequency_diff": frequency - overall_frequency,
                "frequency_absolute_difference": abs(frequency - overall_frequency),
            })

        ignore_presence = int((subset["ignore_pixels"] > 0).sum())
        ignore_rows.append({
            "subset": subset_name,
            "image_count": image_count,
            "ignore_image_count": ignore_presence,
            "ignore_image_frequency": ignore_presence / image_count,
            "ignore_pixel_count": int(subset["ignore_pixels"].sum()),
            "ignore_pixel_ratio": float(subset["ignore_pixels"].sum() / total_pixels),
            "ignore_ratio_mean_all_images": float(subset["ignore_ratio"].mean()),
            "ignore_ratio_mean_when_present": float(subset.loc[subset["ignore_ratio"] > 0, "ignore_ratio"].mean()),
            "ignore_ratio_median_when_present": float(subset.loc[subset["ignore_ratio"] > 0, "ignore_ratio"].median()),
        })

    return {
        "split_summary": pd.DataFrame(summary_rows),
        "split_class_statistics": pd.DataFrame(class_rows),
        "rare_ratio_bin_statistics": pd.DataFrame(rare_rows),
        "dominant_class_statistics": pd.DataFrame(dominant_rows),
        "num_present_classes_statistics": pd.DataFrame(num_class_rows),
        "ignore_statistics": pd.DataFrame(ignore_rows),
    }


def acceptance_checks(df: pd.DataFrame, assignment: np.ndarray, stats: dict[str, pd.DataFrame]) -> dict[str, Any]:
    filenames = df["filename"].astype(str)
    fold_counts = np.bincount(assignment, minlength=NUM_FOLDS)
    train_names = set(filenames[assignment != VALIDATION_FOLD])
    val_names = set(filenames[assignment == VALIDATION_FOLD])
    all_names = set(filenames)
    class_stats = stats["split_class_statistics"]
    folds = class_stats[class_stats["subset"].str.startswith("Fold ")]
    missing_class_rows = folds[folds["class_image_count"] == 0]
    val_class = class_stats[class_stats["subset"] == "Current Val"]
    rare_val = stats["rare_ratio_bin_statistics"]
    rare_val = rare_val[rare_val["subset"] == "Current Val"]
    dominant_val = stats["dominant_class_statistics"]
    dominant_val = dominant_val[dominant_val["subset"] == "Current Val"]
    num_val = stats["num_present_classes_statistics"]
    num_val = num_val[num_val["subset"] == "Current Val"]
    checks = {
        "assignment_row_count": len(assignment),
        "unique_filename_count": len(all_names),
        "all_images_assigned_once": len(assignment) == 6996 and len(all_names) == 6996 and np.all((assignment >= 0) & (assignment < NUM_FOLDS)),
        "fold_sizes": {str(i): int(fold_counts[i]) for i in range(NUM_FOLDS)},
        "fold_sizes_match_targets": bool(np.array_equal(fold_counts, FOLD_TARGETS)),
        "validation_count": len(val_names),
        "train_count": len(train_names),
        "train_val_intersection_count": len(train_names & val_names),
        "train_val_disjoint": not bool(train_names & val_names),
        "train_val_union_matches_all": (train_names | val_names) == all_names,
        "every_class_present_in_every_fold": missing_class_rows.empty,
        "missing_class_fold_pairs": missing_class_rows[["subset", "class_name"]].to_dict(orient="records"),
        "fold0_max_class_image_frequency_absolute_difference": float(val_class["image_frequency_absolute_difference"].max()),
        "fold0_max_class_image_frequency_difference_class": str(val_class.loc[val_class["image_frequency_absolute_difference"].idxmax(), "class_name"]),
        "fold0_max_class_pixel_ratio_absolute_difference": float(val_class["pixel_ratio_absolute_difference"].max()),
        "fold0_max_class_pixel_ratio_difference_class": str(val_class.loc[val_class["pixel_ratio_absolute_difference"].idxmax(), "class_name"]),
        "fold0_max_rare_bin_share_absolute_difference": float(rare_val["bin_share_absolute_difference"].max()),
        "fold0_max_dominant_class_frequency_absolute_difference": float(dominant_val["frequency_absolute_difference"].max()),
        "fold0_max_num_present_classes_frequency_absolute_difference": float(num_val["frequency_absolute_difference"].max()),
    }
    checks["fold0_representative_thresholds"] = {
        "class_image_frequency_max_abs_diff_le_0.005": checks["fold0_max_class_image_frequency_absolute_difference"] <= 0.005,
        "class_pixel_ratio_max_abs_diff_le_0.005": checks["fold0_max_class_pixel_ratio_absolute_difference"] <= 0.005,
        "rare_bin_share_max_abs_diff_le_0.03": checks["fold0_max_rare_bin_share_absolute_difference"] <= 0.03,
    }
    checks["fold0_representative"] = all(checks["fold0_representative_thresholds"].values())
    checks["all_hard_checks_pass"] = all([
        checks["all_images_assigned_once"], checks["fold_sizes_match_targets"],
        checks["validation_count"] == 1399, checks["train_count"] == 5597,
        checks["train_val_disjoint"], checks["train_val_union_matches_all"],
        checks["every_class_present_in_every_fold"],
    ])
    return checks


def format_percentage(value: float) -> str:
    return "n/a" if pd.isna(value) else f"{value:.4%}"


def markdown_matrix(
    stats: pd.DataFrame,
    value_column: str,
    subsets: list[str],
) -> str:
    header = "| Class | " + " | ".join(subsets) + " |"
    separator = "|---|" + "---:|" * len(subsets)
    rows = [header, separator]
    for class_id in range(9):
        row = [CLASS_NAMES[class_id]]
        for subset in subsets:
            value = stats.loc[
                (stats["subset"] == subset) & (stats["class_id"] == class_id), value_column
            ].iloc[0]
            row.append(format_percentage(float(value)))
        rows.append("| " + " | ".join(row) + " |")
    return "\n".join(rows)


def write_report(
    path: Path,
    stats: dict[str, pd.DataFrame],
    checks: dict[str, Any],
    rare_config: dict[str, Any],
    config: dict[str, Any],
) -> None:
    class_stats = stats["split_class_statistics"]
    subsets = ["Whole Dataset"] + [f"Fold {i}" for i in range(NUM_FOLDS)]
    fold_size_rows = ["| Subset | Images |", "|---|---:|"]
    for row in stats["split_summary"].itertuples(index=False):
        fold_size_rows.append(f"| {row.subset} | {row.image_count:,} |")

    current_rows = [
        "| Class | Train image freq | Val image freq | Train pixel ratio | Val pixel ratio |",
        "|---|---:|---:|---:|---:|",
    ]
    for class_id in range(9):
        train = class_stats[(class_stats["subset"] == "Current Train") & (class_stats["class_id"] == class_id)].iloc[0]
        val = class_stats[(class_stats["subset"] == "Current Val") & (class_stats["class_id"] == class_id)].iloc[0]
        current_rows.append(
            f"| {CLASS_NAMES[class_id]} | {train.class_image_frequency:.4%} | {val.class_image_frequency:.4%} | "
            f"{train.class_pixel_ratio:.4%} | {val.class_pixel_ratio:.4%} |"
        )

    rare_lines = []
    for class_id in RARE_CLASS_IDS:
        class_name = CLASS_NAMES[class_id]
        whole = class_stats[(class_stats["subset"] == "Whole Dataset") & (class_stats["class_id"] == class_id)].iloc[0]
        train = class_stats[(class_stats["subset"] == "Current Train") & (class_stats["class_id"] == class_id)].iloc[0]
        val = class_stats[(class_stats["subset"] == "Current Val") & (class_stats["class_id"] == class_id)].iloc[0]
        rare_lines.append(
            f"- **{class_name}:** overall image/pixel frequency {whole.class_image_frequency:.4%} / {whole.class_pixel_ratio:.4%}; "
            f"Train {train.class_image_frequency:.4%} / {train.class_pixel_ratio:.4%}; "
            f"Validation {val.class_image_frequency:.4%} / {val.class_pixel_ratio:.4%}."
        )

    rare_val = stats["rare_ratio_bin_statistics"]
    rare_val = rare_val[rare_val["subset"].isin(["Whole Dataset", "Current Train", "Current Val"])]
    rare_bin_lines = [
        "| Class | Bin | Overall count | Train count | Val count | Overall share | Train share | Val share |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for class_id in RARE_CLASS_IDS:
        bins = rare_config[SLUGS[class_id]]["actual_bins"]
        for bin_id in range(bins):
            records = {
                name: rare_val[(rare_val["subset"] == name) & (rare_val["class_id"] == class_id) & (rare_val["ratio_bin"] == bin_id)].iloc[0]
                for name in ["Whole Dataset", "Current Train", "Current Val"]
            }
            rare_bin_lines.append(
                f"| {CLASS_NAMES[class_id]} | Q{bin_id + 1} | {records['Whole Dataset'].bin_image_count:,} | "
                f"{records['Current Train'].bin_image_count:,} | {records['Current Val'].bin_image_count:,} | "
                f"{records['Whole Dataset'].bin_share_within_class_present:.2%} | "
                f"{records['Current Train'].bin_share_within_class_present:.2%} | "
                f"{records['Current Val'].bin_share_within_class_present:.2%} |"
            )

    dominant = stats["dominant_class_statistics"]
    dominant_lines = ["| Dominant class | Train | Validation |", "|---|---:|---:|"]
    for class_id in range(1, 9):
        train = dominant[(dominant["subset"] == "Current Train") & (dominant["class_id"] == class_id)].iloc[0]
        val = dominant[(dominant["subset"] == "Current Val") & (dominant["class_id"] == class_id)].iloc[0]
        dominant_lines.append(f"| {CLASS_NAMES[class_id]} | {train.frequency:.4%} | {val.frequency:.4%} |")
    vehicle_dominant_whole = int(dominant[
        (dominant["subset"] == "Whole Dataset") & (dominant["class_id"] == 8)
    ]["image_count"].iloc[0])
    vehicle_dominant_val = int(dominant[
        (dominant["subset"] == "Current Val") & (dominant["class_id"] == 8)
    ]["image_count"].iloc[0])
    vehicle_present_val = int(class_stats[
        (class_stats["subset"] == "Current Val") & (class_stats["class_id"] == 8)
    ]["class_image_count"].iloc[0])

    num_stats = stats["num_present_classes_statistics"]
    num_lines = ["| Effective classes/image | Train | Validation |", "|---:|---:|---:|"]
    for value in sorted(num_stats["num_present_classes"].unique()):
        train = num_stats[(num_stats["subset"] == "Current Train") & (num_stats["num_present_classes"] == value)].iloc[0]
        val = num_stats[(num_stats["subset"] == "Current Val") & (num_stats["num_present_classes"] == value)].iloc[0]
        num_lines.append(f"| {value} | {train.frequency:.4%} | {val.frequency:.4%} |")

    ignore = stats["ignore_statistics"].set_index("subset")
    assessment = "Fold 0 is sufficiently representative for the current fixed validation set." if checks["fold0_representative"] else "Fold 0 does not meet one or more stated representativeness thresholds; regeneration should be considered."
    report = f"""# Dataset Split Report

## 1. Strategy

The 6,996 audited training images are assigned to five fixed folds. Fold 0 is the current Validation set; Folds 1–4 form the current Train set. A plain random split or a single-label stratification would not control Agricultural-heavy images, Vehicle pixel scarcity, rare-class ratio distributions, or Ignore concentration.

The deterministic optimizer uses normalized feature groups for class presence, class pixel mass, nonzero ratio quantile bins for Water/Barren/Agricultural/Vehicle, dominant class, effective-class count, and Ignore. Rare/heavy samples are assigned first by greedy minimum objective increase. Fixed-size cross-fold swaps then reduce the same objective without changing fold sizes. Multiple deterministic starts are compared, and the lowest objective is retained.

## 2. Fold Sizes

{chr(10).join(fold_size_rows)}

## 3. Class Image Frequency

{markdown_matrix(class_stats, 'class_image_frequency', subsets)}

Fold 0 maximum absolute class-frequency deviation from Overall is {checks['fold0_max_class_image_frequency_absolute_difference']:.4%}, for {checks['fold0_max_class_image_frequency_difference_class']}.

## 4. Class Pixel Distribution

{markdown_matrix(class_stats, 'class_pixel_ratio', subsets)}

Fold 0 maximum absolute class pixel-ratio deviation from Overall is {checks['fold0_max_class_pixel_ratio_absolute_difference']:.4%}, for {checks['fold0_max_class_pixel_ratio_difference_class']}. Absolute differences are the primary diagnostic; relative errors are also retained in `split_class_statistics.csv` but can look large for small classes.

## 5. Rare Classes

{chr(10).join(rare_lines)}

Vehicle remains distinct: its image frequency is not extremely low, but its pixel ratio is the smallest effective-class pixel mass. Agricultural presence is low while its within-image coverage is often large. Water and Barren are controlled by both presence and nonzero-ratio quantile bin.

Rare-class nonzero ratio bins:

{chr(10).join(rare_bin_lines)}

Quantile edges and duplicate-edge handling are recorded in `split_config.json`. Bin shares above are conditional on that class being present.

## 6. Current Train vs Validation

{chr(10).join(current_rows)}

Ignore comparison:

- Train: {ignore.loc['Current Train', 'ignore_image_count']:,} images ({ignore.loc['Current Train', 'ignore_image_frequency']:.4%}), pixel ratio {ignore.loc['Current Train', 'ignore_pixel_ratio']:.4%}.
- Validation: {ignore.loc['Current Val', 'ignore_image_count']:,} images ({ignore.loc['Current Val', 'ignore_image_frequency']:.4%}), pixel ratio {ignore.loc['Current Val', 'ignore_pixel_ratio']:.4%}.

Dominant-class distribution:

{chr(10).join(dominant_lines)}

Vehicle is the dominant class in only {vehicle_dominant_whole} images in the entire dataset, so this dominant-class category cannot appear in all five folds. Fold 0 contains {vehicle_dominant_val} such images. This does not mean Vehicle is absent: Fold 0 contains {vehicle_present_val} Vehicle-present images and its Vehicle pixel ratio is matched to Overall. The unavoidable dominant-class discreteness is not a reason to regenerate the split.

Effective-class-count distribution:

{chr(10).join(num_lines)}

The maximum Validation deviation in rare-bin conditional share is {checks['fold0_max_rare_bin_share_absolute_difference']:.4%}; dominant-class frequency is {checks['fold0_max_dominant_class_frequency_absolute_difference']:.4%}; effective-class-count frequency is {checks['fold0_max_num_present_classes_frequency_absolute_difference']:.4%}.

## 7. Validation Quality Assessment

**{assessment}**

- All 6,996 filenames are assigned exactly once: {checks['all_images_assigned_once']}.
- Fold sizes match 1,399/1,399/1,399/1,399/1,400: {checks['fold_sizes_match_targets']}.
- Train and Validation are disjoint and cover all filenames: {checks['train_val_disjoint'] and checks['train_val_union_matches_all']}.
- Every class, including Ignore, occurs in every fold: {checks['every_class_present_in_every_fold']}.
- Fold 0 image-frequency maximum absolute difference <=0.5 percentage points: {checks['fold0_representative_thresholds']['class_image_frequency_max_abs_diff_le_0.005']}.
- Fold 0 pixel-ratio maximum absolute difference <=0.5 percentage points: {checks['fold0_representative_thresholds']['class_pixel_ratio_max_abs_diff_le_0.005']}.
- Fold 0 rare-bin share maximum absolute difference <=3 percentage points: {checks['fold0_representative_thresholds']['rare_bin_share_max_abs_diff_le_0.03']}.

No discrepancy is hidden: signed, absolute, and relative differences for every class/subset are in `split_class_statistics.csv`.

## 8. Reproducibility

- Version: `{VERSION}`
- Algorithm: `{ALGORITHM_VERSION}`
- Base seed: {config['random_seed']}
- Selected start seed: {config['selected_start_seed']}
- Starts: {config['num_starts']}
- Swap iterations per start: {config['swap_iterations_per_start']:,}
- Validation fold: {VALIDATION_FOLD}
- Objective weights: `{json.dumps(GROUP_WEIGHTS, sort_keys=True)}`
- Fold 0 focus weight: {VALIDATION_FOCUS_WEIGHT}
- Dataset Audit CSV SHA-256: `{config['input_statistics_sha256']}`
- Script SHA-256: `{config['script_sha256']}`

The assignment is deterministic for the recorded input hash, script, seed, start count, swap count, and objective settings. No image or mask was copied, moved, renamed, or modified.
"""
    path.write_text(report, encoding="utf-8")


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def print_summary(stats: dict[str, pd.DataFrame], checks: dict[str, Any]) -> None:
    class_stats = stats["split_class_statistics"]
    print("\nFinal split summary")
    print("  Fold sizes:", checks["fold_sizes"])
    print(f"  Current Train / Val: {checks['train_count']} / {checks['validation_count']}")
    print(
        "  Fold0 max image-frequency abs diff: "
        f"{checks['fold0_max_class_image_frequency_absolute_difference']:.6%} "
        f"({checks['fold0_max_class_image_frequency_difference_class']})"
    )
    print(
        "  Fold0 max pixel-ratio abs diff: "
        f"{checks['fold0_max_class_pixel_ratio_absolute_difference']:.6%} "
        f"({checks['fold0_max_class_pixel_ratio_difference_class']})"
    )
    for class_id in [8, 7, 4, 5, 0]:
        train = class_stats[(class_stats["subset"] == "Current Train") & (class_stats["class_id"] == class_id)].iloc[0]
        val = class_stats[(class_stats["subset"] == "Current Val") & (class_stats["class_id"] == class_id)].iloc[0]
        print(
            f"  {CLASS_NAMES[class_id]} Train/Val image freq: "
            f"{train.class_image_frequency:.4%} / {val.class_image_frequency:.4%}; "
            f"pixel ratio: {train.class_pixel_ratio:.4%} / {val.class_pixel_ratio:.4%}"
        )
    print(f"  Fold0 representative: {checks['fold0_representative']}")


def main() -> int:
    args = parse_args()
    started = time.time()
    stats_csv = args.stats_csv.expanduser().resolve()
    dataset_root = args.dataset_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if not stats_csv.is_file():
        raise FileNotFoundError(f"Dataset Audit CSV not found: {stats_csv}")
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite and not args.dry_run:
        raise FileExistsError(
            f"Refusing to overwrite existing split directory: {output_dir}. Use --overwrite explicitly."
        )

    manifest_before = source_manifest(dataset_root)
    input_hash = sha256_file(stats_csv)
    script_hash = sha256_file(Path(__file__).resolve())
    print(f"Reading {stats_csv}")
    df = validate_input(pd.read_csv(stats_csv))
    df, rare_config = add_quantile_bins(df)
    space = build_feature_space(df)
    print(
        f"Optimizing {len(df)} images with {space.matrix.shape[1]} normalized features, "
        f"{args.starts} starts, {args.swap_iterations} swaps/start"
    )
    assignment, run_records, selected_seed = optimize(
        df, space, args.seed, args.starts, args.swap_iterations,
    )
    stats = build_statistics(df, assignment, rare_config)
    checks = acceptance_checks(df, assignment, stats)
    manifest_after = source_manifest(dataset_root)
    checks["dataset_manifest_unchanged"] = manifest_before == manifest_after
    checks["dataset_file_count_before"] = manifest_before["file_count"]
    checks["dataset_file_count_after"] = manifest_after["file_count"]
    checks["all_hard_checks_pass"] = bool(checks["all_hard_checks_pass"] and checks["dataset_manifest_unchanged"])
    print_summary(stats, checks)

    if not checks["all_hard_checks_pass"]:
        raise RuntimeError(f"Hard split acceptance checks failed: {checks}")
    if args.dry_run:
        print("Dry run complete; no files written.")
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    assignment_df = pd.DataFrame({"filename": df["filename"], "fold": assignment}).sort_values("filename")
    assignment_df.to_csv(output_dir / "fold_assignment.csv", index=False, encoding="utf-8-sig")
    train_names = assignment_df.loc[assignment_df["fold"] != VALIDATION_FOLD, "filename"].tolist()
    val_names = assignment_df.loc[assignment_df["fold"] == VALIDATION_FOLD, "filename"].tolist()
    (output_dir / "train.txt").write_text("\n".join(train_names) + "\n", encoding="utf-8")
    (output_dir / "val.txt").write_text("\n".join(val_names) + "\n", encoding="utf-8")

    for filename, table in stats.items():
        table.to_csv(output_dir / f"{filename}.csv", index=False, encoding="utf-8-sig", float_format="%.12g")
    pd.DataFrame(run_records).to_csv(output_dir / "optimization_runs.csv", index=False, encoding="utf-8-sig", float_format="%.12g")

    config = {
        "version": VERSION,
        "algorithm_version": ALGORITHM_VERSION,
        "random_seed": args.seed,
        "selected_start_seed": selected_seed,
        "num_folds": NUM_FOLDS,
        "validation_fold": VALIDATION_FOLD,
        "fold_size_targets": {str(i): int(FOLD_TARGETS[i]) for i in range(NUM_FOLDS)},
        "balancing_features": sorted(set(space.groups)),
        "feature_names": space.names,
        "objective": "sum weighted squared relative deviations from capacity-proportional feature targets",
        "objective_group_weights": GROUP_WEIGHTS,
        "validation_fold_focus_weight": VALIDATION_FOCUS_WEIGHT,
        "num_starts": args.starts,
        "start_seed_step": 1009,
        "swap_iterations_per_start": args.swap_iterations,
        "rare_class_bins": rare_config,
        "input_statistics_csv": stats_csv,
        "input_statistics_sha256": input_hash,
        "script_sha256": script_hash,
        "selected_objective": min(record["final_objective"] for record in run_records),
        "runtime_seconds": time.time() - started,
        "acceptance_checks": checks,
    }
    (output_dir / "split_config.json").write_text(
        json.dumps(json_safe(config), indent=2, ensure_ascii=False), encoding="utf-8",
    )
    (output_dir / "split_statistics.json").write_text(
        json.dumps(
            json_safe({
                "acceptance_checks": checks,
                "class_statistics": stats["split_class_statistics"].to_dict(orient="records"),
                "rare_ratio_bins": stats["rare_ratio_bin_statistics"].to_dict(orient="records"),
                "dominant_class": stats["dominant_class_statistics"].to_dict(orient="records"),
                "num_present_classes": stats["num_present_classes_statistics"].to_dict(orient="records"),
                "ignore": stats["ignore_statistics"].to_dict(orient="records"),
            }),
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    write_report(output_dir / "SPLIT_REPORT.md", stats, checks, rare_config, config)
    print(f"Outputs written to {output_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Split creation interrupted.", file=sys.stderr)
        raise SystemExit(130)
