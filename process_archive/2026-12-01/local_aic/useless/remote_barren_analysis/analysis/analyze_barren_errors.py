from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm
from ultralytics import YOLO

from analysis.barren_metrics import (
    BARREN_INDEX,
    area_bin_statistics,
    barren_confusion_tables,
    per_image_record,
    safe_divide,
    select_review_groups,
)
from analysis.barren_visuals import make_contact_sheets, render_panel
from common.labels import OFFICIAL_NAMES, yolo_to_official
from common.metrics import confusion_from_official, save_metrics
from common.paths import AIC_ROOT, CODE_ROOT, SPLIT_ROOT, TRAIN_IMAGES, TRAIN_MASKS, TRAIN_OUTPUT, read_names


EXPECTED_MODEL_SHA = "0d97be6fb3b8bea7cdf2c022b960bbbc9c89b4db4689a75ed8b4e1451eb30074"
EXPECTED_SPLIT_SHA = "6ce1613e15800f5d8a9ef4bbe46eb0997fd587376a94699d2cce523343d92f0a"
EXPECTED_COUNT = 1399
EXPECTED_BARREN_IOU = 0.5058454275131226
BARREN_IOU_TOLERANCE = 1e-4
ANALYSIS_PARENT = CODE_ROOT / "outputs" / "analysis"
DEFAULT_OUTPUT = ANALYSIS_PARENT / "barren_error_v1"


def chunked(items: list, size: int):
    if size < 1:
        raise ValueError("chunk size must be positive")
    for start in range(0, len(items), size):
        yield items[start : start + size]


def assert_barren_iou_close(
    actual: float,
    expected: float = EXPECTED_BARREN_IOU,
    tolerance: float = BARREN_IOU_TOLERANCE,
) -> None:
    difference = abs(float(actual) - float(expected))
    if difference > tolerance:
        raise RuntimeError(f"Barren IoU mismatch: {actual} vs {expected}; abs diff {difference} > {tolerance}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Offline Barren error analysis for frozen YOLO26l-sem Baseline v1")
    parser.add_argument("--model", type=Path, default=TRAIN_OUTPUT / "weights" / "best.pt")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_identity(
    model_path: Path,
    split_assignment: Path,
    names: list[str],
    expected_model_sha: str = EXPECTED_MODEL_SHA,
    expected_split_sha: str = EXPECTED_SPLIT_SHA,
    expected_count: int = EXPECTED_COUNT,
    image_root: Path | None = None,
    mask_root: Path | None = None,
) -> dict[str, object]:
    if len(names) != expected_count or len(names) != len(set(names)):
        raise ValueError(f"Expected {expected_count} unique validation names, got {len(names)} / {len(set(names))}")
    model_sha = sha256_file(model_path)
    split_sha = sha256_file(split_assignment)
    if model_sha != expected_model_sha:
        raise ValueError(f"Checkpoint SHA mismatch: {model_sha}")
    if split_sha != expected_split_sha:
        raise ValueError(f"Split SHA mismatch: {split_sha}")
    if (image_root is None) != (mask_root is None):
        raise ValueError("image_root and mask_root must be provided together")
    if image_root is not None and mask_root is not None:
        missing_images = [name for name in names if not (image_root / name).is_file()]
        missing_masks = [name for name in names if not (mask_root / name).is_file()]
        if missing_images or missing_masks:
            raise FileNotFoundError(f"Missing images={missing_images[:3]}, masks={missing_masks[:3]}")
    return {
        "model_path": str(model_path),
        "model_sha256": model_sha,
        "split_assignment": str(split_assignment),
        "split_sha256": split_sha,
        "validation_count": len(names),
    }


def _prepare_output(output: Path, overwrite: bool) -> Path:
    output = output.resolve()
    parent = ANALYSIS_PARENT.resolve()
    if output == parent or parent not in output.parents:
        raise ValueError(f"Output must be a child of {parent}: {output}")
    if output.exists():
        contents = list(output.iterdir())
        allowed_log_only = contents and all(item.name == "analysis.log" for item in contents)
        if contents and not overwrite and not allowed_log_only:
            raise FileExistsError(f"Non-empty analysis output exists: {output}")
        if overwrite:
            for item in contents:
                if item.name == "analysis.log":
                    continue
                if item.is_dir():
                    shutil.rmtree(item)
                else:
                    item.unlink()
    output.mkdir(parents=True, exist_ok=True)
    return output


def _visual_features(image: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    rgb = image.astype(np.float32) / 255.0
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.float32)
    barren = gt == 5
    return {
        "image_brightness": float(gray.mean()),
        "image_contrast": float(gray.std()),
        "image_saturation": float(hsv[:, :, 1].mean()),
        "barren_brightness": float(gray[barren].mean()),
        "barren_contrast": float(gray[barren].std()),
        "barren_saturation": float(hsv[:, :, 1][barren].mean()),
    }


def _markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    headers = "| " + " | ".join(columns) + " |"
    rule = "| " + " | ".join(["---"] * len(columns)) + " |"
    lines = [headers, rule]
    for _, row in frame.iterrows():
        values = []
        for column in columns:
            value = row[column]
            values.append(f"{value:.6f}" if isinstance(value, (float, np.floating)) else str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def _top_errors(table: pd.DataFrame, id_column: str, share_column: str) -> list[dict[str, object]]:
    filtered = table.loc[(table[id_column] != 5) & (table["pixel_count"] > 0)].copy()
    filtered = filtered.sort_values(["pixel_count", id_column], ascending=[False, True], kind="stable")
    return [
        {key: (value.item() if isinstance(value, np.generic) else value) for key, value in row.items()}
        for row in filtered.head(7).to_dict("records")
    ]


def _build_report(
    output: Path,
    summary: dict[str, object],
    gt_table: pd.DataFrame,
    pred_table: pd.DataFrame,
    bins: pd.DataFrame,
    rows: pd.DataFrame,
    groups: dict[str, list[str]],
) -> None:
    large = bins.loc[bins["area_bin"].isin(["(5%,20%]", "(20%,50%]", "(50%,100%]"]) & (bins["image_count"] > 0)]
    small = bins.loc[bins["area_bin"].isin(["(0,1%]", "(1%,5%]"]) & (bins["image_count"] > 0)]
    small_harder = bool(not small.empty and not large.empty and small["pixel_weighted_iou"].max() < large["pixel_weighted_iou"].min())
    area_conclusion = (
        "数据支持小面积 Barren 明显更难：两个不超过 5% 的 bin 的像素加权 IoU 均低于所有大于 5% 的非空 bin。"
        if small_harder
        else "按预设判据，数据不足以支持明确、单调的‘小面积越难’结论；应结合各 bin 数值和 contact sheets 人工复核。"
    )
    group_rows = []
    for name, filenames in groups.items():
        group = rows.loc[rows["filename"].isin(filenames)]
        group_rows.append({
            "group": name,
            "count": len(group),
            "mean_iou": float(group["iou"].mean()) if len(group) else 0.0,
            "mean_precision": float(group["precision"].mean()) if len(group) else 0.0,
            "mean_recall": float(group["recall"].mean()) if len(group) else 0.0,
            "total_fp": int(group["fp"].sum()),
            "total_fn": int(group["fn"].sum()),
        })
    group_frame = pd.DataFrame(group_rows)
    report = f"""# Barren Error Analysis Report v1

## 1. Baseline Identity

- best.pt: `{summary['model_path']}`
- best.pt SHA-256: `{summary['model_sha256']}`
- split: fixed v1 Fold0 (`{summary['split_sha256']}`)
- Validation images: {summary['total_val_images']}
- Baseline recorded mIoU: {summary['baseline_recorded_miou']:.9f}
- Baseline recorded Barren IoU: {summary['baseline_recorded_barren_iou']:.9f}
- Independently recomputed mIoU: {summary['recomputed_miou']:.9f}

## 2. Global Barren Metrics（程序直接统计）

- Precision: {summary['global_precision']:.9f}
- Recall: {summary['global_recall']:.9f}
- IoU: {summary['global_iou']:.9f}
- TP / FP / FN: {summary['global_tp']} / {summary['global_fp']} / {summary['global_fn']}
- GT Barren images / predicted Barren images: {summary['images_with_gt_barren']} / {summary['images_with_pred_barren']}

## 3. Barren → Other Classes（程序直接统计）

{_markdown_table(gt_table, ['predicted_class_id', 'predicted_class_name', 'pixel_count', 'share_of_true_barren'])}

除正确预测为 Barren 的对角项外，表中像素数最高的类别就是主要漏检去向。

## 4. Other Classes → Barren（程序直接统计）

{_markdown_table(pred_table, ['true_class_id', 'true_class_name', 'pixel_count', 'share_of_predicted_barren'])}

除 Barren 对角项外，表中像素数最高的类别就是主要误检来源。

## 5. Area Dependence（程序直接统计与预设判据推断）

{_markdown_table(bins, ['area_bin', 'image_count', 'mean_iou', 'median_iou', 'mean_precision', 'mean_recall', 'pixel_weighted_iou'])}

**基于数字的条件性判断：** {area_conclusion}

## 6. Worst / Highest-FN / Highest-FP Cases

{_markdown_table(group_frame, ['group', 'count', 'mean_iou', 'mean_precision', 'mean_recall', 'total_fp', 'total_fn'])}

这些排名是程序直接统计；程序无法仅凭像素指标可靠判断航拍场景的视觉语义原因。请人工查看 `contact_sheets/` 与对应分组目录，确认纹理、边界、色调、阴影或标注模式。

## 7. Best Cases

`best_iou` 组保留 25 张包含 GT Barren 且 IoU 最高的对照样本；请与失败组按相同颜色图例比较。

## 8. Evidence for Next Training Step

以下建议是由统计结果触发的实验假设，不是因果结论：

- 若全局 Recall 明显低于 Precision，且小面积 bin 更差，下一轮可单变量测试 Barren-aware sampling、Dice 或 Focal；每次只改变一个因素。
- 若主要 FP 来自 Background，不宜只暴力提高 Barren 权重，应优先检查负样本和两类边界。
- 若主要 FP/FN 与 Agricultural 或 Vegetation 成对出现，应针对纹理、颜色和语义可分性设计对照增强实验。
- `barren_visual_statistics.csv` 提供亮度、对比度、饱和度描述值；任何颜色增强决策仍需结合 contact sheets 人工确认。
- 大面积 Barren 若同样表现差，更支持 representation/category-separability 假设，而不是单纯的小目标面积假设。

## Evidence Boundary

- **事实：** CSV/JSON 中的像素计数、比例、指标、排名和 bin 汇总。
- **数字推断：** 上述按预设阈值产生的条件性训练建议。
- **仍需人工确认：** 具体视觉语义模式及其是否源于纹理、光照、场景或标注边界。
"""
    (output / "BARREN_ERROR_ANALYSIS_REPORT.md").write_text(report, encoding="utf-8")


def run(args: argparse.Namespace) -> dict[str, object]:
    started = time.time()
    all_names = read_names(SPLIT_ROOT / "val.txt")
    identity = validate_identity(
        args.model,
        SPLIT_ROOT / "fold_assignment.csv",
        all_names,
        image_root=TRAIN_IMAGES,
        mask_root=TRAIN_MASKS,
    )
    names = all_names[: args.limit] if args.limit else all_names
    output = _prepare_output(args.output, args.overwrite)
    predictions_dir = output / "predictions_official"
    predictions_dir.mkdir(exist_ok=True)
    model = YOLO(str(args.model), task="semantic")
    cm = np.zeros((8, 8), dtype=np.int64)
    records: list[dict[str, object]] = []
    with torch.inference_mode():
        progress = tqdm(total=len(names), desc="Barren analysis")
        for name_chunk in chunked(names, args.batch):
            path_chunk = [str(CODE_ROOT / "data_views" / "split_v1" / "images" / "val" / name) for name in name_chunk]
            results = model.predict(
                source=path_chunk,
                imgsz=1024,
                batch=args.batch,
                device=args.device,
                augment=False,
                verbose=False,
                stream=True,
            )
            seen = 0
            for result, name in zip(results, name_chunk):
                seen += 1
                if Path(result.path).name != name:
                    raise RuntimeError(f"Prediction order mismatch: {result.path} != {name}")
                if result.semantic_mask is None:
                    raise RuntimeError(f"No semantic mask for {name}")
                pred_yolo = result.semantic_mask.data.cpu().numpy().astype(np.uint8)
                gt = np.asarray(Image.open(TRAIN_MASKS / name), dtype=np.uint8)
                image = np.asarray(Image.open(TRAIN_IMAGES / name).convert("RGB"), dtype=np.uint8)
                if gt.shape != (1024, 1024) or image.shape != (1024, 1024, 3):
                    raise ValueError(f"Expected original 1024x1024 data for {name}, got image={image.shape}, gt={gt.shape}")
                if pred_yolo.shape != gt.shape:
                    pred_yolo = cv2.resize(pred_yolo, (1024, 1024), interpolation=cv2.INTER_NEAREST)
                pred = yolo_to_official(pred_yolo)
                Image.fromarray(pred).save(predictions_dir / name, optimize=True)
                row = per_image_record(name, gt, pred)
                if row["has_gt_barren"]:
                    row.update(_visual_features(image, gt))
                else:
                    row.update({key: np.nan for key in [
                        "image_brightness", "image_contrast", "image_saturation",
                        "barren_brightness", "barren_contrast", "barren_saturation",
                    ]})
                records.append(row)
                cm += confusion_from_official(gt, pred)
                progress.update(1)
            if seen != len(name_chunk):
                raise RuntimeError(f"Prediction count mismatch for chunk: {seen} != {len(name_chunk)}")
        progress.close()

    rows = pd.DataFrame(records).sort_values("filename", kind="stable").reset_index(drop=True)
    rows.to_csv(output / "per_image_barren_metrics.csv", index=False)
    rows.loc[rows["has_gt_barren"], [
        "filename", "iou", "precision", "recall", "gt_barren_ratio",
        "image_brightness", "image_contrast", "image_saturation",
        "barren_brightness", "barren_contrast", "barren_saturation",
    ]].to_csv(output / "barren_visual_statistics.csv", index=False)
    overall = save_metrics(cm, output / "official_metrics", {"model": str(args.model), "images": len(names)})
    gt_table, pred_table, pair_table = barren_confusion_tables(cm)
    gt_table.to_csv(output / "barren_gt_confusion.csv", index=False)
    pred_table.to_csv(output / "barren_pred_confusion.csv", index=False)
    pair_table.to_csv(output / "barren_confusion_pair_summary.csv", index=False)
    bins = area_bin_statistics(rows)
    bins.to_csv(output / "barren_area_bin_statistics.csv", index=False)
    tp = int(cm[BARREN_INDEX, BARREN_INDEX])
    fp = int(cm[:, BARREN_INDEX].sum() - tp)
    fn = int(cm[BARREN_INDEX, :].sum() - tp)
    summary: dict[str, object] = {
        **identity,
        "total_val_images": len(names),
        "images_with_gt_barren": int(rows["has_gt_barren"].sum()),
        "images_with_pred_barren": int(rows["has_pred_barren"].sum()),
        "total_gt_barren_pixels": int(rows["gt_barren_pixels"].sum()),
        "total_pred_barren_pixels": int(rows["pred_barren_pixels"].sum()),
        "global_tp": tp,
        "global_fp": fp,
        "global_fn": fn,
        "global_precision": safe_divide(tp, tp + fp),
        "global_recall": safe_divide(tp, tp + fn),
        "global_iou": safe_divide(tp, tp + fp + fn),
        "recomputed_miou": overall["miou"],
        "recomputed_pixel_accuracy": overall["pixel_accuracy"],
        "baseline_recorded_miou": 0.80734,
        "baseline_recorded_barren_iou": EXPECTED_BARREN_IOU,
        "barren_iou_abs_difference": abs(safe_divide(tp, tp + fp + fn) - EXPECTED_BARREN_IOU),
        "barren_iou_acceptance_tolerance": BARREN_IOU_TOLERANCE,
        "top_barren_missed_as": _top_errors(gt_table, "predicted_class_id", "share_of_true_barren"),
        "top_false_barren_sources": _top_errors(pred_table, "true_class_id", "share_of_predicted_barren"),
        "prediction_encoding": "official IDs 1..8; GT Ignore=0 excluded from metrics",
        "imgsz": 1024,
        "batch": args.batch,
        "device": str(args.device),
        "augment": False,
        "tta": False,
        "elapsed_seconds": time.time() - started,
    }
    if not args.limit:
        try:
            assert_barren_iou_close(float(summary["global_iou"]))
        except RuntimeError:
            (output / "barren_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
            raise

    selected, groups_mapping = select_review_groups(rows)
    groups = dict(groups_mapping)
    selected_columns = [
        "filename", "source_group", "is_worst_iou", "is_highest_fn", "is_highest_fp", "is_best_iou",
        "iou", "precision", "recall", "gt_barren_ratio", "fp", "fn",
        "dominant_barren_missed_as", "dominant_false_barren_from",
    ]
    selected[selected_columns].to_csv(output / "manual_review_priority.csv", index=False)
    panels_dir = output / "panels"
    record_map = {str(row["filename"]): row for row in rows.to_dict("records")}
    panel_paths: dict[str, Path] = {}
    for name in tqdm(selected["filename"].tolist(), desc="Review panels"):
        image = np.asarray(Image.open(TRAIN_IMAGES / name).convert("RGB"), dtype=np.uint8)
        gt = np.asarray(Image.open(TRAIN_MASKS / name), dtype=np.uint8)
        pred = np.asarray(Image.open(predictions_dir / name), dtype=np.uint8)
        panel_paths[name] = render_panel(image, gt, pred, record_map[name], panels_dir / f"{Path(name).stem}.jpg")
    contact_dir = output / "contact_sheets"
    for group_name, group_names in groups.items():
        group_dir = output / group_name
        group_dir.mkdir(exist_ok=True)
        paths = []
        for name in group_names:
            source = panel_paths[name]
            destination = group_dir / source.name
            shutil.copy2(source, destination)
            paths.append(destination)
        make_contact_sheets(paths, contact_dir, group_name, records={Path(name).stem: record_map[name] for name in group_names})
    summary["review_group_counts"] = {key: len(value) for key, value in groups.items()}
    summary["unique_review_images"] = int(len(selected))
    summary["visual_feature_iou_correlations"] = {
        column: float(rows.loc[rows["has_gt_barren"], ["iou", column]].corr().iloc[0, 1])
        for column in ["image_brightness", "image_contrast", "image_saturation", "barren_brightness", "barren_contrast", "barren_saturation"]
    }
    (output / "barren_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    _build_report(output, summary, gt_table, pred_table, bins, rows, groups)
    return summary


def main() -> None:
    args = build_parser().parse_args()
    if args.batch < 1:
        raise ValueError("batch must be positive")
    if args.limit is not None and not 1 <= args.limit <= EXPECTED_COUNT:
        raise ValueError(f"limit must be between 1 and {EXPECTED_COUNT}")
    summary = run(args)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
