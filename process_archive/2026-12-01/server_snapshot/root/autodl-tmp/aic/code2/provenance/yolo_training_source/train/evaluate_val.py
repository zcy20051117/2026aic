from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
from ultralytics import YOLO

from common.labels import OFFICIAL_NAMES, yolo_to_official
from common.metrics import confusion_from_yolo, metrics_from_confusion, save_metrics
from common.paths import CODE_ROOT, MODEL_PATH, SPLIT_ROOT, TRAIN_MASKS, TRAIN_OUTPUT, VAL_OUTPUT, read_names
from common.twofold import SUPPORTED_VALIDATION_FOLDS, load_fold_assignments, split_names


PALETTE = np.array(
    [
        [0, 0, 0],
        [70, 70, 70],
        [220, 20, 60],
        [128, 64, 128],
        [0, 120, 200],
        [180, 140, 90],
        [34, 139, 34],
        [210, 180, 70],
        [255, 215, 0],
    ],
    dtype=np.uint8,
)


def _class_key(name: str) -> str:
    return name.lower().replace(" ", "_")


def _per_image_row(name: str, cm: np.ndarray) -> dict:
    metrics = metrics_from_confusion(cm)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    union = support + predicted - np.diag(cm)
    present_ious = [metrics["per_class_iou"][OFFICIAL_NAMES[i + 1]] for i in range(8) if union[i] > 0]
    row = {
        "filename": name,
        "valid_pixels": int(cm.sum()),
        "pixel_accuracy": metrics["pixel_accuracy"],
        "miou_present": float(np.mean(present_ious)) if present_ious else 0.0,
    }
    for index in range(8):
        class_name = OFFICIAL_NAMES[index + 1]
        key = _class_key(class_name)
        row[f"{key}_iou"] = metrics["per_class_iou"][class_name] if union[index] > 0 else np.nan
        row[f"{key}_precision"] = metrics["per_class_precision"][class_name] if predicted[index] > 0 else np.nan
        row[f"{key}_recall"] = metrics["per_class_recall"][class_name] if support[index] > 0 else np.nan
        row[f"{key}_gt_pixels"] = int(support[index])
        row[f"{key}_predicted_pixels"] = int(predicted[index])
        row[f"{key}_gt_share"] = float(support[index] / cm.sum()) if cm.sum() else 0.0
        row[f"{key}_predicted_share"] = float(predicted[index] / cm.sum()) if cm.sum() else 0.0
    return row


def _prediction_batches(model, names: list[str], val_images: Path, batch: int, device: str):
    for start in range(0, len(names), batch):
        chunk_names = names[start : start + batch]
        results = model.predict(
            source=[str(val_images / name) for name in chunk_names],
            imgsz=1024,
            batch=batch,
            device=device,
            augment=False,
            verbose=False,
            stream=True,
        )
        predicted = 0
        for predicted, result in enumerate(results, start=1):
            if predicted > len(chunk_names):
                raise RuntimeError(f"Model returned too many predictions for chunk starting at {start}")
            name = chunk_names[predicted - 1]
            if result.semantic_mask is None:
                raise RuntimeError(f"No semantic mask for {name}")
            yield name, result.semantic_mask.data.cpu().numpy().astype(np.uint8)
        if predicted != len(chunk_names):
            raise RuntimeError(
                f"Prediction count mismatch for chunk starting at {start}: expected {len(chunk_names)}, got {predicted}"
            )


def _save_worst_visualizations(
    model, selected_names: list[str], val_images: Path, output: Path, batch: int, device: str
) -> None:
    if not selected_names:
        return
    visual_dir = output / "worst_visualizations"
    visual_dir.mkdir(parents=True, exist_ok=True)
    with tqdm(total=len(selected_names), desc="Worst-case panels") as progress:
        for name, pred in _prediction_batches(model, selected_names, val_images, batch, device):
            gt = np.asarray(Image.open(TRAIN_MASKS / name), dtype=np.uint8)
            if pred.shape != gt.shape:
                pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
            pred_official = yolo_to_official(pred)
            image = np.asarray(Image.open(val_images / name).convert("RGB"), dtype=np.uint8)
            gt_color = PALETTE[gt]
            pred_color = PALETTE[pred_official]
            gt_overlay = cv2.addWeighted(image, 0.55, gt_color, 0.45, 0)
            pred_overlay = cv2.addWeighted(image, 0.55, pred_color, 0.45, 0)
            error = (gt != 0) & (gt != pred_official)
            error_panel = (image.astype(np.float32) * 0.35).astype(np.uint8)
            error_panel[error] = np.array([255, 0, 0], dtype=np.uint8)
            panel = np.concatenate((image, gt_overlay, pred_overlay, error_panel), axis=1)
            panel = cv2.resize(panel, (2048, 512), interpolation=cv2.INTER_AREA)
            cv2.putText(
                panel,
                f"{name} | RGB | GT overlay | prediction overlay | errors",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            Image.fromarray(panel).save(visual_dir / name.replace(".png", ".jpg"), quality=90)
            progress.update(1)


def evaluate(
    model_path: Path,
    names: list[str],
    val_images: Path,
    output: Path,
    batch: int,
    device: str,
    worst_count: int = 30,
    save_visuals: bool = True,
    metadata: dict | None = None,
) -> dict:
    if batch < 1:
        raise ValueError(f"batch must be at least 1, got {batch}")
    model = YOLO(str(model_path), task="semantic")
    cm = np.zeros((8, 8), dtype=np.int64)
    per_image_rows = []
    if not val_images.is_dir():
        raise FileNotFoundError(val_images)
    with tqdm(total=len(names), desc="Official mIoU") as progress:
        for name, pred in _prediction_batches(model, names, val_images, batch, device):
            gt = np.asarray(Image.open(TRAIN_MASKS / name), dtype=np.uint8)
            if pred.shape != gt.shape:
                pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
            image_cm = confusion_from_yolo(gt, pred)
            cm += image_cm
            per_image_rows.append(_per_image_row(name, image_cm))
            progress.update(1)

    extra = {"model": str(model_path), "images": len(names), "validation_images_dir": str(val_images)}
    if metadata:
        extra.update(metadata)
    metrics = save_metrics(cm, output, extra)
    per_image = pd.DataFrame(per_image_rows)
    per_image.to_csv(output / "per_image_metrics.csv", index=False)
    selected_names = []
    for class_name in ("Barren", "Agricultural"):
        key = _class_key(class_name)
        present = per_image[per_image[f"{key}_gt_pixels"] > 0].sort_values(
            [f"{key}_iou", f"{key}_recall", "filename"], na_position="last"
        )
        worst = present.head(worst_count)
        worst.to_csv(output / f"worst_{key}.csv", index=False)
        selected_names.extend(worst["filename"].tolist())
    if save_visuals:
        _save_worst_visualizations(model, list(dict.fromkeys(selected_names)), val_images, output, batch, device)
    return metrics


def crosscheck_saved() -> dict:
    root = CODE_ROOT / "outputs" / "val" / "epoch1_crosscheck"
    native = json.loads((root / "native_subset_metrics.json").read_text())
    names = read_names(CODE_ROOT / "data_views" / "split_v1" / "crosscheck128.txt")
    cm = np.zeros((8, 8), dtype=np.int64)
    for name in names:
        pred = np.asarray(Image.open(root / "pred_yolo" / name), dtype=np.uint8)
        gt = np.asarray(Image.open(TRAIN_MASKS / name), dtype=np.uint8)
        cm += confusion_from_yolo(gt, pred)
    metrics = save_metrics(cm, root / "independent")
    native_cm = np.asarray(native["confusion_matrix"], dtype=np.int64)
    matrix_equal = np.array_equal(cm, native_cm)
    diff = abs(metrics["miou"] - float(native["miou"]))
    payload = {"status": "PASS" if matrix_equal and diff <= 1e-12 else "FAIL", "matrix_equal": matrix_equal, "miou_abs_diff": diff}
    (root / "crosscheck_result.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    if payload["status"] != "PASS":
        raise RuntimeError("Epoch-1 pixel metric cross-check failed")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=TRAIN_OUTPUT / "weights" / "best.pt")
    parser.add_argument("--output", type=Path, default=VAL_OUTPUT)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--device", default="0")
    parser.add_argument("--subset", type=int)
    parser.add_argument("--worst-count", type=int, default=30)
    parser.add_argument("--no-visuals", action="store_true")
    parser.add_argument("--crosscheck-saved", action="store_true")
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument("--fold", type=int, choices=SUPPORTED_VALIDATION_FOLDS)
    source_group.add_argument("--names-file", type=Path)
    parser.add_argument("--images-dir", type=Path)
    args = parser.parse_args()
    if args.crosscheck_saved:
        crosscheck_saved()
        return
    metadata = {"evaluation_batch": args.batch}
    if args.fold is not None:
        if args.images_dir is not None:
            parser.error("--images-dir cannot be combined with --fold")
        _, names = split_names(load_fold_assignments(), args.fold)
        val_images = CODE_ROOT / "data_views" / "twofold" / f"fold{args.fold}" / "images" / "val"
        metadata["validation_fold"] = args.fold
    elif args.names_file is not None:
        if args.images_dir is None:
            parser.error("--names-file requires --images-dir")
        names = read_names(args.names_file)
        val_images = args.images_dir
        metadata["validation_names_file"] = str(args.names_file)
    else:
        if args.images_dir is not None:
            parser.error("--images-dir requires --names-file")
        names = read_names(SPLIT_ROOT / "val.txt")
        val_images = CODE_ROOT / "data_views" / "split_v1" / "images" / "val"
        metadata["validation_fold"] = 0
    if args.subset:
        names = names[: args.subset]
    metrics = evaluate(
        args.model,
        names,
        val_images,
        args.output,
        args.batch,
        args.device,
        worst_count=args.worst_count,
        save_visuals=not args.no_visuals,
        metadata=metadata,
    )
    summary = [f"model: {args.model}", f"images: {len(names)}"]
    summary += [
        (
            f"{name}: IoU={metrics['per_class_iou'][name]:.8f}, "
            f"Precision={metrics['per_class_precision'][name]:.8f}, "
            f"Recall={metrics['per_class_recall'][name]:.8f}"
        )
        for name in metrics["per_class_iou"]
    ]
    summary += [f"mIoU: {metrics['miou']:.8f}", f"Pixel Accuracy: {metrics['pixel_accuracy']:.8f}"]
    (args.output / "validation_summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
