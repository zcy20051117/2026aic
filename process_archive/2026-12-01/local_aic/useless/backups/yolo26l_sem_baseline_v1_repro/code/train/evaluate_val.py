from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm
from ultralytics import YOLO

from common.metrics import confusion_from_yolo, save_metrics
from common.paths import CODE_ROOT, MODEL_PATH, SPLIT_ROOT, TRAIN_MASKS, TRAIN_OUTPUT, VAL_OUTPUT, read_names


def evaluate(model_path: Path, names: list[str], output: Path, batch: int, device: str) -> dict:
    model = YOLO(str(model_path), task="semantic")
    cm = np.zeros((8, 8), dtype=np.int64)
    image_paths = [str(CODE_ROOT / "data_views" / "split_v1" / "images" / "val" / n) for n in names]
    results = model.predict(source=image_paths, imgsz=1024, batch=batch, device=device, augment=False, verbose=False, stream=True)
    for result, name in tqdm(zip(results, names), total=len(names), desc="Official mIoU"):
        if result.semantic_mask is None:
            raise RuntimeError(f"No semantic mask for {name}")
        pred = result.semantic_mask.data.cpu().numpy().astype(np.uint8)
        gt = np.asarray(Image.open(TRAIN_MASKS / name), dtype=np.uint8)
        if pred.shape != gt.shape:
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
        cm += confusion_from_yolo(gt, pred)
    return save_metrics(cm, output, {"model": str(model_path), "images": len(names)})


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
    parser.add_argument("--crosscheck-saved", action="store_true")
    args = parser.parse_args()
    if args.crosscheck_saved:
        crosscheck_saved()
        return
    names = read_names(SPLIT_ROOT / "val.txt")
    if args.subset:
        names = names[: args.subset]
    metrics = evaluate(args.model, names, args.output, args.batch, args.device)
    summary = [f"model: {args.model}", f"images: {len(names)}"]
    summary += [f"{name} IoU: {value:.8f}" for name, value in metrics["per_class_iou"].items()]
    summary += [f"mIoU: {metrics['miou']:.8f}", f"Pixel Accuracy: {metrics['pixel_accuracy']:.8f}"]
    (args.output / "validation_summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
