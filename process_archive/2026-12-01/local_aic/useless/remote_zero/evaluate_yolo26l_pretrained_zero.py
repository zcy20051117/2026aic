from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from common.labels import OFFICIAL_NAMES
from common.metrics import confusion_from_official, metrics_from_confusion, save_metrics


AIC_ROOT = Path("/root/autodl-tmp/aic")
CODE_ROOT = AIC_ROOT / "code"
ZERO_ROOT = CODE_ROOT / "zero"
OUTPUT_ROOT = ZERO_ROOT / "outputs"
MODEL_PATH = CODE_ROOT / "models" / "yolo26l-sem.pt"
SPLIT_ROOT = AIC_ROOT / "splits" / "v1"
VAL_LIST = SPLIT_ROOT / "val.txt"
FOLD_ASSIGNMENT = SPLIT_ROOT / "fold_assignment.csv"
TRAIN_MASKS = AIC_ROOT / "train" / "masks"
VAL_IMAGES = CODE_ROOT / "data_views" / "split_v1" / "images" / "val"
BASELINE_METRICS = CODE_ROOT / "outputs" / "train" / "yolo26l_sem_baseline_v1" / "best_metrics.json"
BASELINE_BEST = CODE_ROOT / "outputs" / "train" / "yolo26l_sem_baseline_v1" / "weights" / "best.pt"
OFFICIAL_MANIFEST = CODE_ROOT / "official_data_manifest.json"

EXPECTED_CHECKPOINT_SHA256 = "e4dfbd78b4bd54cbcb984aef035248af7e2559d227dc8fbf41b4f1864bc2cd21"
EXPECTED_FOLD_SHA256 = "6ce1613e15800f5d8a9ef4bbe46eb0997fd587376a94699d2cce523343d92f0a"
SHARED_NAMES = ["Building", "Road", "Vegetation", "Vehicle"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_checkpoint(path: Path, expected_sha256: str = EXPECTED_CHECKPOINT_SHA256) -> str:
    checkpoint = Path(path).resolve()
    if checkpoint != MODEL_PATH.resolve() and expected_sha256 == EXPECTED_CHECKPOINT_SHA256:
        raise ValueError(f"Only the original pretrained checkpoint is allowed: {checkpoint}")
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    actual = sha256_file(checkpoint)
    if actual != expected_sha256:
        raise ValueError(f"Checkpoint SHA mismatch: expected {expected_sha256}, got {actual}")
    return actual


def checkpoint_metadata(
    model: Any, checkpoint: Path, checkpoint_sha256: str, ultralytics_version: str
) -> dict[str, Any]:
    task = str(getattr(model, "task", ""))
    if task != "semantic":
        raise ValueError(f"Expected semantic task, got {task!r}")
    names = _normalized_names(model.names)
    parameters = list(model.model.parameters())
    params = sum(int(p.numel()) if hasattr(p, "numel") else int(np.asarray(p).size) for p in parameters)
    return {
        "checkpoint": str(Path(checkpoint).resolve()),
        "checkpoint_sha256": checkpoint_sha256,
        "ultralytics_version": ultralytics_version,
        "task": task,
        "params": params,
        "source_classes": [names[i] for i in range(len(names))],
    }


def load_mapping(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("source_to_aic"), dict):
        raise ValueError("Mapping YAML must contain source_to_aic")
    return payload


def _normalized_names(model_names: dict[int, str] | list[str]) -> dict[int, str]:
    if isinstance(model_names, list):
        names = {i: str(name) for i, name in enumerate(model_names)}
    else:
        names = {int(i): str(name) for i, name in model_names.items()}
    if sorted(names) != list(range(len(names))):
        raise ValueError("Source class IDs must be contiguous from zero")
    return names


def resolve_mapping(
    model_names: dict[int, str] | list[str], config: dict[str, Any]
) -> tuple[np.ndarray, dict[str, Any]]:
    names = _normalized_names(model_names)
    declared = config["source_to_aic"]
    actual_set = set(names.values())
    declared_set = set(declared)
    if actual_set != declared_set:
        missing = sorted(actual_set - declared_set)
        extra = sorted(declared_set - actual_set)
        raise ValueError(f"Source vocabulary mismatch: missing mapping={missing}, extra mapping={extra}")
    lut = np.empty(len(names), dtype=np.uint8)
    resolved_entries: list[dict[str, Any]] = []
    for source_id, source_name in names.items():
        target = declared[source_name]
        target_id = int(target["id"])
        if target_id not in range(1, 9):
            raise ValueError(f"Invalid AIC target ID for {source_name}: {target_id}")
        lut[source_id] = target_id
        resolved_entries.append(
            {
                "source_id": source_id,
                "source_name": source_name,
                "target_id": target_id,
                "target_name": str(target["name"]),
            }
        )
    unsupported = {int(x["id"]) for x in config.get("aic_classes_without_direct_source", [])}
    if unsupported != {4, 5, 7}:
        raise ValueError(f"Unsupported AIC class declaration changed: {sorted(unsupported)}")
    if unsupported & set(lut.tolist()):
        raise ValueError("Mapping assigns a source class to an unsupported AIC target")
    resolved = dict(config)
    resolved["resolved_entries"] = resolved_entries
    return lut, resolved


def map_source_mask(mask: np.ndarray, lut: np.ndarray) -> np.ndarray:
    source = np.asarray(mask)
    if source.size and (source.min() < 0 or source.max() >= len(lut)):
        raise ValueError(f"Source prediction IDs outside 0..{len(lut) - 1}")
    mapped = lut[source.astype(np.int64)]
    if np.any((mapped < 1) | (mapped > 8)):
        raise ValueError("Mapped prediction contains IDs outside 1..8")
    if np.any(np.isin(mapped, [4, 5, 7])):
        raise ValueError("Mapping emitted an AIC class with no direct source")
    return mapped.astype(np.uint8)


def summarize_metrics(cm: np.ndarray) -> dict[str, Any]:
    payload = metrics_from_confusion(np.asarray(cm, dtype=np.int64))
    iou = payload["per_class_iou"]
    payload["shared_foreground_classes"] = SHARED_NAMES
    payload["shared_foreground_miou"] = float(np.mean([iou[name] for name in SHARED_NAMES]))
    payload["background_plus_shared_miou"] = float(
        np.mean([iou[name] for name in ["Background", *SHARED_NAMES]])
    )
    payload["confusion_matrix"] = np.asarray(cm, dtype=np.int64).tolist()
    return payload


def per_image_row(filename: str, cm: np.ndarray) -> dict[str, Any]:
    metrics = metrics_from_confusion(np.asarray(cm, dtype=np.int64))
    row: dict[str, Any] = {
        "filename": filename,
        "valid_pixels": metrics["valid_pixels"],
        "pixel_accuracy": metrics["pixel_accuracy"],
        "miou": metrics["miou"],
    }
    row.update({f"{name.lower()}_iou": value for name, value in metrics["per_class_iou"].items()})
    return row


def validate_formal_names(names: list[str], formal: bool) -> None:
    if len(names) != len(set(names)):
        raise ValueError("Duplicate filenames in validation list")
    if formal and len(names) != 1399:
        raise ValueError(f"Formal Fold0 requires 1399 images, got {len(names)}")
    if not names:
        raise ValueError("Validation list is empty")


def require_contained_output(output: Path, root: Path = OUTPUT_ROOT) -> Path:
    resolved_root = Path(root).resolve()
    resolved_output = Path(output).resolve()
    if resolved_output == resolved_root or resolved_root not in resolved_output.parents:
        raise ValueError(f"Output path is outside zero outputs root: {resolved_output}")
    return resolved_output


def validate_source_paths(paths: list[Path]) -> None:
    for path in paths:
        lowered = {part.lower() for part in Path(path).parts}
        if "test_1" in lowered or "test1" in lowered:
            raise ValueError(f"Test1 path is forbidden: {path}")


def resolve_run_output(mode: str, limit: int, requested: Path | None) -> Path:
    if mode == "formal":
        fixed = (OUTPUT_ROOT / "yolo26l_sem_pretrained_zero_v1").resolve()
        if requested is not None and Path(requested).resolve() != fixed:
            raise ValueError(f"Formal output is fixed at {fixed}")
        return fixed
    default = OUTPUT_ROOT / f"smoke_{limit}"
    return require_contained_output(requested if requested is not None else default, OUTPUT_ROOT)


def extract_source_mask(result: Any) -> np.ndarray:
    semantic = getattr(result, "semantic_mask", None)
    if semantic is None:
        raise RuntimeError("Model result has no semantic mask")
    data = getattr(semantic, "data", semantic)
    if hasattr(data, "cpu"):
        data = data.cpu()
    if hasattr(data, "numpy"):
        data = data.numpy()
    mask = np.asarray(data)
    if mask.ndim == 3 and mask.shape[0] == 1:
        mask = mask[0]
    if mask.ndim != 2:
        raise RuntimeError(f"Expected a 2D semantic mask, got shape {mask.shape}")
    return mask.astype(np.int64, copy=False)


def _tree_metadata_fingerprint(root: Path) -> dict[str, Any]:
    root = Path(root)
    digest = hashlib.sha256()
    count = 0
    if not root.is_dir():
        raise FileNotFoundError(root)
    for path in sorted((p for p in root.rglob("*") if p.is_file()), key=lambda p: p.as_posix()):
        stat = path.stat()
        relative = path.relative_to(root).as_posix()
        digest.update(f"{relative}|{stat.st_size}|{stat.st_mtime_ns}\n".encode("utf-8"))
        count += 1
    return {"root": str(root), "file_count": count, "metadata_sha256": digest.hexdigest()}


def protected_snapshot() -> dict[str, Any]:
    files = {
        "checkpoint": MODEL_PATH,
        "fold_assignment": FOLD_ASSIGNMENT,
        "val_list": VAL_LIST,
        "official_data_manifest": OFFICIAL_MANIFEST,
        "baseline_best": BASELINE_BEST,
        "baseline_metrics": BASELINE_METRICS,
    }
    payload: dict[str, Any] = {
        name: {"path": str(path), "sha256": sha256_file(path), "size": path.stat().st_size}
        for name, path in files.items()
    }
    payload["train_images"] = _tree_metadata_fingerprint(AIC_ROOT / "train" / "images")
    payload["train_masks"] = _tree_metadata_fingerprint(AIC_ROOT / "train" / "masks")
    payload["split_tree"] = _tree_metadata_fingerprint(SPLIT_ROOT)
    payload["test1_tree"] = _tree_metadata_fingerprint(AIC_ROOT / "test_1")
    return payload


def _read_names(path: Path) -> list[str]:
    names = [line.strip() for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    return names


def _ensure_new_output(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {path}")
    path.mkdir(parents=True, exist_ok=True)


def write_source_list(image_paths: list[Path], output: Path) -> Path:
    if not image_paths:
        raise ValueError("Cannot write an empty inference source list")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    source_list = output / "fold0_source_paths.txt"
    if source_list.exists():
        raise FileExistsError(source_list)
    source_list.write_text(
        "\n".join(str(Path(path).resolve()) for path in image_paths) + "\n",
        encoding="utf-8",
    )
    return source_list


def _save_confusion_png(cm: np.ndarray, output: Path) -> None:
    import matplotlib.pyplot as plt

    names = [OFFICIAL_NAMES[i] for i in range(1, 9)]
    fig, axis = plt.subplots(figsize=(10, 8))
    image = axis.imshow(cm, cmap="Blues")
    axis.set_xticks(range(8), names, rotation=45, ha="right")
    axis.set_yticks(range(8), names)
    axis.set_xlabel("Prediction")
    axis.set_ylabel("Ground truth")
    axis.set_title("YOLO26l-sem pretrained zero-shot confusion matrix")
    fig.colorbar(image, ax=axis, label="Pixels")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _write_per_image(rows: list[dict[str, Any]], output: Path) -> None:
    if not rows:
        raise ValueError("No per-image rows to write")
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Frozen YOLO26l-sem Cityscapes to AIC Fold0 evaluation")
    parser.add_argument("--mode", choices=("smoke", "formal"), default="smoke")
    parser.add_argument("--limit", type=int, default=16)
    # Match train/evaluate_val.py's standalone evaluator default.
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--device", default="0")
    parser.add_argument("--checkpoint", type=Path, default=MODEL_PATH)
    parser.add_argument("--mapping", type=Path, default=ZERO_ROOT / "zero_class_mapping.yaml")
    parser.add_argument("--output", type=Path)
    return parser


def render_report(metrics: dict[str, Any], mapping: dict[str, Any]) -> str:
    baseline = metrics["baseline"]
    rows = []
    for class_name in [OFFICIAL_NAMES[i] for i in range(1, 9)]:
        zero = float(metrics["per_class_iou"][class_name])
        tuned = float(baseline["per_class_iou"][class_name])
        rows.append(f"| {class_name} | {zero:.6f} | {tuned:.6f} | {zero - tuned:.6f} |")
    mapping_rows = []
    entries = mapping.get("resolved_entries")
    if entries:
        for item in entries:
            mapping_rows.append(
                f"| {item['source_id']} | {item['source_name']} | {item['target_id']} | {item['target_name']} |"
            )
    else:
        for index, (source, target) in enumerate(mapping["source_to_aic"].items()):
            mapping_rows.append(f"| {index} | {source} | {target['id']} | {target['name']} |")
    return "\n".join(
        [
            "# YOLO26l-sem Pretrained Zero-shot Evaluation v1",
            "",
            "## Model",
            "",
            f"- checkpoint: `{metrics['checkpoint']}`",
            f"- checkpoint SHA-256: `{metrics['checkpoint_sha256']}`",
            f"- source task: `{metrics['task']}`",
            f"- source dataset: `{metrics['source_dataset']}`",
            f"- source classes: `{metrics['source_classes']}`",
            f"- params: `{metrics['params']}`",
            f"- Ultralytics: `{metrics['ultralytics_version']}`",
            "",
            "## Mapping",
            "",
            "| Source ID | Cityscapes source class | AIC ID | AIC target class |",
            "|---:|---|---:|---|",
            *mapping_rows,
            "",
            "AIC classes with no direct source class: **Water, Barren, Agricultural**.",
            "",
            "## Evaluation",
            "",
            f"- Val images: {metrics['images']}",
            f"- imgsz: {metrics['imgsz']}",
            f"- batch: {metrics['batch']}",
            f"- peak GPU memory: {metrics['peak_gpu_memory_bytes']} bytes",
            f"- inference time: {metrics['inference_time_seconds']:.6f} s",
            f"- ms/image: {metrics['milliseconds_per_image']:.6f}",
            "",
            "## Official AIC Metrics",
            "",
            *[f"- {name} IoU: {metrics['per_class_iou'][name]:.8f}" for name in [OFFICIAL_NAMES[i] for i in range(1, 9)]],
            f"- Official 8-class mIoU: {metrics['miou']:.8f}",
            f"- Pixel Accuracy: {metrics['pixel_accuracy']:.8f}",
            "",
            "## Shared-class Metrics",
            "",
            f"- Shared foreground mIoU (Building/Road/Vegetation/Vehicle): {metrics['shared_foreground_miou']:.8f}",
            f"- Background + shared classes mIoU: {metrics['background_plus_shared_miou']:.8f}",
            "",
            "## Fine-tuned Comparison",
            "",
            f"Formal baseline: epoch {baseline['best_epoch']}, mIoU {baseline['best_miou']:.6f}.",
            "",
            "| Class | Zero-shot IoU | Fine-tuned IoU | Zero-shot - Fine-tuned |",
            "|---|---:|---:|---:|",
            *rows,
            "",
            "## Interpretation",
            "",
            "This is a **closed-vocabulary pretrained transfer baseline**, not an open-vocabulary zero-shot system.",
            "Water, Barren, and Agricultural have no source class in the checkpoint; their zero IoUs measure vocabulary mismatch, not whether the architecture could learn them after fine-tuning.",
            "Performance on Building, Road, Vegetation, and Vehicle reflects both Cityscapes-to-UAV domain shift and direct shared-class transfer. The gap to the fine-tuned baseline measures the combined benefit of AIC adaptation under the baseline training recipe.",
            "It is not a fully fair direct comparison with open-vocabulary systems such as SAN or SAM-family models.",
            "",
            "## Safety",
            "",
            "```text",
            "Training executed: NO",
            "Weights modified: NO",
            "Test1 full inference executed: NO",
            "Official dataset modified: NO",
            "Split modified: NO",
            "```",
            "",
        ]
    )


def run_evaluation(args: argparse.Namespace) -> dict[str, Any]:
    if args.imgsz != 1024:
        raise ValueError("This experiment requires imgsz=1024")
    if args.device != "0":
        raise ValueError("This experiment requires device=0")
    if args.batch < 1:
        raise ValueError("Batch must be positive")
    if args.limit < 1:
        raise ValueError("Smoke limit must be positive")

    mode = args.mode
    formal = mode == "formal"
    output = resolve_run_output(mode, args.limit, args.output)
    checkpoint = Path(args.checkpoint).resolve()
    checkpoint_sha = verify_checkpoint(checkpoint)
    if sha256_file(FOLD_ASSIGNMENT) != EXPECTED_FOLD_SHA256:
        raise ValueError("Fold assignment SHA mismatch")

    names = _read_names(VAL_LIST)
    validate_formal_names(names, formal=True)
    if not formal:
        names = names[: args.limit]
        validate_formal_names(names, formal=False)
    image_paths = [VAL_IMAGES / name for name in names]
    gt_paths = [TRAIN_MASKS / name for name in names]
    validate_source_paths(image_paths + gt_paths)
    missing = [str(path) for path in [*image_paths, *gt_paths] if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} validation inputs; first={missing[0]}")

    mapping_config = load_mapping(Path(args.mapping))
    baseline = json.loads(BASELINE_METRICS.read_text(encoding="utf-8"))
    before = protected_snapshot()
    _ensure_new_output(output)
    source_list = write_source_list(image_paths, output)

    import cv2
    import torch
    import ultralytics
    from PIL import Image
    from tqdm import tqdm
    from ultralytics import YOLO

    model = YOLO(str(checkpoint), task="semantic")
    model_info = checkpoint_metadata(model, checkpoint, checkpoint_sha, ultralytics.__version__)
    lut, resolved_mapping = resolve_mapping(model.names, mapping_config)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    # This is deliberately the same validation loop as train/evaluate_val.py.
    # The only semantic change is converting pretrained Cityscapes IDs through
    # the frozen LUT before feeding the existing official AIC evaluator.
    cm = np.zeros((8, 8), dtype=np.int64)
    rows: list[dict[str, Any]] = []
    start = time.perf_counter()
    results = model.predict(
        source=str(source_list),
        imgsz=1024,
        batch=args.batch,
        device=args.device,
        augment=False,
        verbose=False,
        stream=True,
    )
    for result, name in tqdm(zip(results, names), total=len(names), desc="Pretrained zero-shot mIoU"):
        if result.semantic_mask is None:
            raise RuntimeError(f"No semantic mask for {name}")
        pred = result.semantic_mask.data.cpu().numpy().astype(np.uint8)
        pred = map_source_mask(pred, lut)
        gt = np.asarray(Image.open(TRAIN_MASKS / name), dtype=np.uint8)
        if pred.shape != gt.shape:
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
        if gt.shape != (1024, 1024) or pred.shape != (1024, 1024):
            raise ValueError(f"Expected 1024x1024 masks for {name}, got pred={pred.shape}, gt={gt.shape}")
        image_cm = confusion_from_official(gt, pred)
        cm += image_cm
        rows.append(per_image_row(name, image_cm))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    peak_memory = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0

    predicted_pixels = cm.sum(axis=0)
    for target_id in (4, 5, 7):
        if int(predicted_pixels[target_id - 1]) != 0:
            raise RuntimeError(f"Unsupported AIC class {target_id} received predicted pixels")

    after = protected_snapshot()
    if before != after:
        changed = sorted(key for key in before if before.get(key) != after.get(key))
        raise RuntimeError(f"Protected inputs changed during evaluation: {changed}")

    metrics = save_metrics(
        cm,
        output,
        {
            "model": str(checkpoint),
            "images": len(names),
            "mode": mode,
        },
    )
    metrics.update(summarize_metrics(cm))
    metrics.update(model_info)
    metrics.update(
        {
            "source_dataset": mapping_config["source_dataset"],
            "imgsz": args.imgsz,
            "batch": args.batch,
            "device": args.device,
            "single_model": True,
            "single_scale": True,
            "tta": False,
            "augment": False,
            "inference_time_seconds": elapsed,
            "milliseconds_per_image": elapsed * 1000.0 / len(names),
            "peak_gpu_memory_bytes": peak_memory,
            "predicted_pixels_by_class": {
                OFFICIAL_NAMES[i]: int(predicted_pixels[i - 1]) for i in range(1, 9)
            },
            "baseline": baseline,
            "protected_snapshot_before": before,
            "protected_snapshot_after": after,
            "safety": {
                "training_executed": False,
                "weights_modified": False,
                "test1_full_inference_executed": False,
                "official_dataset_modified": False,
                "split_modified": False,
            },
        }
    )
    (output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _write_per_image(rows, output / "per_image_metrics.csv")
    _save_confusion_png(cm, output / "confusion_matrix.png")
    (output / "zero_class_mapping_resolved.yaml").write_text(
        yaml.safe_dump(resolved_mapping, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    (output / "ZERO_SHOT_REPORT.md").write_text(
        render_report(metrics, resolved_mapping), encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return metrics


def main() -> None:
    args = build_parser().parse_args()
    run_evaluation(args)


if __name__ == "__main__":
    main()
