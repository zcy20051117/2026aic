from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .aic_dataset import AICFold0Dataset, CLASS_NAMES, internal_to_official
from .dinotxt_adapter import (
    PROMPT_TEMPLATES,
    build_transform,
    encode_text_features,
    load_official_dinotxt,
    predict_whole,
)
from .preflight import load_config, protected_snapshot, run_preflight, write_preflight_json


PACKAGE_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = PACKAGE_ROOT / "config.yaml"
FORMAL_RUN_NAME = "dinov3_vitl16_zero_v2_full1024_b4"


def batch_indices(total: int, batch_size: int):
    if total <= 0 or batch_size <= 0:
        raise ValueError("Total and batch size must be positive")
    for start in range(0, total, batch_size):
        yield range(start, min(start + batch_size, total))


def resolve_batch_size(config: dict[str, Any], requested: int | None) -> int:
    value = int(config["inference"]["batch_size"] if requested is None else requested)
    if value <= 0:
        raise ValueError("Batch size must be positive")
    return value


def running_progress(cm: np.ndarray, metrics_from_confusion) -> dict[str, float]:
    metrics = metrics_from_confusion(cm)
    return {
        "miou": float(metrics["miou"]),
        "pixel_accuracy": float(metrics["pixel_accuracy"]),
    }


def should_report_class_metrics(
    previous: int, processed: int, total: int, interval: int = 50
) -> bool:
    if interval <= 0:
        raise ValueError("Progress report interval must be positive")
    return processed == total or previous // interval < processed // interval


def resolve_output(
    mode: str,
    output_root: Path,
    requested: Path | None,
    limit: int,
    batch_size: int = 4,
) -> Path:
    root = Path(output_root).resolve()
    if mode == "formal":
        fixed = (root / FORMAL_RUN_NAME).resolve()
        if requested is not None and Path(requested).resolve() != fixed:
            raise ValueError(f"Formal output is fixed at {fixed}")
        return fixed
    candidate = (
        Path(requested).resolve()
        if requested is not None
        else (root / f"smoke_{limit}_full1024_b{batch_size}").resolve()
    )
    if candidate == root or root not in candidate.parents:
        raise ValueError(f"Output path is outside zero output root: {candidate}")
    return candidate


def assert_metrics_consistent(metrics: dict[str, Any], tolerance: float = 1e-12) -> None:
    values = [float(value) for value in metrics["per_class_iou"].values()]
    if len(values) != 8:
        raise ValueError(f"Expected 8 per-class IoUs, got {len(values)}")
    calculated = float(np.mean(values))
    if abs(calculated - float(metrics["miou"])) > tolerance:
        raise ValueError(f"Reported mIoU {metrics['miou']} != arithmetic mean {calculated}")


def validate_logits(logits: Any, filename: str) -> None:
    array = np.asarray(logits)
    if array.ndim != 3 or array.shape[0] != 8:
        raise RuntimeError(f"Expected logits with 8 classes for {filename}, got {array.shape}")
    if not np.isfinite(array).all():
        raise RuntimeError(f"Non-finite prediction for {filename}")


def deterministic_sample_indices(total: int, count: int, seed: int) -> list[int]:
    if total < 1 or count < 0:
        raise ValueError("Invalid sample selection size")
    count = min(total, count)
    return sorted(random.Random(seed).sample(range(total), count))


def write_feasibility_report(output_dir: Path, missing: list[str]) -> Path:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "ZERO_SHOT_FEASIBILITY_REPORT.md"
    text = "\n".join(
        [
            "# DINOv3 Zero-shot Feasibility Report",
            "",
            "DINOv3 backbone feature extraction may be available, but the currently resolved",
            "official artifacts do not provide a runnable AIC 8-class zero-training path.",
            "",
            "Missing or invalid requirements:",
            *[f"- `{item}`" for item in missing],
            "",
            "No classifier, prototype, training, or official mIoU was fabricated.",
            "",
        ]
    )
    path.write_text(text, encoding="utf-8")
    return path


def _ensure_new_output(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {path}")
    path.mkdir(parents=True, exist_ok=True)


def _import_official_metrics(common_code: Path):
    common_text = str(Path(common_code).resolve())
    if common_text not in sys.path:
        sys.path.insert(0, common_text)
    from common.labels import OFFICIAL_NAMES
    from common.metrics import confusion_from_official, metrics_from_confusion, save_metrics

    return OFFICIAL_NAMES, confusion_from_official, metrics_from_confusion, save_metrics


def _per_image_row(filename: str, cm: np.ndarray, metrics_from_confusion) -> dict[str, Any]:
    metrics = metrics_from_confusion(cm)
    tp = np.diag(cm).astype(np.float64)
    union = cm.sum(axis=1) + cm.sum(axis=0) - tp
    iou = np.divide(tp, union, out=np.zeros_like(tp), where=union > 0)
    present = union > 0
    row: dict[str, Any] = {
        "filename": filename,
        "mean_iou_present_classes": float(iou[present].mean()) if present.any() else 0.0,
        "pixel_accuracy": float(metrics["pixel_accuracy"]),
        "valid_pixels": int(metrics["valid_pixels"]),
    }
    row.update({f"{name.lower()}_iou": float(value) for name, value in metrics["per_class_iou"].items()})
    return row


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        raise ValueError("Cannot write an empty per-image table")
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _save_confusion_png(cm: np.ndarray, names: list[str], path: Path) -> None:
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(10, 8))
    image = axis.imshow(cm, cmap="Blues")
    axis.set_xticks(range(8), names, rotation=45, ha="right")
    axis.set_yticks(range(8), names)
    axis.set_xlabel("Prediction")
    axis.set_ylabel("Ground truth")
    axis.set_title("DINOv3 DINO.txt zero-shot confusion matrix")
    figure.colorbar(image, ax=axis, label="Pixels")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _save_sample(image, gt: np.ndarray, pred: np.ndarray, path: Path) -> None:
    import matplotlib.pyplot as plt

    palette = np.array(
        [
            [0, 0, 0],
            [64, 64, 64],
            [220, 20, 60],
            [128, 64, 128],
            [0, 120, 255],
            [210, 180, 140],
            [34, 139, 34],
            [255, 215, 0],
            [0, 0, 255],
        ],
        dtype=np.uint8,
    )
    figure, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(image)
    axes[0].set_title("Original")
    axes[1].imshow(palette[gt])
    axes[1].set_title("GT")
    axes[2].imshow(palette[pred])
    axes[2].set_title("Prediction")
    for axis in axes:
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _render_report(metrics: dict[str, Any], config: dict[str, Any]) -> str:
    baseline = metrics.get("yolo_reference", {})
    lines = [
        "# DINOv3 ViT-L/16 DINO.txt Zero-shot Evaluation",
        "",
        "## Model Identity",
        "",
        f"- Model: `{config['model']['identity']}`",
        f"- Architecture: `{config['model']['architecture']}`",
        f"- Pretraining: `{config['model']['pretraining']}`",
        f"- Zero-shot extension: `{config['model']['zero_shot_extension']}`",
        f"- Repository: `{config['paths']['official_repo']}`",
        f"- Repository commit: `{metrics['model_info']['repo_commit']}`",
        "",
        "## Dataset and Protocol",
        "",
        f"- Split: Fold0 ({metrics['images']} images)",
        "- Scoring: arithmetic mean IoU over 8 effective classes; Official ID 0 excluded",
        f"- Class names: `{list(CLASS_NAMES)}`",
        f"- Templates: {len(PROMPT_TEMPLATES)} official templates",
        "- Input: original 1024x1024 image; no resize or crop",
        f"- Original-image batch size: {config['inference']['batch_size']}",
        "- Output restoration: patch logits bilinearly upsampled to 1024x1024, then argmax",
        "",
        "## Metrics",
        "",
    ]
    lines.extend(f"- {name} IoU: {value:.8f}" for name, value in metrics["per_class_iou"].items())
    lines.extend(
        [
            f"- mIoU: {metrics['miou']:.8f}",
            f"- Pixel Accuracy: {metrics['pixel_accuracy']:.8f}",
            "",
            "## Runtime",
            "",
            f"- Total inference: {metrics['runtime']['total_seconds']:.6f} s",
            f"- Seconds/image: {metrics['runtime']['seconds_per_image']:.6f}",
            f"- Images/second: {metrics['runtime']['images_per_second']:.6f}",
            f"- Peak VRAM: {metrics['runtime']['peak_gpu_memory_bytes']} bytes",
            "",
            "## YOLO Reference",
            "",
            "DINOv3 uses zero AIC training while YOLO26l-sem used 5597 AIC training images; this is not a matched training comparison.",
            f"- YOLO fine-tuned mIoU: {baseline.get('best_miou', baseline.get('miou', 'unavailable'))}",
            "",
            "## Safety",
            "",
            "- Training executed: NO",
            "- Backward executed: NO",
            "- Weights modified: NO",
            "- Test1 full inference: NO",
            "- Official dataset modified: NO",
            "- Split modified: NO",
            "- YOLO baseline modified: NO",
            "",
        ]
    )
    return "\n".join(lines)


def run_evaluation(
    config: dict[str, Any],
    mode: str,
    limit: int,
    requested_output: Path | None,
    batch_size: int | None = None,
) -> dict[str, Any]:
    if mode not in {"smoke", "formal"}:
        raise ValueError(f"Unsupported inference mode: {mode}")
    config = copy.deepcopy(config)
    resolved_batch_size = resolve_batch_size(config, batch_size)
    if str(config["inference"].get("mode")) != "whole":
        raise ValueError("This evaluator requires whole-image inference")
    if int(config["inference"].get("input_size", 0)) != 1024:
        raise ValueError("This evaluator requires original 1024x1024 inputs")
    if mode == "formal" and resolved_batch_size != 4:
        raise ValueError("Formal evaluation requires batch_size=4")
    config["inference"]["batch_size"] = resolved_batch_size
    print("[1/6] Verifying weights, repository, Fold0 inputs, and CUDA...", flush=True)
    preflight = run_preflight(config, require_cuda=True)
    paths = {key: Path(value).resolve() for key, value in config["paths"].items()}
    output = resolve_output(
        mode, paths["output_root"], requested_output, limit, resolved_batch_size
    )
    _ensure_new_output(output)
    formal_count = int(config["validation"]["formal_image_count"])
    actual_limit = None if mode == "formal" else limit
    dataset = AICFold0Dataset(
        paths["val_list"], paths["val_images"], paths["val_masks"], formal_count, actual_limit
    )
    print("[2/6] Capturing protected-input snapshot...", flush=True)
    before = protected_snapshot(config)
    OFFICIAL_NAMES, confusion_from_official, metrics_from_confusion, save_metrics = _import_official_metrics(
        paths["common_code"]
    )

    import torch
    import torch.nn.functional as F

    device = str(config["inference"]["device"])
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    total_start = time.perf_counter()
    load_start = time.perf_counter()
    print("[3/6] Loading frozen DINOv3 ViT-L/16 and DINO.txt weights...", flush=True)
    model, tokenizer = load_official_dinotxt(
        paths["official_repo"],
        Path(config["weights"]["backbone"]["path"]),
        Path(config["weights"]["dinotxt"]["path"]),
        Path(config["weights"]["bpe"]["path"]),
        paths["cache_root"],
        device,
    )
    load_seconds = time.perf_counter() - load_start
    if model.training or any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("Model must be eval-only with requires_grad=False")
    parameter_count = sum(int(parameter.numel()) for parameter in model.parameters())
    transform = build_transform()

    print("[4/6] Encoding 8 classes with 80 prompt templates...", flush=True)
    text_start = time.perf_counter()
    text_features = encode_text_features(model, tokenizer, CLASS_NAMES, device)
    text_encoding_seconds = time.perf_counter() - text_start
    cm = np.zeros((8, 8), dtype=np.int64)
    rows: list[dict[str, Any]] = []
    sample_indices = set(
        deterministic_sample_indices(
            len(dataset),
            min(int(config["validation"]["sample_count"]), len(dataset)),
            int(config["validation"]["sample_seed"]),
        )
    )
    samples = output / "samples"
    samples.mkdir()
    print(
        f"[5/6] Evaluating {len(dataset)} original 1024x1024 images with batch_size={resolved_batch_size}...",
        flush=True,
    )
    from tqdm.auto import tqdm

    inference_start = time.perf_counter()
    with torch.inference_mode():
        with tqdm(total=len(dataset), desc="DINO.txt Fold0", unit="img", dynamic_ncols=True) as progress:
            processed = 0
            for indices in batch_indices(len(dataset), resolved_batch_size):
                previous_processed = processed
                records = [dataset[index] for index in indices]
                for image, gt, name in records:
                    if image.size != (1024, 1024) or gt.shape != (1024, 1024):
                        raise ValueError(
                            f"Expected 1024x1024 image and GT for {name}, "
                            f"got image={image.size}, gt={gt.shape}"
                        )
                image_batch = torch.stack([transform(image) for image, _, _ in records]).to(
                    device, non_blocking=True
                )
                logits_batch = predict_whole(model, image_batch, text_features)
                logits_batch = F.interpolate(
                    logits_batch,
                    size=(1024, 1024),
                    mode="bilinear",
                    align_corners=False,
                )
                logits_numpy_batch = logits_batch.float().cpu().numpy()
                for offset, (image, gt, name) in enumerate(records):
                    index = indices[offset]
                    logits_numpy = logits_numpy_batch[offset]
                    validate_logits(logits_numpy, name)
                    pred_official = internal_to_official(logits_numpy.argmax(axis=0).astype(np.uint8))
                    image_cm = confusion_from_official(gt, pred_official)
                    cm += image_cm
                    rows.append(_per_image_row(name, image_cm, metrics_from_confusion))
                    if index in sample_indices:
                        _save_sample(image, gt, pred_official, samples / f"{Path(name).stem}.png")
                processed += len(records)
                elapsed = max(time.perf_counter() - inference_start, 1e-12)
                current = running_progress(cm, metrics_from_confusion)
                progress.set_postfix(
                    mIoU=f"{current['miou']:.4f}",
                    PA=f"{current['pixel_accuracy']:.4f}",
                    **{
                        "img/s": f"{processed / elapsed:.2f}",
                        "VRAM_GiB": f"{torch.cuda.max_memory_allocated() / 1024**3:.2f}",
                    },
                )
                progress.update(len(records))
                if should_report_class_metrics(
                    previous_processed, processed, len(dataset), interval=50
                ):
                    current_full = metrics_from_confusion(cm)
                    class_text = ", ".join(
                        f"{name}={value:.4f}"
                        for name, value in current_full["per_class_iou"].items()
                    )
                    progress.write(f"[{processed}/{len(dataset)}] cumulative IoU: {class_text}")
    torch.cuda.synchronize()
    inference_seconds = time.perf_counter() - inference_start
    total_seconds = time.perf_counter() - total_start
    peak_memory = int(torch.cuda.max_memory_allocated())

    print("[6/6] Capturing final safety snapshot and writing reports...", flush=True)
    after = protected_snapshot(config)
    if before != after:
        changed = sorted(key for key in before if before.get(key) != after.get(key))
        raise RuntimeError(f"Protected inputs changed during evaluation: {changed}")

    baseline = json.loads(paths["baseline_metrics"].read_text(encoding="utf-8"))
    metrics = save_metrics(cm, output, {"images": len(dataset), "mode": mode})
    assert_metrics_consistent(metrics)
    runtime = {
        "model_load_seconds": load_seconds,
        "text_encoding_seconds": text_encoding_seconds,
        "inference_seconds": inference_seconds,
        "total_seconds": total_seconds,
        "seconds_per_image": inference_seconds / len(dataset),
        "images_per_second": len(dataset) / inference_seconds,
        "peak_gpu_memory_bytes": peak_memory,
        "original_images": len(dataset),
        "batch_size": resolved_batch_size,
    }
    model_info = {
        "identity": config["model"]["identity"],
        "architecture": config["model"]["architecture"],
        "pretraining": config["model"]["pretraining"],
        "zero_shot_extension": config["model"]["zero_shot_extension"],
        "parameters": parameter_count,
        "repo_path": str(paths["official_repo"]),
        "repo_commit": preflight["repo_commit"],
        "weights": preflight["weights"],
    }
    metrics.update(
        {
            "runtime": runtime,
            "model_info": model_info,
            "yolo_reference": baseline,
            "confusion_matrix": cm.tolist(),
            "protected_snapshot_before": before,
            "protected_snapshot_after": after,
            "safety": {
                "training_executed": False,
                "backward_executed": False,
                "weights_modified": False,
                "test1_full_inference": False,
                "official_dataset_modified": False,
                "split_modified": False,
                "yolo_baseline_modified": False,
            },
        }
    )
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    (output / "runtime.json").write_text(json.dumps(runtime, indent=2), encoding="utf-8")
    (output / "model_info.json").write_text(json.dumps(model_info, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_csv(rows, output / "per_image_metrics.csv")
    class_names = [OFFICIAL_NAMES[index] for index in range(1, 9)]
    _save_confusion_png(cm, class_names, output / "confusion_matrix.png")
    (output / "resolved_config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    (output / "ZERO_SHOT_REPORT.md").write_text(_render_report(metrics, config), encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="DINOv3 DINO.txt AIC zero-training evaluator")
    parser.add_argument("--mode", choices=("preflight", "smoke", "formal"), default="preflight")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    if args.limit < 1:
        raise ValueError("Limit must be positive")
    if args.mode == "preflight":
        result = run_preflight(config, require_cuda=False)
        logs = Path(config["paths"]["zero_root"]) / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        write_preflight_json(result, logs / "preflight.json")
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return
    try:
        run_evaluation(config, args.mode, args.limit, args.output, args.batch_size)
    except (FileNotFoundError, ModuleNotFoundError) as error:
        report = write_feasibility_report(
            Path(config["paths"]["zero_root"]) / "outputs" / "feasibility",
            [str(error)],
        )
        raise RuntimeError(f"Zero-shot inference is not feasible; see {report}") from error


if __name__ == "__main__":
    main()
