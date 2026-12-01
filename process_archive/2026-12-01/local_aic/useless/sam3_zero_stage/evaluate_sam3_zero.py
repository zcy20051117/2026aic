"""Frozen zero-shot protocol primitives shared by smoke and formal SAM3 runs."""

from __future__ import annotations

import hashlib
import argparse
import csv
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image


FIXED_PROMPTS = (
    {"internal_id": 0, "official_id": 1, "name": "Background", "prompt": "background"},
    {"internal_id": 1, "official_id": 2, "name": "Building", "prompt": "building"},
    {"internal_id": 2, "official_id": 3, "name": "Road", "prompt": "road"},
    {"internal_id": 3, "official_id": 4, "name": "Water", "prompt": "water"},
    {"internal_id": 4, "official_id": 5, "name": "Barren", "prompt": "barren land"},
    {"internal_id": 5, "official_id": 6, "name": "Vegetation", "prompt": "vegetation"},
    {"internal_id": 6, "official_id": 7, "name": "Agricultural", "prompt": "agricultural land"},
    {"internal_id": 7, "official_id": 8, "name": "Vehicle", "prompt": "vehicle"},
)

IDENTITY_FIELDS = ("model_sha", "prompt_sha", "fusion_sha", "runtime_sha", "split_sha")

AIC_ROOT = Path("/root/autodl-tmp/aic")
ZERO_ROOT = AIC_ROOT / "code2/zero"
SOURCE_ROOT = AIC_ROOT / "code2/models/sam3-main"
MODEL_ROOT = AIC_ROOT / "code2/models/sam3_justin331_main"
CHECKPOINT = MODEL_ROOT / "sam3.pt"
MODEL_SAFETENSORS = MODEL_ROOT / "model.safetensors"
VAL_LIST = AIC_ROOT / "splits/v1/val.txt"
TRAIN_IMAGES = AIC_ROOT / "train/images"
TRAIN_MASKS = AIC_ROOT / "train/masks"
PROMPT_CONFIG = ZERO_ROOT / "configs/sam3_zero_v1_prompts.yaml"
FUSION_CONFIG = ZERO_ROOT / "configs/sam3_zero_v1_fusion.yaml"
RUN_CONFIG = ZERO_ROOT / "configs/sam3_zero_v1_batched.yaml"
OUTPUT_ROOT = ZERO_ROOT / "outputs/sam3_zero_v1_batched"
OFFICIAL_METRICS = AIC_ROOT / "code/common/metrics.py"
YOLO_BASELINE = AIC_ROOT / "code/outputs/train/yolo26l_sem_baseline_v1/best_metrics.json"
EXPECTED_CHECKPOINT_SHA256 = "9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e"
EXPECTED_SAFETENSORS_SHA256 = "6d06f0a5f84e435071fe6603e61d0b4cc7b40e0d39d487cfd4d67d8cc11cc14a"
CLASS_NAMES = tuple(entry["name"] for entry in FIXED_PROMPTS)


def validate_runtime_settings(
    dtype: str,
    autocast: str,
    confidence_threshold: float,
    text_prompt_execution: str,
) -> None:
    """Reject settings that diverge from the frozen official SAM3 CUDA path."""
    if dtype != "bfloat16" or autocast != "enabled":
        raise ValueError("Official SAM3 CUDA inference requires bfloat16 autocast")
    if float(confidence_threshold) != 0.0:
        raise ValueError("Zero-shot protocol keeps all native candidates with threshold 0.0")
    if text_prompt_execution != "one_batched_call_8_concepts":
        raise ValueError("This protocol requires one batched grounding call for all eight concepts")


def select_run_names(names: list[str], mode: str, smoke_count: int = 16) -> list[str]:
    """Freeze the exact formal set or take a content-independent uniform smoke sample."""
    ordered = [str(name).strip() for name in names if str(name).strip()]
    if len(ordered) != len(set(ordered)):
        raise ValueError("Fold0 contains duplicate filenames")
    if any("test1" in name.lower().replace("_", "") for name in ordered):
        raise ValueError("Test1 paths are forbidden")
    if mode == "formal":
        if len(ordered) != 1399:
            raise ValueError(f"Formal Fold0 requires 1399 images, got {len(ordered)}")
        return ordered
    if mode != "smoke":
        raise ValueError(f"Unsupported mode: {mode}")
    if not 1 <= smoke_count <= len(ordered):
        raise ValueError(f"Cannot select {smoke_count} images from {len(ordered)}")
    indices = np.linspace(0, len(ordered) - 1, num=smoke_count, dtype=np.int64)
    selected = [ordered[int(index)] for index in indices]
    if len(selected) != len(set(selected)):
        raise RuntimeError("Uniform smoke selection produced duplicate filenames")
    return selected


def validated_cached_prediction(path: Path) -> np.ndarray | None:
    """Return a complete resumable prediction, or None for missing/invalid data."""
    source = Path(path)
    if not source.is_file():
        return None
    try:
        with Image.open(source) as opened:
            prediction = np.asarray(opened, dtype=np.uint8)
    except (OSError, ValueError):
        return None
    try:
        validate_prediction(prediction, (1024, 1024))
    except ValueError:
        return None
    return prediction


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected YAML mapping: {path}")
    return payload


def _validate_protocol_files() -> dict[str, Any]:
    prompts = _load_yaml(PROMPT_CONFIG).get("prompts")
    if prompts != list(FIXED_PROMPTS):
        raise ValueError("Prompt config no longer matches the frozen eight prompts")
    fusion = _load_yaml(FUSION_CONFIG)
    expected_fusion = {
        "source": "native_mask_probability_times_detector_presence_score",
        "within_prompt": "pixelwise_max_over_masks",
        "across_prompts": "pixelwise_argmax",
        "tie_break": "lower_internal_index",
        "internal_to_official": "add_one",
    }
    if fusion != expected_fusion:
        raise ValueError("Fusion config no longer matches the frozen rule")
    config = _load_yaml(RUN_CONFIG)
    processor = config.get("processor", {})
    validate_runtime_settings(
        str(config.get("dtype")),
        str(config.get("autocast")),
        float(processor.get("native_confidence_threshold")),
        str(config.get("text_prompt_execution")),
    )
    return config


def _atomic_save_png(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    Image.fromarray(np.asarray(array, dtype=np.uint8), mode="L").save(temporary, format="PNG")
    os.replace(temporary, path)


def _atomic_save_npz(path: Path, score_maps: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream,
            score_maps=np.asarray(score_maps, dtype=np.float16),
            prompts=np.asarray([entry["prompt"] for entry in FIXED_PROMPTS]),
            official_ids=np.arange(1, 9, dtype=np.uint8),
        )
    os.replace(temporary, path)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("Cannot write an empty per-image metrics table")
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def _safe_command(command: list[str]) -> str:
    try:
        result = subprocess.run(command, text=True, capture_output=True, timeout=60, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return f"UNAVAILABLE: {exc}"
    return (result.stdout or result.stderr).strip()


def _write_environment(path: Path, torch: Any) -> None:
    lines = [
        f"OS: {platform.platform()}",
        f"Python: {sys.version.replace(chr(10), ' ')}",
        f"PyTorch: {torch.__version__}",
        f"CUDA: {torch.version.cuda}",
        f"cuDNN: {torch.backends.cudnn.version()}",
        f"GPU: {torch.cuda.get_device_name(0)}",
        f"VRAM bytes: {torch.cuda.get_device_properties(0).total_memory}",
        "dtype: bfloat16",
        "autocast: torch.autocast(cuda, dtype=torch.bfloat16)",
        "processor tensor dtype before model: float32",
        "score map dtype after CPU conversion: float32",
        "resolved revision: unavailable (manual download; user waived revision traceability)",
        "nvidia-smi:",
        _safe_command(["nvidia-smi"]),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    freeze = _safe_command([sys.executable, "-m", "pip", "freeze"])
    (path.parent / "requirements-lock.txt").write_text(freeze + "\n", encoding="utf-8")


def _save_visualization(path: Path, image: Image.Image, gt: np.ndarray, pred: np.ndarray) -> None:
    from PIL import ImageDraw

    palette = np.asarray(
        [
            [0, 0, 0], [55, 55, 55], [220, 40, 40], [255, 190, 30], [30, 110, 230],
            [185, 135, 80], [45, 180, 75], [150, 215, 70], [240, 240, 240],
        ],
        dtype=np.uint8,
    )
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    gt_rgb = palette[np.asarray(gt, dtype=np.uint8)]
    pred_rgb = palette[np.asarray(pred, dtype=np.uint8)]
    overlay = (rgb.astype(np.float32) * 0.6 + pred_rgb.astype(np.float32) * 0.4).astype(np.uint8)
    panels = [rgb, gt_rgb, pred_rgb, overlay]
    labels = ["Original", "GT (0=Ignore)", "SAM3 prediction", "Prediction overlay"]
    canvas = Image.new("RGB", (4096, 1058), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (panel, label) in enumerate(zip(panels, labels, strict=True)):
        canvas.paste(Image.fromarray(panel), (index * 1024, 34))
        draw.text((index * 1024 + 8, 8), label, fill="black")
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, format="PNG")


def _save_confusion_png(path: Path, cm: np.ndarray) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(10, 8))
    displayed = np.log1p(np.asarray(cm, dtype=np.float64))
    image = axis.imshow(displayed, cmap="Blues")
    axis.set_xticks(range(8), [f"{i + 1} {name}" for i, name in enumerate(CLASS_NAMES)], rotation=45, ha="right")
    axis.set_yticks(range(8), [f"{i + 1} {name}" for i, name in enumerate(CLASS_NAMES)])
    axis.set_xlabel("Predicted")
    axis.set_ylabel("True")
    axis.set_title("SAM3 Zero-shot Confusion Matrix (log1p counts)")
    figure.colorbar(image, ax=axis, label="log1p(pixel count)")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _copy_frozen_config(source: Path, destination: Path) -> None:
    if destination.exists():
        if sha256_file(source) != sha256_file(destination):
            raise RuntimeError(f"Frozen output config differs from source: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def _json_hash(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def run_evaluation(mode: str, smoke_count: int = 16) -> dict[str, Any]:
    """Run strict zero-shot SAM3 on uniform smoke images or all 1,399 Fold0 images."""
    config = _validate_protocol_files()
    all_names = [line.strip() for line in VAL_LIST.read_text(encoding="utf-8").splitlines() if line.strip()]
    names = select_run_names(all_names, mode, smoke_count)
    missing = [str(path) for name in names for path in (TRAIN_IMAGES / name, TRAIN_MASKS / name) if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} inputs; first={missing[0]}")

    checkpoint_sha = sha256_file(CHECKPOINT)
    if checkpoint_sha != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError(f"sam3.pt SHA mismatch: {checkpoint_sha}")
    safetensors_sha = sha256_file(MODEL_SAFETENSORS)
    if safetensors_sha != EXPECTED_SAFETENSORS_SHA256:
        raise ValueError(f"model.safetensors SHA mismatch: {safetensors_sha}")
    identity = {
        "model_sha": checkpoint_sha,
        "prompt_sha": sha256_file(PROMPT_CONFIG),
        "fusion_sha": sha256_file(FUSION_CONFIG),
        "runtime_sha": sha256_file(RUN_CONFIG),
        "split_sha": sha256_file(VAL_LIST),
    }
    run_names_sha = _json_hash(names)
    run_dir = OUTPUT_ROOT / (f"smoke_{smoke_count}" if mode == "smoke" else "formal")
    predictions_dir = run_dir / "predictions"
    score_maps_dir = run_dir / "score_maps_samples"
    metrics_dir = run_dir / "metrics"
    visualizations_dir = run_dir / "visualizations"
    logs_dir = run_dir / "logs"
    for directory in (predictions_dir, score_maps_dir, metrics_dir, visualizations_dir, logs_dir):
        directory.mkdir(parents=True, exist_ok=True)

    for source, output_name in (
        (PROMPT_CONFIG, "prompt_config.yaml"),
        (FUSION_CONFIG, "fusion_rule.yaml"),
        (RUN_CONFIG, "runtime_config.yaml"),
    ):
        _copy_frozen_config(source, OUTPUT_ROOT / output_name)
    atomic_write_json(OUTPUT_ROOT / "config_hashes.json", identity)

    progress_path = run_dir / "progress.json"
    resume_count = 0
    inference_seconds_by_file: dict[str, float] = {}
    if progress_path.exists():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if not same_identity(identity, progress) or progress.get("run_names_sha") != run_names_sha:
            raise RuntimeError("Resume identity differs from the frozen model/prompt/fusion/split/run set")
        resume_count = int(progress.get("resume_count", 0)) + 1
        inference_seconds_by_file = {
            str(key): float(value) for key, value in progress.get("inference_seconds_by_file", {}).items()
        }

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if str(SOURCE_ROOT) not in sys.path:
        sys.path.insert(0, str(SOURCE_ROOT))
    import torch
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    from metrics_adapter import load_official_metrics, per_image_metrics
    from sam3_inference import batched_prompt_score_maps

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This frozen run requires a CUDA GPU with BF16 support")
    official_metrics = load_official_metrics(OFFICIAL_METRICS)
    if not (OUTPUT_ROOT / "environment.txt").exists():
        _write_environment(OUTPUT_ROOT / "environment.txt", torch)

    provenance = {
        "repo_url": "https://huggingface.co/Justin331/sam3/tree/main",
        "repo_id": "Justin331/sam3",
        "requested_revision": "main",
        "resolved_revision": None,
        "resolved_revision_note": "Unavailable after manual download; user waived revision traceability.",
        "local_model_path": str(MODEL_ROOT),
        "checkpoint_used": str(CHECKPOINT),
        "trust_remote_code": False,
        "sam3_pt_sha256": checkpoint_sha,
        "model_safetensors_sha256": safetensors_sha,
        "implementation_source": str(SOURCE_ROOT),
        "implementation_role": "Official Meta SAM3 reference implementation; no alternate checkpoint used.",
    }
    atomic_write_json(OUTPUT_ROOT / "model_provenance.json", provenance)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    load_started = time.perf_counter()
    model = build_sam3_image_model(
        checkpoint_path=str(CHECKPOINT),
        load_from_HF=False,
        device="cuda",
        eval_mode=True,
        enable_segmentation=True,
        enable_inst_interactivity=False,
        compile=False,
    )
    model.eval()
    parameter_count = sum(int(parameter.numel()) for parameter in model.parameters())
    processor = Sam3Processor(
        model,
        resolution=int(config["processor"]["image_size"]),
        device="cuda",
        confidence_threshold=float(config["processor"]["native_confidence_threshold"]),
    )
    torch.cuda.synchronize()
    model_load_seconds = time.perf_counter() - load_started

    sample_count = len(names) if mode == "smoke" else 32
    sample_names = set(select_run_names(all_names, "smoke", sample_count))
    cm = np.zeros((8, 8), dtype=np.int64)
    rows: list[dict[str, Any]] = []
    processed: list[str] = []
    failed: list[str] = []
    run_started = time.perf_counter()

    for index, name in enumerate(names, start=1):
        prediction_path = predictions_dir / name
        score_path = score_maps_dir / f"{Path(name).stem}.npz"
        prediction = validated_cached_prediction(prediction_path)
        need_scores = name in sample_names and not score_path.is_file()
        try:
            with Image.open(TRAIN_IMAGES / name) as opened:
                image = opened.convert("RGB")
            if prediction is None or need_scores:
                torch.cuda.synchronize()
                image_started = time.perf_counter()
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    score_maps = batched_prompt_score_maps(
                        model,
                        processor,
                        image,
                        tuple(entry["prompt"] for entry in FIXED_PROMPTS),
                    )
                torch.cuda.synchronize()
                inference_seconds_by_file[name] = time.perf_counter() - image_started
                if score_maps.shape != (8, 1024, 1024) or not np.isfinite(score_maps).all():
                    raise ValueError(f"Invalid score maps for {name}: {score_maps.shape}")
                generated = fuse_score_maps(score_maps)
                if prediction is not None and not np.array_equal(prediction, generated):
                    raise RuntimeError(f"Resumed prediction is not deterministic for {name}")
                prediction = generated
                _atomic_save_png(prediction_path, prediction)
                if name in sample_names:
                    _atomic_save_npz(score_path, score_maps)
            if prediction is None:
                raise RuntimeError(f"Prediction was not generated for {name}")
            with Image.open(TRAIN_MASKS / name) as opened:
                gt = np.asarray(opened, dtype=np.uint8)
            if gt.shape != (1024, 1024):
                raise ValueError(f"Expected 1024x1024 GT for {name}, got {gt.shape}")
            image_cm = official_metrics.confusion_from_official(gt, prediction)
            cm += image_cm
            rows.append(per_image_metrics(name, gt, prediction))
            if name in sample_names:
                _save_visualization(visualizations_dir / name, image, gt, prediction)
            processed.append(name)
        except Exception:
            failed.append(name)
            atomic_write_json(
                progress_path,
                {
                    **identity,
                    "mode": mode,
                    "run_names_sha": run_names_sha,
                    "resume_count": resume_count,
                    "processed": processed,
                    "failed": failed,
                    "inference_seconds_by_file": inference_seconds_by_file,
                },
            )
            raise
        atomic_write_json(
            progress_path,
            {
                **identity,
                "mode": mode,
                "run_names_sha": run_names_sha,
                "resume_count": resume_count,
                "processed": processed,
                "failed": failed,
                "inference_seconds_by_file": inference_seconds_by_file,
            },
        )
        print(f"[{index}/{len(names)}] {name} inference_s={inference_seconds_by_file.get(name, 0.0):.3f}", flush=True)

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - run_started
    peak_vram = int(torch.cuda.max_memory_allocated())
    checkpoint_sha_after = sha256_file(CHECKPOINT)
    if checkpoint_sha_after != checkpoint_sha:
        raise RuntimeError("Model checkpoint changed during inference")
    if failed or len(processed) != len(names):
        raise RuntimeError(f"Incomplete run: processed={len(processed)} failed={failed}")

    metric_payload = official_metrics.save_metrics(
        cm,
        metrics_dir,
        {"experiment": "sam3_zero_v1_batched", "mode": mode, "images": len(names)},
    )
    metric_payload["confusion_matrix"] = cm.tolist()
    metric_payload["row_axis"] = "True Official ID 1..8"
    metric_payload["column_axis"] = "Predicted Official ID 1..8"
    atomic_write_json(metrics_dir / "official_summary.json", metric_payload)
    _write_csv(metrics_dir / "per_image_metrics.csv", rows)
    _save_confusion_png(metrics_dir / "confusion_matrix.png", cm)

    times = np.asarray([inference_seconds_by_file[name] for name in names], dtype=np.float64)
    score_map_bytes_per_image = 8 * 1024 * 1024 * np.dtype(np.float32).itemsize
    runtime = {
        "model_load_seconds": model_load_seconds,
        "total_elapsed_seconds": elapsed,
        "mean_inference_seconds_per_image": float(times.mean()),
        "median_inference_seconds_per_image": float(np.median(times)),
        "images_per_hour": float(3600.0 / times.mean()),
        "peak_gpu_vram_bytes": peak_vram,
        "peak_gpu_vram_mib": peak_vram / 1024**2,
        "score_map_bytes_per_image_float32": score_map_bytes_per_image,
        "prediction_bytes_per_image_uint8": 1024 * 1024,
        "estimated_1399_inference_seconds": float(times.mean() * 1399),
        "estimated_1399_raw_score_map_bytes": int(score_map_bytes_per_image * 1399),
        "saved_full_score_maps": False,
        "saved_score_map_samples": len(sample_names),
    }
    atomic_write_json(run_dir / "runtime_stats.json", runtime)
    ended = datetime.now(timezone.utc).isoformat()
    manifest = {
        "experiment": "sam3_zero_v1_batched",
        "task": "strict zero-shot prompt-based semantic segmentation",
        "dataset_root": str(AIC_ROOT),
        "split_version": "v1 Fold0",
        **identity,
        "validation_count": len(names),
        "mode": mode,
        "dtype": "bfloat16 autocast",
        "processor_settings": config["processor"],
        "parameter_count": parameter_count,
        "start_time_utc": datetime.fromtimestamp(time.time() - elapsed, timezone.utc).isoformat(),
        "end_time_utc": ended,
        "command": " ".join(sys.argv),
        "processed_images": len(processed),
        "failed_images": len(failed),
        "resume_count": resume_count,
        "weights_unchanged": checkpoint_sha_after == checkpoint_sha,
        "training_executed": False,
        "fine_tuning_executed": False,
        "backward_executed": False,
        "test1_full_inference_executed": False,
        "submission_generated": False,
    }
    atomic_write_json(run_dir / "run_manifest.json", manifest)

    if mode == "formal" and YOLO_BASELINE.is_file():
        baseline = json.loads(YOLO_BASELINE.read_text(encoding="utf-8"))
        comparison = []
        for name in CLASS_NAMES:
            sam_value = float(metric_payload["per_class_iou"][name])
            yolo_value = float(baseline["per_class_iou"][name])
            comparison.append({"class": name, "sam3_zero_shot_iou": sam_value, "yolo_finetuned_iou": yolo_value, "delta": sam_value - yolo_value})
        comparison.append({"class": "mIoU", "sam3_zero_shot_iou": float(metric_payload["miou"]), "yolo_finetuned_iou": float(baseline["best_miou"]), "delta": float(metric_payload["miou"]) - float(baseline["best_miou"])})
        _write_csv(metrics_dir / "yolo_comparison.csv", comparison)

    summary = {"manifest": manifest, "runtime": runtime, "metrics": metric_payload, "provenance": provenance}
    atomic_write_json(run_dir / "result_summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "formal"), required=True)
    parser.add_argument("--smoke-count", type=int, default=16)
    args = parser.parse_args()
    run_evaluation(args.mode, args.smoke_count)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fuse_score_maps(scores: np.ndarray) -> np.ndarray:
    """Fuse comparable class maps by argmax; NumPy resolves ties to lower index."""
    array = np.asarray(scores)
    if array.ndim != 3 or array.shape[0] != 8:
        raise ValueError(f"Expected 8 x H x W score maps, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError("Score maps contain non-finite values")
    prediction = np.argmax(array, axis=0).astype(np.uint8) + 1
    validate_prediction(prediction, tuple(prediction.shape))
    return prediction


def validate_prediction(prediction: np.ndarray, expected_shape: tuple[int, int]) -> None:
    array = np.asarray(prediction)
    if array.shape != expected_shape:
        raise ValueError(f"Prediction shape {array.shape} does not match {expected_shape}")
    if array.ndim != 2 or array.dtype != np.uint8:
        raise ValueError("Prediction must be a two-dimensional uint8 array")
    if array.size and (array.min() < 1 or array.max() > 8):
        raise ValueError("Prediction IDs must be within 1..8")


def same_identity(expected: dict[str, Any], actual: dict[str, Any]) -> bool:
    """Resume is permitted only when all frozen identity fields match exactly."""
    return all(expected.get(field) == actual.get(field) for field in IDENTITY_FIELDS)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, destination)


if __name__ == "__main__":
    main()
