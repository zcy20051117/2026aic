from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import tarfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import yaml
from ultralytics import YOLO


AIC_ROOT = Path("/root/autodl-tmp/aic")
CODE_ROOT = AIC_ROOT / "code"
BACKUP_ROOT = AIC_ROOT / "backups"
BUNDLE_NAME = "yolo26l_sem_baseline_v1_repro"
STAGING = BACKUP_ROOT / BUNDLE_NAME
ARCHIVE = BACKUP_ROOT / f"{BUNDLE_NAME}.tar.gz"
SIDECAR = BACKUP_ROOT / f"{BUNDLE_NAME}.tar.gz.sha256"
VERIFY_DIR = BACKUP_ROOT / f".{BUNDLE_NAME}_server_verify"

EXPERIMENT = CODE_ROOT / "outputs/train/yolo26l_sem_baseline_v1"
PRETRAINED = CODE_ROOT / "models/yolo26l-sem.pt"
BEST = EXPERIMENT / "weights/best.pt"
LAST = EXPERIMENT / "weights/last.pt"
SPLIT = AIC_ROOT / "splits/v1"
EXPECTED_SPLIT_SHA256 = "6ce1613e15800f5d8a9ef4bbe46eb0997fd587376a94699d2cce523343d92f0a"

CLASSES = [
    "Background",
    "Building",
    "Road",
    "Water",
    "Barren",
    "Vegetation",
    "Agricultural",
    "Vehicle",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_identity(path: Path) -> dict:
    stat = path.stat()
    return {
        "source_path": str(path),
        "size_bytes": stat.st_size,
        "mtime": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
        "sha256": sha256_file(path),
    }


def read_nonempty_lines(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def safe_copytree(source: Path, destination: Path, *, extra_ignore: set[str] | None = None) -> None:
    extra_ignore = extra_ignore or set()

    def ignore(_directory: str, names: list[str]) -> set[str]:
        ignored = {
            name
            for name in names
            if name in {"__pycache__", ".ipynb_checkpoints", ".cache", ".venv"}
            or name.endswith(".pyc")
            or name in extra_ignore
        }
        return ignored

    shutil.copytree(source, destination, symlinks=True, ignore=ignore)


def ensure_no_active_training() -> None:
    current_pid = os.getpid()
    matches: list[str] = []
    proc_root = Path("/proc")
    for proc in proc_root.iterdir():
        if not proc.name.isdigit() or int(proc.name) == current_pid:
            continue
        try:
            cmdline = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if "train_yolo26l_sem.py" in cmdline or "run_formal.sh" in cmdline:
            matches.append(f"{proc.name}: {cmdline}")
    if matches:
        raise RuntimeError("Formal training still appears active:\n" + "\n".join(matches))


def validate_experiment() -> dict:
    required = [
        PRETRAINED,
        BEST,
        LAST,
        EXPERIMENT / "epoch_metrics.csv",
        EXPERIMENT / "results.csv",
        EXPERIMENT / "best_metrics.json",
        EXPERIMENT / "args.yaml",
        CODE_ROOT / "configs/train_config_resolved.yaml",
        CODE_ROOT / "common/custom_semantic.py",
        CODE_ROOT / "train/train_yolo26l_sem.py",
        CODE_ROOT / "train/evaluate_val.py",
        CODE_ROOT / "inference/infer_test1.py",
        CODE_ROOT / "inference/validate_submission.py",
        CODE_ROOT / "requirements-lock.txt",
        CODE_ROOT / "environment.txt",
        SPLIT / "fold_assignment.csv",
        SPLIT / "train.txt",
        SPLIT / "val.txt",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing required artifacts:\n" + "\n".join(missing))

    split_sha = sha256_file(SPLIT / "fold_assignment.csv")
    if split_sha != EXPECTED_SPLIT_SHA256:
        raise RuntimeError(f"Frozen split hash mismatch: {split_sha}")

    train_names = read_nonempty_lines(SPLIT / "train.txt")
    val_names = read_nonempty_lines(SPLIT / "val.txt")
    if len(train_names) != 5597 or len(val_names) != 1399:
        raise RuntimeError(f"Unexpected split sizes: {len(train_names)} / {len(val_names)}")
    if set(train_names) & set(val_names) or len(set(train_names) | set(val_names)) != 6996:
        raise RuntimeError("Split overlap or union check failed")

    train_images = sorted((AIC_ROOT / "train/images").glob("*.png"))
    train_masks = sorted((AIC_ROOT / "train/masks").glob("*.png"))
    test1_images = sorted((AIC_ROOT / "test_1/images").glob("*.png"))
    if (len(train_images), len(train_masks), len(test1_images)) != (6996, 6996, 500):
        raise RuntimeError("Official dataset counts are not 6996/6996/500")
    image_names = {p.name for p in train_images}
    mask_names = {p.name for p in train_masks}
    if image_names != mask_names or image_names != set(train_names) | set(val_names):
        raise RuntimeError("Dataset filenames do not match split/image-mask identity")

    with (EXPERIMENT / "epoch_metrics.csv").open("r", encoding="utf-8-sig", newline="") as stream:
        epoch_rows = list(csv.DictReader(stream))
    if not epoch_rows:
        raise RuntimeError("epoch_metrics.csv is empty")
    best_row = max(epoch_rows, key=lambda row: float(row["miou"]))
    final_row = epoch_rows[-1]
    best_metrics = json.loads((EXPERIMENT / "best_metrics.json").read_text(encoding="utf-8"))
    if int(best_row["epoch"]) != int(best_metrics["best_epoch"]):
        raise RuntimeError("Best epoch mismatch between epoch_metrics.csv and best_metrics.json")
    if abs(float(best_row["miou"]) - float(best_metrics["best_miou"])) > 1e-8:
        raise RuntimeError("Best mIoU mismatch between epoch_metrics.csv and best_metrics.json")
    if int(final_row["epoch"]) != 83 or int(final_row["epochs_without_improvement"]) != 20:
        raise RuntimeError("Training end/early-stop identity is not the expected completed run")

    args = yaml.safe_load((EXPERIMENT / "args.yaml").read_text(encoding="utf-8"))
    resolved = yaml.safe_load((CODE_ROOT / "configs/train_config_resolved.yaml").read_text(encoding="utf-8"))
    if args.get("task") != "semantic" or args.get("name") != "yolo26l_sem_baseline_v1":
        raise RuntimeError("Formal args do not identify the semantic Baseline v1")

    test1_outputs = [p for p in (CODE_ROOT / "outputs/test1").rglob("*") if p.is_file()]
    if test1_outputs:
        raise RuntimeError("Test1 output files exist; prompt requires no formal Test1 inference")

    checkpoint_identities = {
        "pretrained": file_identity(PRETRAINED),
        "best": file_identity(BEST),
        "last": file_identity(LAST),
    }
    load_tests: dict[str, dict] = {}
    for name, path in (("pretrained", PRETRAINED), ("best", BEST), ("last", LAST)):
        model = YOLO(str(path))
        parameter_count = sum(parameter.numel() for parameter in model.model.parameters())
        load_tests[name] = {"status": "PASS", "task": model.task, "parameters": parameter_count}
        if model.task != "semantic":
            raise RuntimeError(f"{name} checkpoint task is {model.task}, not semantic")
        del model

    environment = json.loads((CODE_ROOT / "environment.txt").read_text(encoding="utf-8"))
    exit_code_path = CODE_ROOT / "logs/yolo26l_sem_baseline_v1.exit_code"
    exit_code = int(exit_code_path.read_text().strip()) if exit_code_path.is_file() else None
    return {
        "train_names": train_names,
        "val_names": val_names,
        "train_images": train_images,
        "train_masks": train_masks,
        "test1_images": test1_images,
        "epoch_rows": epoch_rows,
        "best_row": best_row,
        "final_row": final_row,
        "best_metrics": best_metrics,
        "args": args,
        "resolved": resolved,
        "environment": environment,
        "split_sha256": split_sha,
        "checkpoints": checkpoint_identities,
        "load_tests": load_tests,
        "training_exit_code": exit_code,
    }


def build_data_manifest(paths: list[Path], output: Path) -> dict:
    def item(path: Path) -> tuple[str, str, int]:
        return sha256_file(path), path.relative_to(AIC_ROOT).as_posix(), path.stat().st_size

    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(item, paths))
    records.sort(key=lambda record: record[1])
    output.write_text("".join(f"{digest}  {relative}\n" for digest, relative, _ in records), encoding="utf-8")
    return {"file_count": len(records), "total_bytes": sum(size for _, _, size in records)}


def write_reproduce_readme(summary: dict, data_summary: dict, test_summary: dict) -> None:
    metrics = summary["best_metrics"]
    class_lines = "\n".join(f"- {name}: {metrics['per_class_iou'][name]:.9f}" for name in CLASSES)
    pretrained_sha = summary["checkpoints"]["pretrained"]["sha256"]
    split_sha = summary["split_sha256"]
    text = f"""# YOLO26l-sem Baseline v1 Reproducibility Bundle

Generated from the completed AutoDL experiment. This is semantic segmentation, not instance segmentation.

## Experiment Identity

- Experiment: YOLO26l-sem Baseline v1
- Model: yolo26l-sem.pt
- Best checkpoint: `weights/best.pt`
- Best epoch: {metrics['best_epoch']}
- Best Fold0 mIoU: {metrics['best_miou']:.5f}
- Training stopped at epoch {int(summary['final_row']['epoch'])} after patience 20.

## Dataset

Official data are intentionally excluded. Restore them beneath an AIC root as:

```text
train/images/       6996 PNGs
train/masks/        6996 PNGs
test_1/images/       500 PNGs
splits/v1/          restore from this bundle's split/
```

From the AIC root, verify the exact inputs with:

```bash
sha256sum -c /path/to/bundle/manifests/dataset_manifest.sha256
sha256sum -c /path/to/bundle/manifests/test1_manifest.sha256
```

Training manifest: {data_summary['total_file_count']} files, {data_summary['total_bytes']} bytes. Test1 manifest: {test_summary['total_file_count']} files, {test_summary['total_bytes']} bytes.

## Classes / Label Mapping

Official IDs: 0 Ignore, 1 Background, 2 Building, 3 Road, 4 Water, 5 Barren, 6 Vegetation, 7 Agricultural, 8 Vehicle.

Training IDs: Official 0 -> 255 (ignored); Official 1..8 -> YOLO 0..7. Predictions map YOLO 0..7 -> Official 1..8.

## Split

- Version: v1
- Train: 5597 (Fold1-4)
- Validation: 1399 (Fold0)
- `fold_assignment.csv` SHA-256: `{split_sha}`

Verify with `sha256sum split/fold_assignment.csv`.

## Environment

Do not copy the old virtual environment; it is excluded. On a compatible AutoDL PyTorch image:

```bash
python -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r environment/requirements-lock.txt
```

Exact observed software/hardware is recorded in `environment/environment.txt` and `EXPERIMENT_SUMMARY.json`. Small numerical differences may remain across GPUs, drivers, CUDA, cuDNN and PyTorch kernels; this is experiment-level reproducibility, not a promise of bitwise training identity across hardware.

## Model

The official pretrained model is bundled as `models/yolo26l-sem.pt` so the initialization is frozen. SHA-256: `{pretrained_sha}`. Source information is in `models/model_info.txt`.

## Training

Restore this bundle's `code/` directories and root project files to the server code directory, restore `models/yolo26l-sem.pt`, and restore `split/` to `splits/v1/`. Then:

```bash
source env.sh
python scripts/prepare_split_view.py
python train/train_yolo26l_sem.py
```

The resolved configuration records 1024 input, batch 8, workers 8, seed 42, deterministic mode, full fine-tuning, no semantic random augmentation, no class weighting, and the project-local CE-only semantic loss.

## Resume

Place `weights/last.pt` at the formal output checkpoint path and run:

```bash
source env.sh
python train/train_yolo26l_sem.py --resume
```

## Validation

To evaluate fixed Fold0 with the official-style 8-class mIoU evaluator:

```bash
source env.sh
python train/evaluate_val.py --model outputs/train/yolo26l_sem_baseline_v1/weights/best.pt --output outputs/val/yolo26l_sem_baseline_v1
```

The completed run retained native full-Fold0 best-checkpoint validation in the formal training output/log. A separate final independent full-Fold0 output directory was not present when this bundle was built; no result was fabricated.

## Test1 Inference

Only after validation, use `best.pt`:

```bash
source env.sh
python inference/infer_test1.py
python inference/validate_submission.py
```

No formal Test1 prediction or submission is contained in this backup.

## Final Metrics

- mIoU: {metrics['best_miou']:.9f}
- Pixel accuracy: {metrics['pixel_accuracy']:.9f}
{class_lines}

## Integrity

Run `sha256sum -c MANIFEST.sha256` in this bundle root. The archive sidecar validates the compressed archive itself.
"""
    (STAGING / "README_REPRODUCE.md").write_text(text, encoding="utf-8")


def verify_internal_manifest(bundle_root: Path) -> dict:
    manifest = bundle_root / "MANIFEST.sha256"
    lines = read_nonempty_lines(manifest)
    listed: set[str] = set()
    for line in lines:
        digest, relative = line.split("  ", 1)
        rel_path = Path(relative)
        if rel_path.is_absolute() or ".." in rel_path.parts or relative == "MANIFEST.sha256":
            raise RuntimeError(f"Unsafe/internal manifest entry: {relative}")
        actual = sha256_file(bundle_root / rel_path)
        if actual != digest:
            raise RuntimeError(f"Internal manifest mismatch: {relative}")
        listed.add(rel_path.as_posix())
    actual_files = {
        path.relative_to(bundle_root).as_posix()
        for path in bundle_root.rglob("*")
        if path.is_file() and path.name != "MANIFEST.sha256"
    }
    if listed != actual_files:
        raise RuntimeError(f"Internal manifest file-set mismatch: listed={len(listed)} actual={len(actual_files)}")
    return {"status": "PASS", "files_verified": len(listed)}


def create_internal_manifest() -> dict:
    files = sorted(
        (path for path in STAGING.rglob("*") if path.is_file() and path.name != "MANIFEST.sha256"),
        key=lambda path: path.relative_to(STAGING).as_posix(),
    )
    with (STAGING / "MANIFEST.sha256").open("w", encoding="utf-8", newline="\n") as stream:
        for path in files:
            stream.write(f"{sha256_file(path)}  {path.relative_to(STAGING).as_posix()}\n")
    return verify_internal_manifest(STAGING)


def main() -> None:
    print("[1/9] Confirming completed experiment identity", flush=True)
    ensure_no_active_training()
    if STAGING.exists() or ARCHIVE.exists() or SIDECAR.exists():
        raise FileExistsError("Backup staging/archive already exists; refusing to overwrite")
    BACKUP_ROOT.mkdir(parents=True, exist_ok=True)
    state = validate_experiment()
    print("CHECKPOINT_LOAD_TEST=PASS", flush=True)

    print("[2/9] Creating isolated staging tree", flush=True)
    STAGING.mkdir()
    for directory in ("train", "inference", "common", "scripts", "configs"):
        safe_copytree(CODE_ROOT / directory, STAGING / "code" / directory)
    shutil.copy2(CODE_ROOT / "README.md", STAGING / "code/README.md")

    (STAGING / "models").mkdir()
    shutil.copy2(PRETRAINED, STAGING / "models/yolo26l-sem.pt")
    shutil.copy2(CODE_ROOT / "models/model_info.txt", STAGING / "models/model_info.txt")
    (STAGING / "weights").mkdir()
    shutil.copy2(BEST, STAGING / "weights/best.pt")
    shutil.copy2(LAST, STAGING / "weights/last.pt")
    safe_copytree(SPLIT, STAGING / "split")

    safe_copytree(EXPERIMENT, STAGING / "results", extra_ignore={"weights"})
    validation_source = CODE_ROOT / "outputs/val/epoch1_crosscheck"
    if validation_source.is_dir():
        safe_copytree(validation_source, STAGING / "validation/epoch1_crosscheck", extra_ignore={"pred_yolo"})

    (STAGING / "environment").mkdir()
    for filename in (
        "environment.txt",
        "requirements.txt",
        "requirements-lock.txt",
        "env.sh",
        "official_data_manifest.json",
    ):
        source = CODE_ROOT / filename
        if source.is_file():
            shutil.copy2(source, STAGING / "environment" / filename)
    (STAGING / "logs").mkdir()
    for filename in (
        "yolo26l_sem_baseline_v1.log",
        "yolo26l_sem_baseline_v1.exit_code",
        "yolo26l_sem_baseline_v1_final_validation.log",
    ):
        source = CODE_ROOT / "logs" / filename
        if source.is_file():
            shutil.copy2(source, STAGING / "logs" / filename)

    print("[3/9] Hashing official Train images and masks", flush=True)
    (STAGING / "manifests").mkdir()
    dataset_paths = state["train_images"] + state["train_masks"]
    dataset_stats = build_data_manifest(dataset_paths, STAGING / "manifests/dataset_manifest.sha256")
    dataset_summary = {
        "image_count": len(state["train_images"]),
        "mask_count": len(state["train_masks"]),
        "total_file_count": dataset_stats["file_count"],
        "total_bytes": dataset_stats["total_bytes"],
        "generated_utc": utc_now(),
        "hash_algorithm": "SHA-256",
        "project_root_reference": ".",
        "data_directories": ["train/images", "train/masks"],
    }
    (STAGING / "manifests/dataset_manifest_summary.json").write_text(
        json.dumps(dataset_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("[4/9] Hashing official Test1 inputs", flush=True)
    test_stats = build_data_manifest(state["test1_images"], STAGING / "manifests/test1_manifest.sha256")
    test_summary = {
        "image_count": len(state["test1_images"]),
        "total_file_count": test_stats["file_count"],
        "total_bytes": test_stats["total_bytes"],
        "generated_utc": utc_now(),
        "hash_algorithm": "SHA-256",
        "project_root_reference": ".",
        "data_directories": ["test_1/images"],
        "inference_executed": False,
    }
    (STAGING / "manifests/test1_manifest_summary.json").write_text(
        json.dumps(test_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("[5/9] Writing experiment summary and reproduce guide", flush=True)
    args = state["args"]
    resolved = state["resolved"]
    env = state["environment"]
    metrics = state["best_metrics"]
    summary = {
        "experiment_name": "yolo26l_sem_baseline_v1",
        "task": "semantic",
        "model": "yolo26l-sem.pt",
        "pretrained_model_identity": "Ultralytics official yolo26l-sem.pt (Cityscapes pretrained)",
        "split_version": "v1",
        "train_count": len(state["train_names"]),
        "validation_count": len(state["val_names"]),
        "validation_fold": 0,
        "input_size": args.get("imgsz"),
        "batch": args.get("batch"),
        "workers": args.get("workers"),
        "optimizer": resolved.get("optimizer_class"),
        "resolved_learning_rate_param_groups": resolved.get("optimizer_param_groups"),
        "weight_decay": args.get("weight_decay"),
        "scheduler": resolved.get("scheduler_class"),
        "warmup_epochs": args.get("warmup_epochs"),
        "full_fine_tune": args.get("freeze") is None,
        "augmentation": "OFF for semantic random augmentations",
        "class_weighting": "OFF (cls_pw=0.0)",
        "loss": resolved.get("loss"),
        "seed": args.get("seed"),
        "deterministic": args.get("deterministic"),
        "max_epochs": args.get("epochs"),
        "patience": args.get("patience"),
        "actual_training_end_epoch": int(state["final_row"]["epoch"]),
        "early_stopping": True,
        "best_epoch": int(metrics["best_epoch"]),
        "best_miou": float(metrics["best_miou"]),
        "per_class_iou": metrics["per_class_iou"],
        "pixel_accuracy": float(metrics["pixel_accuracy"]),
        "checkpoints": state["checkpoints"],
        "checkpoint_load_tests": state["load_tests"],
        "split_assignment_sha256": state["split_sha256"],
        "dataset_manifest": dataset_summary,
        "test1_manifest": test_summary,
        "environment": {
            "os": env.get("os", platform.platform()),
            "gpu": env.get("gpu"),
            "vram_gib": env.get("vram_gib"),
            "nvidia_driver": env.get("driver"),
            "python": env.get("python"),
            "pytorch": env.get("pytorch"),
            "cuda": env.get("torch_cuda"),
            "cudnn": env.get("cudnn"),
            "ultralytics": env.get("ultralytics"),
        },
        "training_exit_code": state["training_exit_code"],
        "formal_independent_final_validation_present": (CODE_ROOT / "outputs/val/yolo26l_sem_baseline_v1").is_dir(),
        "test1_inference_executed": False,
        "generated_utc": utc_now(),
    }
    (STAGING / "EXPERIMENT_SUMMARY.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_reproduce_readme(state, dataset_summary, test_summary)

    validation_record = {
        "experiment_identity": "PASS",
        "split_integrity": "PASS",
        "checkpoint_load_test": "PASS",
        "checkpoint_tasks": {name: item["task"] for name, item in state["load_tests"].items()},
        "test1_inference_absent": True,
        "excluded": ["official Train PNGs", "official Test1 PNGs", ".venv", ".cache", "data_views"],
        "generated_utc": utc_now(),
    }
    (STAGING / "BUNDLE_VALIDATION.json").write_text(
        json.dumps(validation_record, indent=2), encoding="utf-8"
    )

    print("[6/9] Preflight and internal manifest verification", flush=True)
    symlinks = [path for path in STAGING.rglob("*") if path.is_symlink()]
    if symlinks:
        raise RuntimeError("Symlinks unexpectedly present in bundle: " + ", ".join(map(str, symlinks)))
    banned_parts = {".venv", ".cache", "__pycache__", ".ipynb_checkpoints", "data_views"}
    violations = [path for path in STAGING.rglob("*") if banned_parts.intersection(path.parts)]
    if violations:
        raise RuntimeError("Excluded paths found in staging: " + ", ".join(map(str, violations[:10])))
    suspicious = [
        path
        for path in STAGING.rglob("*")
        if path.is_file() and any(token in path.name.lower() for token in ("ssh.txt", "credential", "password"))
    ]
    if suspicious:
        raise RuntimeError("Credential-like filenames found in staging")
    internal = create_internal_manifest()
    print(f"INTERNAL_MANIFEST={internal}", flush=True)

    all_files = [path for path in STAGING.rglob("*") if path.is_file()]
    largest = sorted(((path.stat().st_size, path.relative_to(STAGING).as_posix()) for path in all_files), reverse=True)[:8]
    bundle_bytes = sum(path.stat().st_size for path in all_files)
    print(f"STAGING_FILES={len(all_files)} STAGING_BYTES={bundle_bytes}", flush=True)
    for size, relative in largest:
        print(f"LARGEST {size} {relative}", flush=True)

    print("[7/9] Creating tar.gz archive", flush=True)
    with tarfile.open(ARCHIVE, "w:gz", compresslevel=6) as archive:
        archive.add(STAGING, arcname=BUNDLE_NAME, recursive=True)
    archive_sha = sha256_file(ARCHIVE)
    SIDECAR.write_text(f"{archive_sha}  {ARCHIVE.name}\n", encoding="ascii")

    print("[8/9] Testing gzip/tar structure", flush=True)
    with tarfile.open(ARCHIVE, "r:gz") as archive:
        names = archive.getnames()
        if not names or any(name.split("/", 1)[0] != BUNDLE_NAME for name in names):
            raise RuntimeError("Archive top-level structure is invalid")
        for member in archive:
            if member.isfile():
                extracted = archive.extractfile(member)
                if extracted is not None:
                    while extracted.read(4 * 1024 * 1024):
                        pass

    print("[9/9] Server extract and internal manifest verification", flush=True)
    if VERIFY_DIR.exists():
        raise FileExistsError(f"Verification directory already exists: {VERIFY_DIR}")
    VERIFY_DIR.mkdir()
    try:
        with tarfile.open(ARCHIVE, "r:gz") as archive:
            archive.extractall(VERIFY_DIR, filter="data")
        extracted_root = VERIFY_DIR / BUNDLE_NAME
        server_extract = verify_internal_manifest(extracted_root)
        extracted_summary = json.loads((extracted_root / "EXPERIMENT_SUMMARY.json").read_text(encoding="utf-8"))
        if extracted_summary["best_epoch"] != summary["best_epoch"] or extracted_summary["best_miou"] != summary["best_miou"]:
            raise RuntimeError("Extracted experiment identity mismatch")
    finally:
        shutil.rmtree(VERIFY_DIR)

    print("SERVER_EXTRACT_VERIFY=PASS", flush=True)
    print(f"ARCHIVE={ARCHIVE}", flush=True)
    print(f"ARCHIVE_SIZE_BYTES={ARCHIVE.stat().st_size}", flush=True)
    print(f"ARCHIVE_SHA256={archive_sha}", flush=True)
    print("REMOTE_BUNDLE_STATUS=SUCCESS", flush=True)


if __name__ == "__main__":
    main()
