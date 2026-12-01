from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import yaml

from common.labels import OFFICIAL_NAMES
from common.paths import CODE_ROOT


SEARCH_CONFIG = CODE_ROOT / "configs" / "twofold_search.yaml"
SEARCH_OUTPUT = CODE_ROOT / "outputs" / "twofold_search"
BACKUP_ROOT = Path("/root/autodl-fs/yolo26_twofold_backup")


def write_yaml(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def run(command: list[str]) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=CODE_ROOT, check=True)


def backup_experiment(train_output: Path, val_output: Path) -> None:
    """Persist each completed experiment before the next long run starts."""
    if not BACKUP_ROOT.parent.is_dir():
        raise FileNotFoundError(BACKUP_ROOT.parent)
    destinations = (
        (train_output, BACKUP_ROOT / "outputs" / "train" / train_output.name),
        (val_output, BACKUP_ROOT / "outputs" / "val" / val_output.name),
    )
    for source, destination in destinations:
        destination.mkdir(parents=True, exist_ok=True)
        run(["rsync", "-a", f"{source}/", f"{destination}/"])


def config_sha256(path: Path = SEARCH_CONFIG) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolved_config_sha256(config: dict) -> str:
    encoded = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def verify_backup_target(path: Path, system_root: Path = Path("/")) -> Path:
    """Require the persistent target to resolve onto a different device than the system root."""
    resolved = path.resolve(strict=True)
    if not resolved.is_dir():
        raise NotADirectoryError(resolved)
    if os.stat(resolved).st_dev == os.stat(system_root.resolve(strict=True)).st_dev:
        raise RuntimeError(f"Backup target is not on a separate mounted filesystem: {resolved}")
    if sys.platform.startswith("linux"):
        result = subprocess.run(
            ["findmnt", "-T", str(resolved), "-n", "-o", "FSTYPE"],
            check=True,
            capture_output=True,
            text=True,
        )
        filesystem_type = result.stdout.strip()
        if not filesystem_type or filesystem_type in {"overlay", "tmpfs", "ramfs"}:
            raise RuntimeError(f"Backup target has a non-persistent filesystem type: {filesystem_type!r}")
    probe_path = None
    try:
        with tempfile.NamedTemporaryFile(prefix=".twofold_backup_probe_", dir=resolved, delete=False) as probe:
            probe_path = Path(probe.name)
            probe.write(b"persistent-backup-probe")
            probe.flush()
            os.fsync(probe.fileno())
        if probe_path.read_bytes() != b"persistent-backup-probe":
            raise RuntimeError(f"Backup target read-back failed: {resolved}")
    finally:
        if probe_path is not None:
            probe_path.unlink(missing_ok=True)
    return resolved


def candidate_rank(items: dict[str, dict], fold: int) -> list[str]:
    """Rank candidates only by independent mIoU, with name as a deterministic exact-tie breaker."""
    for name, fold_metrics in items.items():
        if fold not in fold_metrics or "miou" not in fold_metrics[fold]:
            raise ValueError(f"Candidate {name!r} has no mIoU for Fold{fold}")
    return sorted(items, key=lambda name: (-float(items[name][fold]["miou"]), name))


def aggregate_twofold_metrics(metrics_by_fold: dict[int, dict]) -> dict:
    if set(metrics_by_fold) != {0, 1}:
        raise ValueError("Two-fold aggregation requires exactly Fold0 and Fold1")

    def summary(values: list[float]) -> dict:
        return {
            "values": {"fold0": values[0], "fold1": values[1]},
            "mean": statistics.fmean(values),
            "population_std": statistics.pstdev(values),
        }

    result = {
        "miou": summary([float(metrics_by_fold[fold]["miou"]) for fold in (0, 1)]),
        "pixel_accuracy": summary(
            [float(metrics_by_fold[fold]["pixel_accuracy"]) for fold in (0, 1)]
        ),
        "per_class_iou": {},
    }
    for class_id in range(1, 9):
        name = OFFICIAL_NAMES[class_id]
        result["per_class_iou"][name] = summary(
            [float(metrics_by_fold[fold]["per_class_iou"][name]) for fold in (0, 1)]
        )
    return result


def resolved_training_config(search: dict, candidate_name: str, fold: int, stage: str) -> dict:
    if stage not in {"screen", "final"}:
        raise ValueError(f"Unsupported stage: {stage}")
    candidate = deepcopy(search["candidates"][candidate_name])
    augmentation = candidate.pop("augmentation")
    config = deepcopy(search["common"])
    config.update(deepcopy(search[stage]))
    config.update(
        {
            "model": search["pretrained_model"],
            "data": str(CODE_ROOT / "data_views" / "twofold" / f"fold{fold}" / "data.yaml"),
            "project": search["project"],
            "name": f"twofold_{stage}_{candidate_name}_fold{fold}",
            **{key: value for key, value in augmentation.items() if key != "rotate90_p"},
            "experiment": {
                "loss": candidate["loss"],
                "augmentation": {"rotate90_p": augmentation["rotate90_p"]},
                "sampling": candidate["sampling"],
            },
        }
    )
    forbidden = [key for key in ("resume", "weights", "pretrained_ckpt") if config.get(key) not in (None, False)]
    if forbidden:
        raise ValueError(f"Fresh-start workflow forbids resume-like options: {forbidden}")
    if config.get("exist_ok") is not False:
        raise ValueError("Fresh-start workflow requires exist_ok: false")
    if config["model"] != search["pretrained_model"]:
        raise RuntimeError("Resolved model is not the configured original pretrained checkpoint")
    return config


def verify_best_epoch(train_output: Path) -> dict:
    metrics_path = train_output / "best_metrics.json"
    csv_path = train_output / "epoch_metrics.csv"
    if not metrics_path.is_file() or not csv_path.is_file():
        raise FileNotFoundError(f"Missing best-epoch audit files in {train_output}")
    best = json.loads(metrics_path.read_text(encoding="utf-8"))
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"No epoch metrics in {csv_path}")
    maximum = max(float(row["miou"]) for row in rows)
    selected_rows = [row for row in rows if int(row["epoch"]) == int(best["best_epoch"])]
    if len(selected_rows) != 1 or abs(float(selected_rows[0]["miou"]) - maximum) > 1e-6:
        raise RuntimeError(f"best.pt epoch does not match maximum recorded mIoU in {train_output}")
    return {"best_epoch": int(best["best_epoch"]), "trainer_best_miou": float(best["best_miou"])}


def train_and_evaluate(
    search: dict,
    candidate_name: str,
    fold: int,
    stage: str,
    overwrite: bool,
) -> dict:
    config = resolved_training_config(search, candidate_name, fold, stage)
    config_path = SEARCH_OUTPUT / "resolved_configs" / f"{config['name']}.yaml"
    write_yaml(config_path, config)
    expected_config_sha = resolved_config_sha256(config)
    train_output = Path(config["project"]) / config["name"]
    best_checkpoint = train_output / "weights" / "best.pt"
    run_manifest_path = train_output / "twofold_run_manifest.json"
    val_output = CODE_ROOT / "outputs" / "val" / config["name"]
    metrics_path = val_output / "metrics.json"
    evaluation = search["evaluation"]
    batch = evaluation["screen_batch"] if stage == "screen" else evaluation["final_batch"]

    if best_checkpoint.is_file() and metrics_path.is_file() and not overwrite:
        if not run_manifest_path.is_file():
            raise RuntimeError(f"Completed-looking output has no configuration manifest: {train_output}")
        manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
        existing_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        if manifest.get("resolved_config_sha256") != expected_config_sha:
            raise RuntimeError(f"Resolved configuration changed for completed experiment: {config['name']}")
        if existing_metrics.get("resolved_config_sha256") != expected_config_sha:
            raise RuntimeError(f"Independent metrics are not bound to the current config: {config['name']}")
        print(f"Reusing completed experiment: {config['name']}")
    else:
        if (train_output.exists() or val_output.exists()) and not overwrite:
            raise FileExistsError(
                f"Partial output exists for {config['name']}. Inspect it or use --overwrite-existing explicitly."
            )
        command = [sys.executable, "train/train_yolo26l_sem.py", "--config", str(config_path)]
        if overwrite:
            command.append("--overwrite")
        run(command)
        if not best_checkpoint.is_file():
            raise FileNotFoundError(best_checkpoint)
        command = [
            sys.executable,
            "train/evaluate_val.py",
            "--model",
            str(best_checkpoint),
            "--output",
            str(val_output),
            "--batch",
            str(batch),
            "--worst-count",
            str(evaluation["worst_count"]),
            "--fold",
            str(fold),
        ]
        if stage == "screen":
            command.append("--no-visuals")
        run(command)

    audit = verify_best_epoch(train_output)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if int(metrics.get("validation_fold", -1)) != fold:
        raise RuntimeError(f"Validation fold mismatch for {config['name']}")
    if int(metrics.get("evaluation_batch", -1)) != int(batch):
        raise RuntimeError(f"Evaluation batch mismatch for {config['name']}")
    metrics["resolved_config_sha256"] = expected_config_sha
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    manifest = {
        "candidate": candidate_name,
        "fold": fold,
        "stage": stage,
        "pretrained_model": search["pretrained_model"],
        "resolved_config_sha256": expected_config_sha,
        "evaluation_batch": batch,
    }
    run_manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    backup_experiment(train_output, val_output)
    return {"metrics": metrics, "audit": audit, "train_output": str(train_output), "val_output": str(val_output)}


def screen(search: dict, overwrite: bool) -> dict:
    started = time.monotonic()
    results: dict[str, dict[int, dict]] = {}
    for candidate_name in search["candidates"]:
        results[candidate_name] = {
            0: train_and_evaluate(search, candidate_name, 0, "screen", overwrite)
        }

    top_two = candidate_rank(
        {name: {0: result[0]["metrics"]} for name, result in results.items()}, 0
    )[:2]
    for candidate_name in top_two:
        results[candidate_name][1] = train_and_evaluate(
            search, candidate_name, 1, "screen", overwrite
        )

    comparisons = []
    for candidate_name in top_two:
        metrics_by_fold = {fold: results[candidate_name][fold]["metrics"] for fold in (0, 1)}
        aggregate = aggregate_twofold_metrics(metrics_by_fold)
        comparisons.append(
            {
                "candidate": candidate_name,
                "fold0_miou": metrics_by_fold[0]["miou"],
                "fold1_miou": metrics_by_fold[1]["miou"],
                "mean_miou": aggregate["miou"]["mean"],
                "population_std_miou": aggregate["miou"]["population_std"],
            }
        )
    comparisons.sort(key=lambda item: (-float(item["mean_miou"]), item["candidate"]))
    selected = comparisons[0]["candidate"]
    payload = {
        "status": "COMPLETE",
        "selection_metric": "arithmetic mean of independent Fold0 and Fold1 mIoU",
        "score_note": (
            "This is a two-fold model-selection score because Fold0 and Fold1 both participate in parameter selection; "
            "it is not an untouched test-set estimate."
        ),
        "search_config_sha256": config_sha256(),
        "fold0_ranking": candidate_rank(
            {name: {0: result[0]["metrics"]} for name, result in results.items()}, 0
        ),
        "fold1_candidates": top_two,
        "comparisons": comparisons,
        "selected_candidate": selected,
        "fold0_results": {
            name: {
                "miou": result[0]["metrics"]["miou"],
                "best_epoch": result[0]["audit"]["best_epoch"],
                "per_class_iou": result[0]["metrics"]["per_class_iou"],
            }
            for name, result in results.items()
        },
        "fold1_results": {
            name: {
                "miou": results[name][1]["metrics"]["miou"],
                "best_epoch": results[name][1]["audit"]["best_epoch"],
                "per_class_iou": results[name][1]["metrics"]["per_class_iou"],
            }
            for name in top_two
        },
        "elapsed_seconds": time.monotonic() - started,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    SEARCH_OUTPUT.mkdir(parents=True, exist_ok=True)
    (SEARCH_OUTPUT / "screen_report.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return payload


def final(search: dict, overwrite: bool) -> dict:
    report_path = SEARCH_OUTPUT / "screen_report.json"
    if not report_path.is_file():
        raise FileNotFoundError("Run --screen successfully before --final")
    screen_report = json.loads(report_path.read_text(encoding="utf-8"))
    if screen_report.get("status") != "COMPLETE":
        raise RuntimeError("Screen report is not complete")
    if screen_report.get("search_config_sha256") != config_sha256():
        raise RuntimeError("Search configuration changed after screening; refusing to reuse a stale selection")
    selected = screen_report["selected_candidate"]
    if selected not in search["candidates"]:
        raise RuntimeError(f"Selected candidate is missing from current config: {selected}")

    started = time.monotonic()
    runs = {
        fold: train_and_evaluate(search, selected, fold, "final", overwrite)
        for fold in (0, 1)
    }
    metrics_by_fold = {fold: runs[fold]["metrics"] for fold in (0, 1)}
    aggregate = aggregate_twofold_metrics(metrics_by_fold)
    payload = {
        "status": "COMPLETE",
        "selected_candidate": selected,
        "selection_metric": "mIoU only",
        "cv_miou_formula": "(Fold0 mIoU + Fold1 mIoU) / 2",
        "score_note": screen_report["score_note"],
        "folds": {
            f"fold{fold}": {
                "miou": metrics_by_fold[fold]["miou"],
                "pixel_accuracy": metrics_by_fold[fold]["pixel_accuracy"],
                "per_class_iou": metrics_by_fold[fold]["per_class_iou"],
                "best_epoch": runs[fold]["audit"]["best_epoch"],
                "checkpoint": str(Path(runs[fold]["train_output"]) / "weights" / "best.pt"),
            }
            for fold in (0, 1)
        },
        "aggregate": aggregate,
        "elapsed_seconds": time.monotonic() - started,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (SEARCH_OUTPUT / "twofold_final_report.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run staged Fold0/Fold1 YOLO26 semantic model selection")
    phase = parser.add_mutually_exclusive_group(required=True)
    phase.add_argument("--screen", action="store_true")
    phase.add_argument("--final", action="store_true")
    parser.add_argument("--overwrite-existing", action="store_true")
    args = parser.parse_args()

    search = yaml.safe_load(SEARCH_CONFIG.read_text(encoding="utf-8"))
    if search.get("folds") != [0, 1]:
        raise ValueError("This workflow requires folds: [0, 1]")
    if len(search.get("candidates", {})) != 3:
        raise ValueError("Expected exactly three screening candidates")
    if not Path(search["pretrained_model"]).is_file():
        raise FileNotFoundError(search["pretrained_model"])
    verify_backup_target(BACKUP_ROOT.parent)
    run([sys.executable, "scripts/prepare_twofold_views.py"])
    SEARCH_OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.screen:
        screen(search, args.overwrite_existing)
    else:
        final(search, args.overwrite_existing)


if __name__ == "__main__":
    main()
