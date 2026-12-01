from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import yaml

from common.paths import CODE_ROOT


LADDER_CONFIG = CODE_ROOT / "configs" / "improvement_ladder.yaml"
LADDER_OUTPUT = CODE_ROOT / "outputs" / "improvement_ladder"


def deep_update(base: dict, updates: dict) -> dict:
    result = deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_update(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def augmentation_overrides(ladder: dict, enabled: bool) -> tuple[dict, dict]:
    keys = ("hsv_h", "hsv_s", "hsv_v", "translate", "scale", "flipud", "fliplr")
    trainer_values = {key: float(ladder["augmentation"][key]) if enabled else 0.0 for key in keys}
    experiment_values = {"rotate90_p": float(ladder["augmentation"]["rotate90_p"]) if enabled else 0.0}
    return trainer_values, experiment_values


def resolved_screen_config(ladder: dict, variant_name: str, variant: dict, sampling: bool = False) -> dict:
    trainer_augmentation, custom_augmentation = augmentation_overrides(ladder, bool(variant["augmentation"]))
    config = deep_update(ladder["common"], ladder["screen"] | {"variants": None})
    config.pop("variants", None)
    config.update(
        {
            "model": ladder["baseline_checkpoint"],
            "data": ladder["data"],
            "project": ladder["project"],
            "name": f"improvement_screen_{variant_name}",
            **trainer_augmentation,
            "experiment": {
                "loss": deepcopy(ladder["losses"][variant["loss"]]),
                "augmentation": custom_augmentation,
                "sampling": deepcopy(ladder["sampling"]) if sampling else {"enabled": False},
            },
        }
    )
    return config


def resolved_final_config(ladder: dict, selected_screen: dict, selected_name: str) -> dict:
    config = deepcopy(selected_screen)
    config.update(deepcopy(ladder["final"]))
    config["model"] = ladder["pretrained_model"]
    config["name"] = f"improvement_final_{selected_name}"
    config["exist_ok"] = False
    return config


def write_yaml(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def run(command: list[str]) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=CODE_ROOT, check=True)


def train_and_evaluate(
    config_path: Path,
    config: dict,
    ladder: dict,
    overwrite: bool,
    visuals: bool,
    evaluation_batch: int,
) -> dict:
    train_output = Path(config["project"]) / config["name"]
    best = train_output / "weights" / "best.pt"
    val_output = CODE_ROOT / "outputs" / "val" / config["name"]
    metrics_path = val_output / "metrics.json"
    if best.exists() and metrics_path.exists() and not overwrite:
        print(f"Reusing completed experiment: {config['name']}")
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    if train_output.exists() and not overwrite:
        raise FileExistsError(
            f"Partial output exists at {train_output}. Inspect it, resume manually, or rerun with --overwrite-existing."
        )

    train_command = [sys.executable, "train/train_yolo26l_sem.py", "--config", str(config_path)]
    if overwrite:
        train_command.append("--overwrite")
    run(train_command)
    if not best.exists():
        raise FileNotFoundError(f"Training completed without best checkpoint: {best}")

    evaluation = ladder["evaluation"]
    evaluate_command = [
        sys.executable,
        "train/evaluate_val.py",
        "--model",
        str(best),
        "--output",
        str(val_output),
        "--batch",
        str(evaluation_batch),
        "--worst-count",
        str(evaluation["worst_count"]),
    ]
    if not visuals:
        evaluate_command.append("--no-visuals")
    run(evaluate_command)
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def evaluate_baseline(ladder: dict, overwrite: bool) -> dict:
    output = CODE_ROOT / "outputs" / "val" / "baseline_diagnostics_v2"
    metrics_path = output / "metrics.json"
    if metrics_path.exists() and not overwrite:
        print("Reusing baseline diagnostics")
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    evaluation = ladder["evaluation"]
    run(
        [
            sys.executable,
            "train/evaluate_val.py",
            "--model",
            ladder["baseline_checkpoint"],
            "--output",
            str(output),
            "--batch",
            str(evaluation["diagnostic_batch"]),
            "--worst-count",
            str(evaluation["worst_count"]),
        ]
    )
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def candidate_report(name: str, metrics: dict, control: dict, selection: dict) -> dict:
    high_drops = {
        class_name: control["per_class_iou"][class_name] - metrics["per_class_iou"][class_name]
        for class_name in selection["high_classes"]
    }
    report = {
        "name": name,
        "miou": metrics["miou"],
        "miou_gain_vs_e0": metrics["miou"] - control["miou"],
        "barren_iou": metrics["per_class_iou"]["Barren"],
        "barren_iou_gain_vs_e0": metrics["per_class_iou"]["Barren"]
        - control["per_class_iou"]["Barren"],
        "barren_precision": metrics["per_class_precision"]["Barren"],
        "high_class_drops_vs_e0": high_drops,
    }
    report["passes"] = bool(
        report["miou_gain_vs_e0"] >= selection["min_miou_gain"]
        and report["barren_iou_gain_vs_e0"] >= selection["min_barren_iou_gain"]
        and max(high_drops.values()) <= selection["max_high_class_drop"]
        and report["barren_precision"] >= selection["min_barren_precision"]
    )
    return report


def choose_loss_winner(metrics_by_name: dict) -> str:
    """Choose the better region loss before adding rare-class sampling."""
    return max(
        ("e2_dice", "e3_lovasz"),
        key=lambda name: (
            metrics_by_name[name]["miou"],
            metrics_by_name[name]["per_class_iou"]["Barren"],
        ),
    )


def write_outcome(final_metrics: dict) -> dict:
    miou = final_metrics["miou"]
    if miou >= 0.85:
        action = "TARGET_REACHED_CONFIRM_WITH_SECOND_SEED"
    elif miou >= 0.845:
        action = "LOW_LR_FINETUNE_15_TO_20_EPOCHS"
    elif miou >= 0.835:
        action = "ADJUST_SAMPLING_FROM_BARREN_PRECISION_RECALL"
    else:
        action = "STOP_AND_REVIEW_ABLATIONS"
    payload = {"miou": miou, "recommended_next_action": action}
    (LADDER_OUTPUT / "final_outcome.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the bounded YOLO26 semantic improvement ladder")
    parser.add_argument("--diagnostics-only", action="store_true")
    parser.add_argument("--run-final", action="store_true", help="Run the selected 100-epoch final configuration")
    parser.add_argument("--force-final", action="store_true", help="Allow final training even if no candidate passes gates")
    parser.add_argument("--overwrite-existing", action="store_true")
    args = parser.parse_args()

    started = time.monotonic()
    ladder = yaml.safe_load(LADDER_CONFIG.read_text(encoding="utf-8"))
    for required in (Path(ladder["baseline_checkpoint"]), Path(ladder["pretrained_model"]), Path(ladder["data"])):
        if not required.exists():
            raise FileNotFoundError(required)
    LADDER_OUTPUT.mkdir(parents=True, exist_ok=True)
    generated = LADDER_OUTPUT / "resolved_configs"

    baseline = evaluate_baseline(ladder, args.overwrite_existing)
    if args.diagnostics_only:
        print(json.dumps({"status": "DIAGNOSTICS_COMPLETE", "miou": baseline["miou"]}, indent=2))
        return

    metrics_by_name = {}
    configs_by_name = {}
    for variant_name, variant in ladder["screen"]["variants"].items():
        config = resolved_screen_config(ladder, variant_name, variant)
        config_path = generated / f"{variant_name}.yaml"
        write_yaml(config_path, config)
        metrics_by_name[variant_name] = train_and_evaluate(
            config_path,
            config,
            ladder,
            args.overwrite_existing,
            visuals=False,
            evaluation_batch=ladder["evaluation"]["screen_batch"],
        )
        configs_by_name[variant_name] = config

    loss_winner = choose_loss_winner(metrics_by_name)
    e4_variant = deepcopy(ladder["screen"]["variants"][loss_winner])
    e4_name = f"e4_sampler_{e4_variant['loss']}"
    e4_config = resolved_screen_config(ladder, e4_name, e4_variant, sampling=True)
    e4_path = generated / f"{e4_name}.yaml"
    write_yaml(e4_path, e4_config)
    metrics_by_name[e4_name] = train_and_evaluate(
        e4_path,
        e4_config,
        ladder,
        args.overwrite_existing,
        visuals=False,
        evaluation_batch=ladder["evaluation"]["screen_batch"],
    )
    configs_by_name[e4_name] = e4_config

    control = metrics_by_name["e0_control"]
    reports = [
        candidate_report(name, metrics_by_name[name], control, ladder["selection"])
        for name in configs_by_name
        if name != "e0_control"
    ]
    passing = [report for report in reports if report["passes"]]
    pool = passing if passing else reports
    selected = max(pool, key=lambda report: (report["miou"], report["barren_iou"]))
    selection_payload = {
        "status": "PASS" if passing else "NO_QUALIFYING_CANDIDATE",
        "baseline_miou": baseline["miou"],
        "control_miou": control["miou"],
        "loss_winner_before_sampling": loss_winner,
        "selected": selected,
        "candidates": reports,
        "elapsed_seconds": time.monotonic() - started,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (LADDER_OUTPUT / "selection_report.json").write_text(
        json.dumps(selection_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(selection_payload, indent=2, ensure_ascii=False))

    if not passing and not args.force_final:
        print("No candidate passed all gates; final training was intentionally not started.")
        return

    final_config = resolved_final_config(ladder, configs_by_name[selected["name"]], selected["name"])
    final_path = generated / "final_selected.yaml"
    write_yaml(final_path, final_config)
    print(f"Resolved final configuration: {final_path}")
    if not args.run_final:
        print("Screening complete. Re-run with --run-final to start the selected full training.")
        return

    final_metrics = train_and_evaluate(
        final_path,
        final_config,
        ladder,
        args.overwrite_existing,
        visuals=True,
        evaluation_batch=ladder["evaluation"]["final_batch"],
    )
    print(json.dumps(write_outcome(final_metrics), indent=2))


if __name__ == "__main__":
    main()
