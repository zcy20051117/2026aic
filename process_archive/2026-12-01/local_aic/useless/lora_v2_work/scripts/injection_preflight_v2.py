#!/usr/bin/env python3
"""CPU-only real SAM3 LoRA v2 injection and optimizer-identity preflight."""

from __future__ import annotations

import csv
import json
import os
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path("/root/autodl-tmp/aic/code2/lora_v2")
SAM3_SOURCE = Path("/root/autodl-tmp/aic/code2/models/sam3-main")
CHECKPOINT = Path("/root/autodl-tmp/aic/code2/models/sam3_justin331_main/sam3.pt")
OUTPUT_DIR = PROJECT_ROOT / "outputs/sam3_lora_v2/preflight"
MAP_PATH = OUTPUT_DIR / "non_backbone_module_map.csv"
COVERAGE_PATH = OUTPUT_DIR / "lora_coverage.csv"
CENSUS_JSON_PATH = OUTPUT_DIR / "trainable_parameter_census.json"
CENSUS_MD_PATH = OUTPUT_DIR / "TRAINABLE_PARAMETER_CENSUS.md"
STATUS_PATH = OUTPUT_DIR / "injection_v2_status.json"


def evaluate_completion_gates(
    census: dict[str, Any],
    *,
    vision_target_count: int,
    optimizer_identity_passed: bool,
) -> dict[str, Any]:
    """Evaluate every condition required for a complete preflight status."""

    from sam3_lora_v2.constants import REQUIRED_GROUPS

    adapter_params = int(census["linear_lora_params"]) + int(census["conv_lora_params"])
    total_trainable = int(census["total_trainable_params"])
    base_trainable = total_trainable - adapter_params
    missing = [
        group
        for group in REQUIRED_GROUPS
        if int(census["group_breakdown"][group]["adapter_targets"]) == 0
    ]
    adapter_trainable_exact = total_trainable == adapter_params
    complete = (
        not missing
        and base_trainable == 0
        and vision_target_count == 0
        and optimizer_identity_passed
        and adapter_trainable_exact
    )
    return {
        "complete": complete,
        "missing_required_groups": missing,
        "base_trainable_params": base_trainable,
        "vision_backbone_lora_targets": int(vision_target_count),
        "optimizer_identity_passed": bool(optimizer_identity_passed),
        "adapter_trainable_exact": adapter_trainable_exact,
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_coverage(path: Path, metadata: list[dict[str, Any]]) -> None:
    fields = (
        "major_module",
        "full_module_name",
        "module_type",
        "effective_rank",
        "alpha",
        "base_parameter_count",
        "adapter_parameter_count",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(metadata)


def _render_census_markdown(census: dict[str, Any]) -> str:
    lines = [
        "# SAM3 LoRA v2 Trainable Parameter Census",
        "",
        "| Category | Parameters |",
        "|---|---:|",
        f"| Total model | {census['total_model_params']:,} |",
        f"| Vision backbone | {census['vision_backbone_params']:,} |",
        f"| Non-backbone base | {census['non_backbone_base_params']:,} |",
        f"| Frozen | {census['frozen_params']:,} |",
        f"| Linear LoRA | {census['linear_lora_params']:,} |",
        f"| Conv LoRA | {census['conv_lora_params']:,} |",
        f"| Total trainable | {census['total_trainable_params']:,} |",
        f"| Trainable ratio | {census['trainable_ratio']:.10%} |",
        "",
        "## Group breakdown",
        "",
        "| Group | Targets | Base params | Linear LoRA | Conv LoRA | Adapter params |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for group, values in census["group_breakdown"].items():
        lines.append(
            f"| {group} | {values['adapter_targets']:,} | {values['base_params']:,} | "
            f"{values['linear_lora_params']:,} | {values['conv_lora_params']:,} | "
            f"{values['adapter_params']:,} |"
        )
    return "\n".join(lines) + "\n"


@contextmanager
def _redirect_cuda_factories_to_cpu(torch_module):
    originals = {}
    for name in ("arange", "empty", "full", "ones", "tensor", "zeros"):
        original = getattr(torch_module, name)
        originals[name] = original

        @wraps(original)
        def cpu_factory(*args, __factory=original, **kwargs):
            requested = kwargs.get("device")
            if requested is not None and str(requested).startswith("cuda"):
                kwargs["device"] = "cpu"
            return __factory(*args, **kwargs)

        setattr(torch_module, name, cpu_factory)
    try:
        yield
    finally:
        for name, original in originals.items():
            setattr(torch_module, name, original)


def main() -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    sys.path.insert(0, str(SAM3_SOURCE))
    started_at = datetime.now(timezone.utc).isoformat()
    _write_json(
        STATUS_PATH,
        {
            "phase": "starting",
            "started_at_utc": started_at,
            "cpu_only": True,
            "source": str(SAM3_SOURCE),
            "checkpoint": str(CHECKPOINT),
            "task_3_map": str(MAP_PATH),
        },
    )

    try:
        if not SAM3_SOURCE.is_dir():
            raise FileNotFoundError(SAM3_SOURCE)
        if not CHECKPOINT.is_file():
            raise FileNotFoundError(CHECKPOINT)
        if not MAP_PATH.is_file():
            raise FileNotFoundError(MAP_PATH)

        import torch
        from sam3.model_builder import build_sam3_image_model
        from sam3_lora_v2.injection import (
            freeze_base_parameters,
            inject_seven_module_lora,
            iter_adapter_parameters,
            vision_backbone_lora_target_count,
        )
        from sam3_lora_v2.training import build_adapter_optimizer, parameter_census

        if torch.cuda.is_available():
            raise RuntimeError("CPU-only preflight refused: CUDA is visible")
        with MAP_PATH.open(newline="", encoding="utf-8") as handle:
            scan_rows = list(csv.DictReader(handle))

        with _redirect_cuda_factories_to_cpu(torch):
            model = build_sam3_image_model(
                device="cpu",
                checkpoint_path=str(CHECKPOINT),
                load_from_HF=False,
                enable_segmentation=True,
                enable_inst_interactivity=False,
            )
        non_cpu = [name for name, parameter in model.named_parameters() if parameter.device.type != "cpu"]
        if non_cpu:
            raise RuntimeError(f"Non-CPU parameters found: {non_cpu[:5]}")

        metadata = inject_seven_module_lora(model, scan_rows)
        freeze_base_parameters(model)
        optimizer = build_adapter_optimizer(model)
        adapter_ids = {id(parameter) for parameter in iter_adapter_parameters(model)}
        optimizer_ids = {
            id(parameter)
            for group in optimizer.param_groups
            for parameter in group["params"]
        }
        optimizer_identity_passed = optimizer_ids == adapter_ids
        census = parameter_census(model)
        vision_targets = vision_backbone_lora_target_count(model)
        gates = evaluate_completion_gates(
            census,
            vision_target_count=vision_targets,
            optimizer_identity_passed=optimizer_identity_passed,
        )

        _write_coverage(COVERAGE_PATH, metadata)
        _write_json(CENSUS_JSON_PATH, census)
        CENSUS_MD_PATH.write_text(_render_census_markdown(census), encoding="utf-8")
        status = {
            "phase": "complete" if gates["complete"] else "failed",
            "started_at_utc": started_at,
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "cpu_only": True,
            "source": str(SAM3_SOURCE),
            "checkpoint": str(CHECKPOINT),
            "task_3_map": str(MAP_PATH),
            "outputs": {
                "coverage_csv": str(COVERAGE_PATH),
                "census_json": str(CENSUS_JSON_PATH),
                "census_markdown": str(CENSUS_MD_PATH),
                "status_json": str(STATUS_PATH),
            },
            "injected_target_count": len(metadata),
            "gates": gates,
        }
        _write_json(STATUS_PATH, status)
        if not gates["complete"]:
            raise RuntimeError(f"Injection preflight gates failed: {gates}")
    except Exception as error:
        failed_status = {
            "phase": "failed",
            "started_at_utc": started_at,
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "cpu_only": True,
            "source": str(SAM3_SOURCE),
            "checkpoint": str(CHECKPOINT),
            "task_3_map": str(MAP_PATH),
            "reason": f"{type(error).__name__}: {error}",
        }
        _write_json(STATUS_PATH, failed_status)
        raise

    print(json.dumps(status, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

