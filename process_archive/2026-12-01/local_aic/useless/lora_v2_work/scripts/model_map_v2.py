#!/usr/bin/env python3
"""Build the V2 SAM3 non-backbone LoRA map without touching a GPU."""

from __future__ import annotations

import json
import os
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path


PROJECT_ROOT = Path("/root/autodl-tmp/aic/code2/lora_v2")
SAM3_SOURCE = Path("/root/autodl-tmp/aic/code2/models/sam3-main")
CHECKPOINT = Path("/root/autodl-tmp/aic/code2/models/sam3_justin331_main/sam3.pt")
OUTPUT_DIR = PROJECT_ROOT / "outputs/sam3_lora_v2/preflight"
CSV_PATH = OUTPUT_DIR / "non_backbone_module_map.csv"
SUMMARY_PATH = OUTPUT_DIR / "non_backbone_group_summary.json"
STATUS_PATH = OUTPUT_DIR / "model_map_v2_status.json"


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


@contextmanager
def _redirect_cuda_factories_to_cpu(torch_module):
    """Work around SAM3 constructor caches that request CUDA explicitly."""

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

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(timezone.utc).isoformat()
    _write_json(
        STATUS_PATH,
        {
            "phase": "starting",
            "started_at_utc": started_at,
            "cpu_only": True,
            "source": str(SAM3_SOURCE),
            "checkpoint": str(CHECKPOINT),
        },
    )

    if not SAM3_SOURCE.is_dir():
        raise FileNotFoundError(SAM3_SOURCE)
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)

    import torch
    from sam3.model_builder import build_sam3_image_model
    from sam3_lora_v2.model_introspection import (
        count_vision_backbone_modules,
        scan_non_backbone,
        summarize_module_map,
        write_module_map_csv,
    )

    if torch.cuda.is_available():
        raise RuntimeError("CPU-only preflight refused: CUDA is visible")

    with _redirect_cuda_factories_to_cpu(torch):
        model = build_sam3_image_model(
            device="cpu",
            checkpoint_path=str(CHECKPOINT),
            load_from_HF=False,
            enable_segmentation=True,
            enable_inst_interactivity=False,
        )

    non_cpu_parameters = [name for name, value in model.named_parameters() if value.device.type != "cpu"]
    if non_cpu_parameters:
        raise RuntimeError(f"Non-CPU parameters found: {non_cpu_parameters[:5]}")

    rows = scan_non_backbone(model)
    backbone_count = count_vision_backbone_modules(model)
    summary = summarize_module_map(rows, vision_backbone_excluded_count=backbone_count)

    # Diagnostics are deliberately persisted before enforcing the hard gate.
    write_module_map_csv(rows, CSV_PATH)
    summary.update(
        {
            "cpu_only": True,
            "source": str(SAM3_SOURCE),
            "checkpoint": str(CHECKPOINT),
            "csv_path": str(CSV_PATH),
        }
    )
    _write_json(SUMMARY_PATH, summary)

    missing = summary["missing_required_groups"]
    if missing:
        failure = {
            "phase": "failed",
            "started_at_utc": started_at,
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "reason": f"required groups have zero eligible candidates: {', '.join(missing)}",
            "group_summary": summary,
        }
        _write_json(STATUS_PATH, failure)
        raise RuntimeError(failure["reason"])

    status = {
        "phase": "complete",
        "started_at_utc": started_at,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "cpu_only": True,
        "gate_passed": True,
        "source": str(SAM3_SOURCE),
        "checkpoint": str(CHECKPOINT),
        "module_map_csv": str(CSV_PATH),
        "group_summary_json": str(SUMMARY_PATH),
        "group_summary": summary,
    }
    _write_json(STATUS_PATH, status)

    print(json.dumps(status, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

