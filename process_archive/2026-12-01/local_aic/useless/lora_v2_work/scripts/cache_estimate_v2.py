"""Measure the exact frozen vision-trunk output schema and projected cache size."""

import json
import os

import torch

from sam3_lora_v2.official_adapter import collate_aic_semantic_samples, move_aic_batch_to_device
from sam3_lora_v2.runtime import OUTPUT, build_v2_model, load_sample, split_names


def tensor_rows(value, path="output"):
    if isinstance(value, torch.Tensor):
        return [{
            "path": path,
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "bytes": value.numel() * value.element_size(),
        }]
    if isinstance(value, dict):
        rows = []
        for key, child in value.items():
            rows.extend(tensor_rows(child, f"{path}.{key}"))
        return rows
    if isinstance(value, (list, tuple)):
        rows = []
        for index, child in enumerate(value):
            rows.extend(tensor_rows(child, f"{path}[{index}]"))
        return rows
    return [{"path": path, "python_type": type(value).__name__, "bytes": 0}]


def main():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    output_path = OUTPUT / "preflight/feature_cache_estimate.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps({"phase": "starting"}, indent=2), encoding="utf8")
    model, _metadata, _runtime = build_v2_model("cuda")
    model.eval()
    captured = []
    trunk = model.backbone.vision_backbone.trunk
    hook = trunk.register_forward_hook(lambda _module, _inputs, output: captured.append(output))
    name = split_names("train")[0]
    batch = move_aic_batch_to_device(collate_aic_semantic_samples([load_sample(name)]), "cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        model(batch["aic"])
    hook.remove()
    if len(captured) != 1:
        raise RuntimeError(f"expected one trunk output, captured {len(captured)}")
    rows = tensor_rows(captured[0])
    per_image_bytes = sum(row["bytes"] for row in rows)
    report = {
        "phase": "complete",
        "gate_passed": per_image_bytes > 0,
        "sample": name,
        "tensor_schema": rows,
        "per_image_bytes": per_image_bytes,
        "train_5597_bytes": per_image_bytes * 5597,
        "val_1399_bytes": per_image_bytes * 1399,
        "total_6996_bytes": per_image_bytes * 6996,
        "storage_dtype_allowed": all(row.get("dtype") in {"torch.bfloat16", "torch.float16"} for row in rows if "dtype" in row),
    }
    output_path.write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
