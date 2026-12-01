from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml
from tqdm.auto import tqdm

from aic_dino_m2f.config import config_sha256, load_and_validate_config
from aic_dino_m2f.data.dataset import validate_split_lists
from aic_dino_m2f.engine.manifest import assert_project_path, sha256_file


def main() -> None:
    parser = argparse.ArgumentParser(description="CPU-only immutable-input preflight")
    parser.add_argument("--config", type=Path, default=Path("configs/baseline_v1.yaml"))
    args = parser.parse_args()
    config = load_and_validate_config(args.config)
    project = Path(config["project_root"]).resolve(strict=True)
    data = config["data"]
    counts = validate_split_lists(
        Path(data["train_list"]), Path(data["val_list"]), Path(data["images_dir"]),
        Path(data["masks_dir"]), expected_total=int(data["train_count"]) + int(data["val_count"]),
    )
    if counts != {"train": 5597, "val": 1399, "total": 6996}:
        raise RuntimeError(f"Frozen split count mismatch: {counts}")
    manifest = json.loads((project / "artifacts/input_manifest.json").read_text(encoding="utf-8"))
    checks = {
        "train_sha256": (Path(data["train_list"]), manifest["split"]["train_sha256"]),
        "val_sha256": (Path(data["val_list"]), manifest["split"]["val_sha256"]),
        "backbone_sha256": (Path(config["model"]["backbone_weights"]), manifest["backbone_files"][0]["sha256"]),
    }
    hashes = {}
    for name, (path, expected) in tqdm(checks.items(), desc="verify immutable hashes", dynamic_ncols=True):
        actual = sha256_file(path)
        if actual != expected:
            raise RuntimeError(f"Immutable hash mismatch for {name}: {actual} != {expected}")
        hashes[name] = actual
    assert_project_path(Path(config["training"]["output_dir"]), project)
    resolved = project / "artifacts/resolved_config.yaml"
    resolved.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    report = {
        "status": "cpu_preflight_passed",
        "counts": counts,
        "hashes": hashes,
        "config_sha256": config_sha256(config),
        "cuda_available": torch.cuda.is_available(),
        "resolved_config": str(resolved),
    }
    (project / "artifacts/preflight_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
