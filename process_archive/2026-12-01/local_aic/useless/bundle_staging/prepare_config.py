from __future__ import annotations

import argparse
import os
from pathlib import Path

import yaml


WEIGHT_NAME = "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"
OUTPUT_NAME = "dinov3_vitl16_m2f_barren_clean_hard_v4"


def _required_path(path: Path, *, directory: bool) -> Path:
    if not (path.is_dir() if directory else path.is_file()):
        kind = "directory" if directory else "file"
        raise FileNotFoundError(f"Missing required {kind}: {path}")
    return path.resolve(strict=True)


def build_runtime_config(bundle_root: Path, data_root: Path) -> dict[str, object]:
    bundle = Path(bundle_root).resolve(strict=True)
    project = _required_path(bundle / "project", directory=True)
    template_path = _required_path(project / "configs" / "baseline_v1.yaml", directory=False)
    template = yaml.safe_load(template_path.read_text(encoding="utf-8"))
    if not isinstance(template, dict):
        raise ValueError(f"Invalid YAML configuration: {template_path}")

    data = template["data"]
    model = template["model"]
    training = template["training"]
    if not all(isinstance(section, dict) for section in (data, model, training)):
        raise ValueError("Configuration data/model/training sections must be mappings")

    root = Path(data_root).resolve(strict=True)
    template["project_root"] = str(project)
    data["images_dir"] = str(_required_path(root / "train" / "images", directory=True))
    data["masks_dir"] = str(_required_path(root / "train" / "masks", directory=True))
    data["hard_images_dir"] = str(_required_path(root / "trainadd", directory=True))
    for key, name in (
        ("train_list", "train.txt"),
        ("val_list", "val.txt"),
        ("hard_list", "trainadd.txt"),
    ):
        data[key] = str(_required_path(bundle / "splits" / name, directory=False))
    model["backbone_weights"] = str(_required_path(bundle / "weights" / WEIGHT_NAME, directory=False))
    training["output_dir"] = str(project / "outputs" / OUTPUT_NAME)
    return template


def write_runtime_config(bundle_root: Path, config: dict[str, object]) -> Path:
    target = Path(bundle_root).resolve(strict=True) / "project" / "configs" / "portable_runtime.yaml"
    if target.exists():
        existing = yaml.safe_load(target.read_text(encoding="utf-8"))
        if existing != config:
            raise RuntimeError(
                f"Runtime config already exists with different content: {target}. "
                "Keep the original for checkpoint compatibility; use a fresh bundle for a different data root."
            )
    else:
        target.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Relocate the V4 config inside this deployment bundle")
    parser.add_argument("--bundle-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--data-root", type=Path, default=Path(os.environ.get("AIC_DATA_ROOT", "/root/autodl-tmp/aic")))
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    config = build_runtime_config(args.bundle_root, args.data_root)
    if args.check_only:
        print("Preflight paths OK; runtime config not written")
    else:
        print(write_runtime_config(args.bundle_root, config))


if __name__ == "__main__":
    main()
