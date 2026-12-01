from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from prepare_config import build_runtime_config, write_runtime_config


def make_bundle(tmp_path: Path) -> tuple[Path, Path]:
    bundle = tmp_path / "bundle"
    (bundle / "project" / "configs").mkdir(parents=True)
    (bundle / "weights").mkdir()
    (bundle / "splits").mkdir()
    data = tmp_path / "data"
    for relative in ("train/images", "train/masks", "trainadd"):
        (data / relative).mkdir(parents=True)
    for name in ("train.txt", "val.txt", "trainadd.txt"):
        (bundle / "splits" / name).write_text("0001.png\n", encoding="utf-8")
    (bundle / "weights" / "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth").write_bytes(b"weight")
    template = {
        "project_root": "/old/project",
        "data": {
            "images_dir": "/old/images",
            "masks_dir": "/old/masks",
            "hard_images_dir": "/old/hard",
            "train_list": "/old/train.txt",
            "val_list": "/old/val.txt",
            "hard_list": "/old/trainadd.txt",
        },
        "model": {"backbone_weights": "/old/model.pth"},
        "training": {"output_dir": "/old/outputs", "physical_batch_size": 3},
        "loss": {"semantic_class_weights": [1.0, 1.5]},
    }
    (bundle / "project" / "configs" / "baseline_v1.yaml").write_text(
        yaml.safe_dump(template), encoding="utf-8"
    )
    return bundle, data


def test_relocates_paths_without_changing_training_settings(tmp_path: Path) -> None:
    bundle, data = make_bundle(tmp_path)
    config = build_runtime_config(bundle, data)
    assert config["project_root"] == str((bundle / "project").resolve())
    assert config["data"]["images_dir"] == str((data / "train" / "images").resolve())
    assert config["data"]["hard_list"] == str((bundle / "splits" / "trainadd.txt").resolve())
    assert config["model"]["backbone_weights"] == str(
        (bundle / "weights" / "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth").resolve()
    )
    assert config["training"]["physical_batch_size"] == 3
    assert config["loss"]["semantic_class_weights"] == [1.0, 1.5]


def test_missing_external_data_has_clear_error(tmp_path: Path) -> None:
    bundle, data = make_bundle(tmp_path)
    (data / "train" / "masks").rmdir()
    with pytest.raises(FileNotFoundError, match="masks"):
        build_runtime_config(bundle, data)


def test_existing_runtime_config_cannot_silently_change(tmp_path: Path) -> None:
    bundle, data = make_bundle(tmp_path)
    config = build_runtime_config(bundle, data)
    path = write_runtime_config(bundle, config)
    assert write_runtime_config(bundle, config) == path
    changed = {**config, "seed": 99}
    with pytest.raises(RuntimeError, match="already exists with different content"):
        write_runtime_config(bundle, changed)
