from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
V2_EPOCH40 = (
    "/root/autodl-tmp/aic/code3/baseline_v1/barren_weight_v2/outputs/"
    "dinov3_vitl16_m2f_barren_weight_v2/checkpoints/best.pth"
)


def test_formal_and_smoke_use_the_same_v2_epoch40_initialization() -> None:
    launch = (ROOT / "scripts" / "launch_formal.sh").read_text(encoding="utf-8")
    smoke = (ROOT / "scripts" / "smoke_v2.py").read_text(encoding="utf-8")

    assert f"checkpoint={V2_EPOCH40}" in launch
    assert "--end-epoch 50" in launch
    assert V2_EPOCH40 in smoke
    assert '"--init-checkpoint"' in smoke
    assert "build_training_runtime(config, train_limit=8)" in smoke


def test_v3_paths_are_isolated_from_v2_outputs() -> None:
    config = (ROOT / "configs" / "baseline_v1.yaml").read_text(encoding="utf-8")
    assert "project_root: /root/autodl-tmp/aic/code3/baseline_v1/barren_small_aug_v3" in config
    assert (
        "output_dir: /root/autodl-tmp/aic/code3/baseline_v1/barren_small_aug_v3/"
        "outputs/dinov3_vitl16_m2f_barren_small_aug_v3"
    ) in config


def test_shell_scripts_are_exported_with_linux_line_endings() -> None:
    attributes = (ROOT / ".gitattributes").read_text(encoding="utf-8")
    assert "*.sh text eol=lf" in attributes.splitlines()
