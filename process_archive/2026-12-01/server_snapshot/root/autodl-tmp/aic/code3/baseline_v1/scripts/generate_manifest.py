from __future__ import annotations

import json
from pathlib import Path

from aic_dino_m2f.engine.manifest import assert_project_path, build_input_manifest


PROJECT_ROOT = Path("/root/autodl-tmp/aic/code3/baseline_v1")


def main() -> None:
    output = assert_project_path(PROJECT_ROOT / "artifacts" / "input_manifest.json", PROJECT_ROOT)
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = build_input_manifest(
        model_identity="facebook/dinov3-vitl16-pretrain-lvd1689m",
        backbone_files=[
            Path(
                "/root/autodl-tmp/aic/code3/models/dinov3/"
                "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"
            )
        ],
        train_list=Path("/root/autodl-tmp/aic/splits/v1/train.txt"),
        val_list=Path("/root/autodl-tmp/aic/splits/v1/val.txt"),
        fold_assignment=Path("/root/autodl-tmp/aic/splits/v1/fold_assignment.csv"),
        protected_roots={
            "train_images": Path("/root/autodl-tmp/aic/train/images"),
            "train_masks": Path("/root/autodl-tmp/aic/train/masks"),
            "splits": Path("/root/autodl-tmp/aic/splits"),
            "test1": Path("/root/autodl-tmp/aic/test_1"),
            "official_dinov3": Path("/root/autodl-tmp/aic/code3/models/dinov3-main"),
            "yolo": Path("/root/autodl-tmp/aic/code"),
            "zero": Path("/root/autodl-tmp/aic/code3/zero"),
        },
    )
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(output)


if __name__ == "__main__":
    main()
