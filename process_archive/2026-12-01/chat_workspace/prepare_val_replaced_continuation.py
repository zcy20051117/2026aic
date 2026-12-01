"""Create an immutable Val-replaced data branch and rebind epoch 35 safely."""
import copy
import hashlib
import json
import os
import shutil
import zipfile
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from common import ROOT, signature, torch, write_json


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def audit(images, masks):
    records = []
    histogram = np.zeros(9, np.int64)
    for name in (ROOT / "splits" / "all.txt").read_text().splitlines():
        image, mask = images / name, masks / name
        with Image.open(image) as f:
            f.load()
            assert f.mode == "RGB" and f.size == (1024, 1024), name
        with Image.open(mask) as f:
            values = np.asarray(f)
            assert f.mode == "L" and values.shape == (1024, 1024) and values.max() <= 8, name
        histogram += np.bincount(values.ravel(), minlength=9)
        records.append({"name": name, "image_sha256": digest(image), "mask_sha256": digest(mask)})
    return {
        "images": len(records),
        "pixel_histogram_official_ids": histogram.tolist(),
        "records": records,
        "official_classes": {"0": "Ignore", "1": "Background", "2": "Building", "3": "Road", "4": "Water", "5": "Barren", "6": "Vegetation", "7": "Agricultural", "8": "Vehicle"},
        "internal_mapping": "0=>255(ignore); 1..8=>0..7",
        "training_all": 3594,
        "validation_is_training_subset": True,
        "replacement": {"count": 1669, "both_image_and_mask_replaced": True},
        "split_sha256": {p.name: digest(p) for p in (ROOT / "splits").glob("*.txt")},
    }


def main():
    checkpoint = ROOT / "weights" / "last.pth"
    archive = ROOT / "migration" / "val_overlap_1669_replacements.zip"
    target_root = ROOT / "data" / "val_replaced"
    target_images, target_masks = target_root / "images", target_root / "masks"
    source_images = Path("/root/test_3/images")
    source_masks = ROOT.parent / "data" / "masks"
    assert archive.is_file() and checkpoint.is_file()
    assert not target_root.exists(), "Refusing to overwrite the prepared replacement dataset"

    config_path = ROOT / "configs" / "memorization.yaml"
    old_config = yaml.safe_load(config_path.read_text())
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert state["epoch"] == 35 and state["signature"] == signature(state["config"])
    assert state["config"] == old_config

    target_images.parent.mkdir(parents=True)
    # The source image mount is on a different filesystem, so this must be a
    # physical independent copy rather than a hard-link tree.
    shutil.copytree(source_images, target_images, copy_function=shutil.copy2)
    shutil.copytree(source_masks, target_masks, copy_function=shutil.copy2)
    with zipfile.ZipFile(archive) as package:
        manifest = json.loads(package.read("manifest.json"))
        assert manifest["count"] == 1669 and len(manifest["records"]) == 1669
        for record in manifest["records"]:
            name = record["test_name"]
            for folder in ("images", "masks"):
                temp = target_root / folder / (name + ".incoming")
                with package.open(folder + "/" + name) as source, temp.open("wb") as destination:
                    shutil.copyfileobj(source, destination)
                os.replace(temp, target_root / folder / name)

    old_audit = ROOT / "reports" / "data_audit.json"
    (ROOT / "reports" / "data_audit_before_val_replacement.json").write_bytes(old_audit.read_bytes())
    new_audit = audit(target_images, target_masks)
    write_json(ROOT / "reports" / "data_audit.json", new_audit)
    write_json(ROOT / "reports" / "data_audit_val_replacement.json", new_audit)

    new_config = copy.deepcopy(old_config)
    new_config["data"]["images_dir"] = str(target_images)
    new_config["data"]["masks_dir"] = str(target_masks)
    new_config["training"]["max_epochs"] = 60
    new_config["training"]["stop_on_val_miou"] = 0.92
    for epoch in (38, 41, 44, 47, 50, 53, 56, 59, 60):
        new_config["evaluation"]["schedule"][epoch] = "sample1078"
    new_config["provenance"]["target_description"] = "1669 exact-overlap LoveDA Val image/mask pairs replace the prior train pairs; validation remains a fixed training subset."

    state["pre_val_replacement"] = {"epoch": 35, "best": state["best"], "config": old_config}
    state["best"] = {"miou": -1.0, "epoch": None, "sample_count": None, "scope": "val_replacement_training_subset"}
    state["config"] = new_config
    state["signature"] = signature(new_config)
    temporary = checkpoint.with_suffix(".valreplace.tmp")
    torch.save(state, temporary)
    os.replace(temporary, checkpoint)
    config_path.write_text(yaml.safe_dump(new_config, sort_keys=False))
    write_json(ROOT / "migration" / "val_replacement_preparation.json", {"epoch": 35, "replacement_count": 1669, "max_epochs": 60, "validation_epochs": [38, 41, 44, 47, 50, 53, 56, 59, 60]})


if __name__ == "__main__":
    main()
