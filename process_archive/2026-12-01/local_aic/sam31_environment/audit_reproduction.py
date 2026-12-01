"""Read-only audit of the supplied E17 bundle and available training inputs."""
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent
bundle = ROOT / "aic_e17_model_and_training_code"
records = [json.loads(line) for line in (bundle/"configs/train_manifest.jsonl").read_text().splitlines() if line.strip()]
selected = [r for r in records if r.get("use_for_training", True)]
image_roots = {"test1": Path("/root/test_1/images"), "test2": Path("/root/test_2/test_2/images")}
missing_pseudo_images = [r["name"] for r in selected if not (image_roots[r["dataset"]]/r["name"]).is_file()]
val_names = [line.strip() for line in (bundle/"configs/val.txt").read_text().splitlines() if line.strip()]
report = {
    "bundle": str(bundle),
    "adapter_exists": (bundle/"artifacts/checkpoint_best.pt").is_file(),
    "bundle_split_count": len(val_names),
    "bundle_split_images_missing_under_root_train": [n for n in val_names if not (Path("/root/train/images")/n).is_file()],
    "bundle_split_masks_missing_under_root_train": [n for n in val_names if not (Path("/root/train/masks")/n).is_file()],
    "pseudo_manifest_records": len(records),
    "pseudo_manifest_selected": len(selected),
    "pseudo_manifest_datasets": dict(Counter(r.get("dataset") for r in selected)),
    "pseudo_image_roots": {key: str(value) for key, value in image_roots.items()},
    "pseudo_images_missing_with_root_mapping_count": len(missing_pseudo_images),
    "pseudo_images_missing_examples": missing_pseudo_images[:5],
    "pseudo_masks_present_at_manifest_relative_paths": sum((ROOT/r["pseudo_mask"]).is_file() for r in selected),
    "pseudo_masks_example": selected[0]["pseudo_mask"] if selected else None,
    "test2_image_count": len(list(image_roots["test2"].glob("*.png"))),
    "test3_image_count": len(list(Path("/root/test_3/images").glob("*.png"))),
}
for key in ["train", "val"]:
    p = Path("/root/splits/v1")/(key+".txt")
    if p.is_file():
        current = {s.strip() for s in p.read_text().splitlines() if s.strip()}
        report["bundle_split_overlap_current_"+key] = len(set(val_names)&current)
(ROOT/"logs/reproduction_audit.json").write_text(json.dumps(report, indent=2)+"\n")
print(json.dumps(report, indent=2))
