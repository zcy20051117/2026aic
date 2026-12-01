from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from aic_sa2va.dataset import AICSemanticRefSegDataset
from aic_sa2va.visualization import deterministic_subset, render_sanity_panel


ROOT = Path(__file__).resolve().parents[1]
TRAIN_ROOT = Path("/root/autodl-tmp/aic/train")
TRAIN_LIST = Path("/root/autodl-tmp/aic/splits/v1/train.txt")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = AICSemanticRefSegDataset(
        TRAIN_ROOT,
        TRAIN_LIST,
        ROOT / "prompts" / "prompts_v1.json",
        seed=args.seed,
    )
    selected = deterministic_subset(dataset.filenames, args.count, args.seed)
    index_by_name = {name: index for index, name in enumerate(dataset.filenames)}
    output_dir = ROOT / "sanity_check"
    panel_dir = output_dir / "panels"
    panel_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for filename in selected:
        image_path = TRAIN_ROOT / "images" / filename
        mask_path = TRAIN_ROOT / "masks" / filename
        before = {
            "image_mtime_ns": image_path.stat().st_mtime_ns,
            "mask_mtime_ns": mask_path.stat().st_mtime_ns,
            "image_sha256": sha256(image_path),
            "mask_sha256": sha256(mask_path),
        }
        sample = dataset[index_by_name[filename]]
        panel = render_sanity_panel(
            sample.image,
            sample.semantic,
            sample.binary_target,
            sample.valid_mask,
            title=f"{filename} | {sample.target_class_id} {sample.class_name}",
        )
        panel_path = panel_dir / filename
        panel.save(panel_path)
        after = {
            "image_mtime_ns": image_path.stat().st_mtime_ns,
            "mask_mtime_ns": mask_path.stat().st_mtime_ns,
            "image_sha256": sha256(image_path),
            "mask_sha256": sha256(mask_path),
        }
        if before != after:
            raise RuntimeError(f"read-only source changed during sanity check: {filename}")
        records.append(
            {
                "filename": filename,
                "target_class_id": sample.target_class_id,
                "class_name": sample.class_name,
                "positive_pixels": int(sample.binary_target.sum()),
                "background_negative_pixels": int((sample.semantic == 1).sum()),
                "ignore_pixels": int((~sample.valid_mask).sum()),
                "prompt": sample.prompt,
                "panel": str(panel_path.relative_to(ROOT)),
                **before,
            }
        )
    manifest = {"seed": args.seed, "count": len(records), "positive_only": True, "records": records}
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    lines = [
        "# Dataset Sanity Gate",
        "",
        f"- Status: PASS",
        f"- Deterministic seed: {args.seed}",
        f"- Samples rendered: {len(records)}",
        "- Query policy: positive-only",
        "- Source image/mask hashes and mtimes: unchanged",
        "- Panels: RGB | semantic IDs | binary target | Ignore overlay",
    ]
    (output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "count": len(records), "output": str(output_dir)}))


if __name__ == "__main__":
    main()
