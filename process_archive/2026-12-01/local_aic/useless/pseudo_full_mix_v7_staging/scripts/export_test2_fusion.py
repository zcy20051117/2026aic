from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm.auto import tqdm


def encode_top_two(scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode top-2 normalized class scores as official IDs and 8-bit maps."""
    if scores.ndim != 4 or scores.shape[1] != 8:
        raise ValueError(f"Expected [B,8,H,W] scores, got {tuple(scores.shape)}")
    if not torch.isfinite(scores).all() or (scores < 0).any():
        raise ValueError("Scores must be finite and nonnegative")
    totals = scores.sum(dim=1, keepdim=True)
    if (totals <= 0).any():
        raise ValueError("Every pixel must have positive class evidence")
    top_scores, top_indices = torch.topk(scores, k=2, dim=1)
    relative = top_scores / totals
    classes = (top_indices + 1).to(torch.uint8)
    confidences = (relative * 255).round().clamp(0, 255).to(torch.uint8)
    return classes[:, 0], confidences[:, 0], classes[:, 1], confidences[:, 1]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Export test2 masks and compact top-2 evidence for fusion")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()

    from aic_dino_m2f.engine.manifest import assert_project_path
    from aic_dino_m2f.models.postprocess import semantic_scores
    from aic_dino_m2f.predict import ImageOnlyDataset
    from aic_dino_m2f.runtime import load_inference_runtime

    output = assert_project_path(args.output_root, Path(__file__).resolve().parents[1])
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    dataset = ImageOnlyDataset(args.image_dir)
    if len(dataset) != 1300:
        raise ValueError(f"Expected 1300 test2 images, got {len(dataset)}")
    model, device, config = load_inference_runtime(args.config, args.checkpoint)
    model.eval()
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=4, pin_memory=True)
    output.mkdir(parents=True, exist_ok=False)
    for dirname in ("mask", "confidence", "second_class", "second_confidence"):
        (output / dirname).mkdir()
    metadata = {
        "source_checkpoint": str(args.checkpoint.resolve(strict=True)),
        "checkpoint_sha256": _sha256(args.checkpoint),
        "image_dir": str(args.image_dir.resolve(strict=True)),
        "image_count": len(dataset),
        "image_shape": [1024, 1024],
        "official_class_ids": list(range(1, 9)),
        "arrays": {
            "mask": "winner official class ID, uint8 PNG",
            "confidence": "round(255 * top1_semantic_score / sum_8_semantic_scores), uint8 PNG",
            "second_class": "runner-up official class ID, uint8 PNG",
            "second_confidence": "round(255 * top2_semantic_score / sum_8_semantic_scores), uint8 PNG",
        },
        "calibration": "Relative class evidence only; not calibrated correctness probabilities",
        "margin": "Compute (confidence - second_confidence) / 255 from saved maps",
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    with (output / "class_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["filename", "class_id", "pixels", "fraction", "mean_confidence"])
        for images, names in tqdm(loader, total=len(loader), desc="export test2 fusion", dynamic_ncols=True):
            images = images.to(device, non_blocking=True)
            with torch.inference_mode():
                predictions = model(images)
                scores = semantic_scores(
                    predictions["pred_logits"],
                    predictions["pred_masks"],
                    output_size=(1024, 1024),
                    query_chunk=int(config["validation"]["query_chunk"]),
                )
                encoded = encode_top_two(scores)
            arrays = [part[0].cpu().numpy() for part in encoded]
            name = names[0]
            for dirname, array in zip(
                ("mask", "confidence", "second_class", "second_confidence"),
                arrays,
                strict=True,
            ):
                Image.fromarray(np.asarray(array, dtype=np.uint8)).save(output / dirname / name)
            mask, confidence = arrays[:2]
            total_pixels = mask.size
            for class_id in range(1, 9):
                selected = mask == class_id
                pixels = int(selected.sum())
                mean_confidence = float(confidence[selected].mean() / 255) if pixels else 0.0
                writer.writerow([name, class_id, pixels, pixels / total_pixels, mean_confidence])
            handle.flush()
    print(f"EXPORT_DONE images={len(dataset)} output={output}", flush=True)


if __name__ == "__main__":
    main()
