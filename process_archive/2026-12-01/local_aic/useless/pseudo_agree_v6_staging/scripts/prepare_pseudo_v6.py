"""Calibrate v5 confidence on Fold0 and build agreement-filtered test2 labels."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from aic_dino_m2f.data.dataset import AICSegmentationDataset, _read_names
from aic_dino_m2f.engine.train_epoch import collate_samples
from aic_dino_m2f.models.postprocess import semantic_scores
from aic_dino_m2f.predict import ImageOnlyDataset
from aic_dino_m2f.pseudo_v6 import (
    PrecisionHistogram, agreement_mask, labels_and_confidence, validate_external_zip,
)
from aic_dino_m2f.runtime import load_inference_runtime


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@torch.inference_mode()
def predict_one(model, image: torch.Tensor, *, device: torch.device, query_chunk: int):
    outputs = model(image.to(device, non_blocking=True))
    scores = semantic_scores(
        outputs["pred_logits"], outputs["pred_masks"],
        output_size=tuple(image.shape[-2:]), query_chunk=query_chunk,
    )
    labels, confidence = labels_and_confidence(scores)
    return labels[0].cpu().numpy(), confidence[0].cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher-config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--external-zip", type=Path, required=True)
    parser.add_argument("--test-image-dir", type=Path, required=True)
    parser.add_argument("--val-image-dir", type=Path, required=True)
    parser.add_argument("--val-mask-dir", type=Path, required=True)
    parser.add_argument("--val-list", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--target-precision", type=float, default=0.95)
    parser.add_argument("--min-calibration-pixels", type=int, default=10000)
    args = parser.parse_args()

    test_dataset = ImageOnlyDataset(args.test_image_dir)
    expected = [path.name for path in test_dataset.paths]
    if len(expected) != 1300:
        raise ValueError(f"Expected 1300 test2 images, got {len(expected)}")
    validate_external_zip(args.external_zip, expected)
    val_names = _read_names(args.val_list)
    val_dataset = AICSegmentationDataset(
        args.val_list, args.val_image_dir, args.val_mask_dir, source="val"
    )
    if len(val_names) != 1368:
        raise ValueError(f"Expected 1368 Fold0 validation images, got {len(val_names)}")
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f"Pseudo-label output already exists: {output}")
    if not output.is_relative_to(Path.cwd().resolve()):
        raise ValueError("Pseudo-label output must stay within the v6 project")

    model, device, config = load_inference_runtime(args.teacher_config, args.checkpoint)
    model.eval()
    query_chunk = int(config["validation"]["query_chunk"])
    val_loader = DataLoader(
        val_dataset, batch_size=1, shuffle=False, num_workers=4, pin_memory=True,
        collate_fn=collate_samples,
    )
    histogram = PrecisionHistogram()
    for batch in tqdm(val_loader, desc="calibrate Fold0", dynamic_ncols=True):
        labels, confidence = predict_one(model, batch["image"], device=device, query_chunk=query_chunk)
        internal = batch["semantic"][0].numpy()
        truth = np.where(internal == 255, 0, internal.astype(np.int16) + 1).astype(np.uint8)
        histogram.update(labels, confidence, truth)
    thresholds = histogram.thresholds(
        target_precision=args.target_precision, min_pixels=args.min_calibration_pixels,
    )
    print("calibrated thresholds (256 means excluded):", thresholds.tolist(), flush=True)

    output.mkdir(parents=True)
    teacher_dir = output / "teacher_masks"
    confidence_dir = output / "confidence_u8"
    pseudo_dir = output / "pseudo_masks"
    for directory in (teacher_dir, confidence_dir, pseudo_dir):
        directory.mkdir()
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=4, pin_memory=True)
    selected_names: list[str] = []
    rows: list[dict[str, object]] = []
    retained = np.zeros(8, dtype=np.int64)
    teacher_pixels = np.zeros(8, dtype=np.int64)
    with ZipFile(args.external_zip) as archive:
        for image, names in tqdm(test_loader, desc="build test2 pseudo", dynamic_ncols=True):
            name = names[0]
            labels, confidence = predict_one(model, image, device=device, query_chunk=query_chunk)
            with archive.open(name) as stream, Image.open(stream) as handle:
                external = np.asarray(handle, dtype=np.uint8).copy()
            pseudo = agreement_mask(labels, confidence, external, thresholds)
            Image.fromarray(labels).save(teacher_dir / name)
            Image.fromarray(confidence).save(confidence_dir / name)
            Image.fromarray(pseudo).save(pseudo_dir / name)
            accepted = int(np.count_nonzero(pseudo))
            if accepted:
                selected_names.append(name)
            rows.append({"filename": name, "accepted_pixels": accepted,
                         "accepted_fraction": accepted / pseudo.size,
                         "agreement_fraction": float(np.mean(labels == external))})
            for class_id in range(1, 9):
                teacher_pixels[class_id - 1] += int(np.count_nonzero(labels == class_id))
                retained[class_id - 1] += int(np.count_nonzero(pseudo == class_id))
    if not selected_names:
        raise RuntimeError("No test2 images retained any pseudo-label pixels")
    (output / "pseudo_train.txt").write_text("\n".join(selected_names) + "\n", encoding="utf-8")
    with (output / "audit.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "teacher_checkpoint": str(args.checkpoint.resolve()),
        "teacher_checkpoint_sha256": sha256_file(args.checkpoint),
        "external_zip_sha256": sha256_file(args.external_zip),
        "thresholds_u8": thresholds.tolist(),
        "target_precision": args.target_precision,
        "min_calibration_pixels": args.min_calibration_pixels,
        "usable_images": len(selected_names),
        "test_images": len(expected),
        "teacher_pixels_by_class": teacher_pixels.tolist(),
        "retained_pixels_by_class": retained.tolist(),
        "retained_fraction": float(retained.sum() / (len(expected) * 1024 * 1024)),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
