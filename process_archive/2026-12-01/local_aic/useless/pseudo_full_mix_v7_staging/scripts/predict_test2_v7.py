"""Run a v7 fine-tuned checkpoint on test2 and create a flat submission ZIP."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import torch
from torch.utils.data import DataLoader

from aic_dino_m2f.config import load_and_validate_config
from aic_dino_m2f.engine.checkpoint import load_finetune_weights
from aic_dino_m2f.engine.manifest import assert_project_path, sha256_file
from aic_dino_m2f.predict import ImageOnlyDataset, predict_images
from scripts.validate_prediction_format import validate_prediction_directory


def package_verified_predictions(
    prediction_dir: Path, zip_path: Path, expected_names: list[str],
    *, expected_size: tuple[int, int] = (1024, 1024),
) -> dict[str, int]:
    """Validate official-ID PNGs and write a root-level, PNG-only ZIP."""
    summary = validate_prediction_directory(
        prediction_dir, expected_names, expected_size=expected_size,
    )
    archive_path = Path(zip_path)
    if archive_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing ZIP: {archive_path}")
    created = False
    try:
        with archive_path.open("xb") as handle:
            created = True
            with ZipFile(handle, "w", compression=ZIP_STORED) as archive:
                for name in sorted(expected_names):
                    archive.write(Path(prediction_dir) / name, arcname=name)
        with ZipFile(archive_path) as archive:
            if archive.namelist() != sorted(expected_names) or archive.testzip() is not None:
                raise ValueError("Submission ZIP verification failed")
    except Exception:
        if created:
            archive_path.unlink(missing_ok=True)
        raise
    return summary


def main() -> None:
    from aic_dino_m2f.runtime import build_model, checkpoint_metadata

    parser = argparse.ArgumentParser(description="Predict 1300 test2 masks with v7 best.pth")
    parser.add_argument("--config", type=Path, required=True, help="Original v5 model configuration")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for 1024x1024 test2 inference")
    project_root = Path(__file__).resolve().parents[1]
    output_root = assert_project_path(args.output_root, project_root)
    if output_root.exists():
        raise FileExistsError(f"Refusing to overwrite output: {output_root}")
    dataset = ImageOnlyDataset(args.image_dir)
    if len(dataset) != 1300:
        raise ValueError(f"Expected 1300 test2 images, got {len(dataset)}")
    expected_names = [path.name for path in dataset.paths]
    config = load_and_validate_config(args.config)
    device = torch.device("cuda", 0)
    model = build_model(config).to(device)
    checkpoint = load_finetune_weights(
        args.checkpoint, model=model, expected_metadata=checkpoint_metadata(config),
    )
    loader = DataLoader(
        dataset, batch_size=int(config["validation"]["batch_size"]),
        shuffle=False, num_workers=4, pin_memory=True,
    )
    output_root.mkdir(parents=True, exist_ok=False)
    mask_dir = output_root / "masks"
    predict_images(
        model=model, loader=loader, output_dir=mask_dir, device=device,
        query_chunk=int(config["validation"]["query_chunk"]),
    )
    zip_path = output_root / "test2_best_submission.zip"
    summary = package_verified_predictions(mask_dir, zip_path, expected_names)
    metadata = {
        "checkpoint": str(args.checkpoint.resolve(strict=True)),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "images": summary["files"],
        "submission_zip": str(zip_path),
    }
    (output_root / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print("TEST2_DONE", json.dumps(metadata), flush=True)


if __name__ == "__main__":
    main()
