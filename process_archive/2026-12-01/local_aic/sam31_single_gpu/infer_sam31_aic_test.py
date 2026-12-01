#!/usr/bin/env python3
"""Run an AIC SAM3.1 supervised adapter on unlabeled 1024px test images."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image as PILImage
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAM3_SOURCE = PROJECT_ROOT / "third_party" / "sam3-main"
if str(SAM3_SOURCE) not in sys.path:
    sys.path.insert(0, str(SAM3_SOURCE))

from aic_semantic_dataset import (
    IMAGE_SIZE,
    SOURCE_SIZE,
    _make_sample,
    aic_collate,
)
from train_sam31_aic import (
    AICSupervisedModel,
    PROJECT_ROOT,
    load_model_checkpoint,
    load_prompts,
    move_batch,
)
from sam3.model_builder import build_sam3_image_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "model/sam3.1/sam3.1_multiplex.pt",
    )
    parser.add_argument(
        "--prompts-json",
        type=Path,
        default=PROJECT_ROOT / "outputs/aic_sam31_prompts_final.json",
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=PROJECT_ROOT / "data/aic/test_1/images",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--archive-name",
        default=None,
        help="Zip filename stem; defaults to <output-dir-name>_masks.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip already-valid masks in output-dir/masks.",
    )
    return parser.parse_args()


def natural_name_key(path: Path) -> tuple[int, str]:
    match = re.search(r"(\d+)$", path.stem)
    return (int(match.group(1)) if match else -1, path.name)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_mask(path: Path, expected_size: tuple[int, int]) -> bool:
    try:
        values = PILImage.open(path)
        if values.mode != "L" or values.size != expected_size:
            return False
        labels = torch.from_numpy(np.asarray(values, dtype=np.uint8).copy())
    except (OSError, ValueError):
        return False
    return bool(labels.numel()) and int(labels.min()) >= 1 and int(labels.max()) <= 8


class AICUnlabeledDataset(Dataset):
    """Build AIC's seven text-query datapoint structure without target labels."""

    def __init__(self, image_paths: list[Path], prompts: dict[int, str]) -> None:
        self.image_paths = image_paths
        self.prompts = prompts

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int):
        path = self.image_paths[index]
        image = TF.to_tensor(PILImage.open(path).convert("RGB"))
        if image.shape[-2:] != (SOURCE_SIZE, SOURCE_SIZE):
            raise ValueError(
                f"{path.name}: expected {SOURCE_SIZE}x{SOURCE_SIZE} RGB image, "
                f"got {tuple(image.shape)}"
            )
        image = TF.resize(
            image,
            [IMAGE_SIZE, IMAGE_SIZE],
            interpolation=InterpolationMode.BILINEAR,
            antialias=True,
        )
        image = (image - 0.5) / 0.5
        labels = torch.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=torch.long)
        return _make_sample(
            image=image,
            labels=labels,
            prompts=self.prompts,
            index=index,
            name=path.name,
            metric_labels=None,
            supervised_classes=torch.ones(8, dtype=torch.bool),
            source="test",
        )


def main() -> int:
    args = parse_args()
    if not args.adapter.is_file():
        raise FileNotFoundError(args.adapter)
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    if not args.image_dir.is_dir():
        raise NotADirectoryError(args.image_dir)
    if args.max_images < 0:
        raise ValueError("--max-images must be non-negative")
    if args.batch_size < 1 or args.num_workers < 0:
        raise ValueError("Invalid batch size or worker count")
    if args.archive_name is not None:
        archive_name = args.archive_name.strip()
        if (
            not archive_name
            or Path(archive_name).name != archive_name
            or archive_name.endswith(".zip")
        ):
            raise ValueError("--archive-name must be a bare filename stem")
    else:
        archive_name = f"{args.output_dir.name}_masks"

    input_paths = sorted(args.image_dir.glob("*.png"), key=natural_name_key)
    if not input_paths:
        raise FileNotFoundError(f"No PNG images in {args.image_dir}")
    if args.max_images:
        input_paths = input_paths[: args.max_images]

    output_dir = args.output_dir
    mask_dir = output_dir / "masks"
    if output_dir.exists() and not args.resume:
        existing = list(output_dir.iterdir())
        if existing:
            raise FileExistsError(
                f"{output_dir} already contains outputs; use --resume to continue"
            )
    mask_dir.mkdir(parents=True, exist_ok=True)

    pending_paths = [
        path
        for path in input_paths
        if not args.resume
        or not validate_mask(mask_dir / path.name, (SOURCE_SIZE, SOURCE_SIZE))
    ]
    if not pending_paths and len(list(mask_dir.glob("*.png"))) != len(input_paths):
        raise RuntimeError("Output masks do not match the requested image set")

    run_metadata = {
        "adapter": str(args.adapter.resolve()),
        "adapter_sha256": sha256(args.adapter),
        "sam3_checkpoint": str(args.checkpoint.resolve()),
        "sam3_checkpoint_sha256": sha256(args.checkpoint),
        "image_dir": str(args.image_dir.resolve()),
        "output_dir": str(output_dir.resolve()),
        "requested_images": len(input_paths),
        "pending_images": len(pending_paths),
        "device": args.device,
        "batch_size": args.batch_size,
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(run_metadata, indent=2),
        encoding="utf-8",
    )

    if pending_paths:
        device = torch.device(args.device)
        if device.type == "cuda":
            if device.index is None:
                device = torch.device("cuda", 0)
            torch.cuda.set_device(device)
            torch.set_float32_matmul_precision("high")

        checkpoint_metadata = torch.load(
            args.adapter,
            map_location="cpu",
            weights_only=False,
        )
        checkpoint_args = checkpoint_metadata.get("args", {})
        model = AICSupervisedModel(
            build_sam3_image_model(
                device=str(device),
                eval_mode=True,
                checkpoint_path=str(args.checkpoint),
                load_from_HF=False,
                enable_segmentation=True,
                enable_inst_interactivity=False,
                compile=False,
            ),
            use_fpn_context=bool(checkpoint_args.get("use_fpn_context", False)),
            use_deep_fpn_refiner=bool(
                checkpoint_args.get("use_deep_fpn_refiner", False)
            ),
            use_direct_semantic_head=bool(
                checkpoint_args.get("use_direct_semantic_head", False)
            ),
            use_highres_refiner=bool(
                checkpoint_args.get("use_highres_refiner", False)
            ),
        ).to(device)
        load_model_checkpoint(model, args.adapter)
        del checkpoint_metadata
        model.eval()

        loader = DataLoader(
            AICUnlabeledDataset(pending_paths, load_prompts(args.prompts_json)),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
            collate_fn=aic_collate,
        )
        processed = 0
        start = time.monotonic()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode(), tqdm(total=len(pending_paths), desc="SAM3.1 E17 inference", unit="image", dynamic_ncols=True) as progress:
            for batch in loader:
                names = list(batch.aic_names)
                batch = move_batch(batch, device)
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=device.type == "cuda",
                ):
                    closed_logits, _, _ = model(batch)
                if not torch.isfinite(closed_logits).all():
                    raise FloatingPointError(f"Non-finite logits for {names}")
                logits = F.interpolate(
                    closed_logits.float(),
                    size=(SOURCE_SIZE, SOURCE_SIZE),
                    mode="bilinear",
                    align_corners=False,
                )
                predictions = logits.argmax(dim=1).add_(1).to(torch.uint8).cpu()
                for name, prediction in zip(names, predictions):
                    PILImage.fromarray(prediction.numpy()).save(mask_dir / name)
                processed += len(names)
                progress.update(len(names))
                if device.type == "cuda":
                    progress.set_postfix(peak_GiB=f"{torch.cuda.max_memory_allocated(device)/1024**3:.2f}", refresh=False)
                (output_dir / "progress.json").write_text(json.dumps({"processed": processed, "pending": len(pending_paths), "last_mask": names[-1], "elapsed_seconds": time.monotonic()-start}))
                if processed % 25 == 0 or processed == len(pending_paths):
                    print(
                        json.dumps(
                            {
                                "processed": processed,
                                "pending": len(pending_paths),
                                "last_mask": names[-1],
                            }
                        ),
                        flush=True,
                    )
                del batch, closed_logits, logits, predictions
        run_metadata["inference_elapsed_seconds"] = time.monotonic()-start
        if device.type == "cuda":
            run_metadata["peak_allocated_gib"] = torch.cuda.max_memory_allocated(device)/1024**3
            run_metadata["peak_reserved_gib"] = torch.cuda.max_memory_reserved(device)/1024**3
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    output_paths = sorted(mask_dir.glob("*.png"), key=natural_name_key)
    expected_names = {path.name for path in input_paths}
    actual_names = {path.name for path in output_paths}
    if actual_names != expected_names:
        missing = sorted(expected_names - actual_names)
        unexpected = sorted(actual_names - expected_names)
        raise RuntimeError(
            f"Mask set mismatch: missing={missing[:3]} unexpected={unexpected[:3]}"
        )

    class_pixels: Counter[int] = Counter()
    for input_path in tqdm(input_paths, desc="Checking masks", unit="mask", dynamic_ncols=True):
        output_path = mask_dir / input_path.name
        if not validate_mask(output_path, (SOURCE_SIZE, SOURCE_SIZE)):
            raise RuntimeError(f"Invalid mask: {output_path}")
        labels = np.asarray(PILImage.open(output_path), dtype=np.uint8)
        values, counts = np.unique(labels, return_counts=True)
        class_pixels.update(
            {int(value): int(count) for value, count in zip(values, counts)}
        )

    archive_base = output_dir / archive_name
    archive_path = Path(
        shutil.make_archive(
            str(archive_base),
            "zip",
            root_dir=mask_dir,
        )
    )
    summary = {
        **run_metadata,
        "completed_images": len(output_paths),
        "mask_size": [SOURCE_SIZE, SOURCE_SIZE],
        "class_ids": list(range(1, 9)),
        "class_pixel_counts": {
            str(class_id): class_pixels[class_id] for class_id in range(1, 9)
        },
        "mask_dir": str(mask_dir.resolve()),
        "archive": str(archive_path.resolve()),
        "archive_sha256": sha256(archive_path),
    }
    (output_dir / "submission_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
