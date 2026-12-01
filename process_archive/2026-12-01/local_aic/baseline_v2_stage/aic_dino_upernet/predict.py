from __future__ import annotations

import argparse
import io
import os
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from .data.transforms import normalize_rgb_image
from .runtime import build_model, load_config


class TestImages(Dataset):
    def __init__(self, image_dir: Path, *, expected_count: int | None = None, limit: int | None = None):
        self.image_dir = image_dir.resolve(strict=True)
        self.paths = sorted(path for path in self.image_dir.iterdir() if path.is_file() and path.suffix.lower() == ".png")
        if not self.paths:
            raise ValueError(f"No PNG images in {self.image_dir}")
        if expected_count is not None and len(self.paths) != expected_count:
            raise ValueError(f"Expected {expected_count} PNG images, found {len(self.paths)}")
        if limit is not None:
            if limit < 1:
                raise ValueError("--limit must be positive")
            self.paths = self.paths[:limit]

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, str]:
        path = self.paths[index]
        with Image.open(path) as image:
            if image.size != (1024, 1024):
                raise ValueError(f"Expected 1024x1024 input: {path}")
            tensor = normalize_rgb_image(image)
        return tensor, path.name


def load_model(config_path: Path, checkpoint_path: Path) -> torch.nn.Module:
    config = load_config(config_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("config") != config:
        raise ValueError("Checkpoint and inference config differ")
    model = build_model(config)
    loaded = model.load_state_dict(checkpoint["model"], strict=False)
    if loaded.unexpected_keys or any(not key.startswith("adapter.backbone.") for key in loaded.missing_keys):
        raise RuntimeError(f"Checkpoint key mismatch: {loaded}")
    print(f"Loaded checkpoint epoch={checkpoint['epoch']} miou={checkpoint['miou']:.6f}", flush=True)
    return model.cuda().eval()


@torch.inference_mode()
def predict_zip(model: torch.nn.Module, loader: DataLoader, zip_path: Path) -> None:
    if zip_path.exists():
        raise FileExistsError(f"Refusing to overwrite {zip_path}")
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = zip_path.with_suffix(zip_path.suffix + ".tmp")
    if temporary.exists():
        raise FileExistsError(f"Temporary ZIP already exists: {temporary}")
    written = 0
    try:
        with zipfile.ZipFile(temporary, mode="x", compression=zipfile.ZIP_STORED) as archive:
            progress = tqdm(loader, desc="test prediction", dynamic_ncols=True)
            for images, names in progress:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = model(images.cuda(non_blocking=True))
                prediction = F.interpolate(logits.float(), size=(1024, 1024), mode="bilinear", align_corners=False)
                masks = prediction.argmax(dim=1).add_(1).to(torch.uint8).cpu().numpy()
                for name, mask in zip(names, masks, strict=True):
                    array = np.asarray(mask, dtype=np.uint8)
                    if array.shape != (1024, 1024) or array.min() < 1 or array.max() > 8:
                        raise ValueError(f"Invalid prediction for {name}")
                    buffer = io.BytesIO()
                    Image.fromarray(array).save(buffer, format="PNG")
                    archive.writestr(name, buffer.getvalue())
                    written += 1
                progress.set_postfix(files=written)
        if written != len(loader.dataset):
            raise RuntimeError(f"Wrote {written} masks for {len(loader.dataset)} images")
        os.replace(temporary, zip_path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    print(f"Saved {written} masks to {zip_path} ({zip_path.stat().st_size:,} bytes)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict AIC test images with DINOv3 + UPerNet and package masks at ZIP root")
    parser.add_argument("--config", type=Path, default=Path("configs/baseline_v2.yaml"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--zip-path", type=Path, required=True)
    parser.add_argument("--expected-count", type=int)
    parser.add_argument("--limit", type=int, help="Smoke test only; package the first N images")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with BF16 support is required")
    if args.batch_size < 1 or args.num_workers < 0:
        raise ValueError("Invalid batch size or worker count")
    dataset = TestImages(args.image_dir, expected_count=args.expected_count, limit=args.limit)
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers,
                        shuffle=False, pin_memory=True, drop_last=False)
    model = load_model(args.config, args.checkpoint)
    predict_zip(model, loader, args.zip_path)


if __name__ == "__main__":
    main()
