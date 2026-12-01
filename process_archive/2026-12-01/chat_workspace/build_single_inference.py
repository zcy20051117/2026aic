"""Build a self-extracting, single-file inference entry point.

The generated file deliberately embeds project-owned Python sources only.  It
still requires the normal runtime packages (PyTorch, torchvision, ultralytics,
Pillow, NumPy and PyYAML) and the three model weight files.
"""
from __future__ import annotations

import base64
import io
import tarfile
import textwrap
import zlib
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "memorization_code_and_config.tar.gz"
OUT = ROOT / "inference_single_file.py"


RUNNER = r'''#!/usr/bin/env python3
"""Standalone inference for the AIC DINOv3 Mask2Former checkpoint.

Example:
  python inference_single_file.py --images /path/to/images --checkpoint best.pth \
      --dino-weights dinov3_vitl16_pretrain.pth \
      --output ./pred_masks

The output PNG uses the LoVeDA official IDs: 1..8; 0 is reserved for ignore.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import tempfile
import time
from pathlib import Path


_PAYLOAD_B64 = "__PAYLOAD_B64__"


def _install_embedded_sources() -> Path:
    """Extract embedded project code once per process into an isolated folder."""
    import base64, io, zipfile, zlib
    root = Path(tempfile.mkdtemp(prefix="aic_dino_inference_"))
    blob = zlib.decompress(base64.b64decode(_PAYLOAD_B64.encode("ascii")))
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        archive.extractall(root)
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "vendor" / "dinov3-main"))
    return root


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Infer LoVeDA semantic masks using a full memorization checkpoint."
    )
    parser.add_argument("--images", required=True, help="Folder containing PNG/JPG/TIF input images.")
    parser.add_argument("--checkpoint", required=True, help="Full checkpoint, e.g. best.pth.")
    parser.add_argument("--dino-weights", help="DINOv3 ViT-L/16 pretrained weight file. Defaults to checkpoint config.")
    parser.add_argument("--output", required=True, help="Folder in which PNG masks will be written.")
    parser.add_argument("--device", default="cuda", help="cuda, cuda:0 or cpu (default: cuda).")
    parser.add_argument("--batch-size", type=int, default=1, help="Inference batch size (default: 1).")
    parser.add_argument("--image-size", type=int, default=1024, help="Network input side length (default: 1024).")
    parser.add_argument("--query-chunk", type=int, default=None, help="Mask2Former query chunk; default comes from checkpoint.")
    parser.add_argument("--overwrite", action="store_true", help="Permit writing into a non-empty output folder.")
    return parser.parse_args()


def _image_paths(folder: Path) -> list[Path]:
    valid = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in valid)
    if not files:
        raise FileNotFoundError(f"No supported images in {folder}")
    duplicates = [p.name for p in files if sum(q.stem == p.stem for q in files) > 1]
    if duplicates:
        raise ValueError(f"Duplicate output stems are not allowed: {sorted(set(duplicates))[:5]}")
    return files


def main() -> None:
    args = _arguments()
    _install_embedded_sources()
    import numpy as np
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from common import amp, build
    from aic_dual_m2f.models.postprocess import semantic_scores

    checkpoint = Path(args.checkpoint).expanduser().resolve(strict=True)
    image_dir = Path(args.images).expanduser().resolve(strict=True)
    if not image_dir.is_dir():
        raise NotADirectoryError(image_dir)
    output_dir = Path(args.output).expanduser()
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output folder is not empty: {output_dir}; use --overwrite to allow it")
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.batch_size < 1 or args.image_size < 16:
        raise ValueError("--batch-size must be >= 1 and --image-size must be >= 16")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; use --device cpu if intended")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload.get("format") != "aic_memorization_full_v1":
        raise ValueError("This is not an AIC full memorization checkpoint")
    config = payload["config"]
    if args.dino_weights:
        config["model"]["dino_weights"] = str(Path(args.dino_weights).expanduser().resolve(strict=True))
    if config["model"].get("encoder") != "dino":
        raise ValueError(
            "This single-file package targets the DINO-only model (encoder: dino). "
            "The supplied checkpoint requires a different architecture."
        )
    config["training"]["gradient_checkpointing"] = False
    config["training"]["mixed_precision"] = "bf16" if device.type == "cuda" else "none"
    if args.query_chunk is not None:
        config["evaluation"]["query_chunk"] = args.query_chunk

    # Build first, then strict-load every tensor from the requested checkpoint.
    model, _ = build(config, initial=False)
    model.load_state_dict(payload["model"], strict=True)
    epoch = int(payload.get("epoch", -1))
    del payload
    gc.collect()
    model.to(device).eval()

    class InputImages(Dataset):
        def __init__(self, paths: list[Path], side: int):
            self.paths, self.side = paths, side
        def __len__(self): return len(self.paths)
        def __getitem__(self, index):
            path = self.paths[index]
            with Image.open(path) as image:
                rgb = image.convert("RGB")
                if rgb.size != (self.side, self.side):
                    rgb = rgb.resize((self.side, self.side), Image.Resampling.BILINEAR)
                array = np.asarray(rgb, dtype=np.uint8).copy()
            return torch.from_numpy(array).permute(2, 0, 1).float().div_(255.0), path.name

    paths = _image_paths(image_dir)
    loader = DataLoader(InputImages(paths, args.image_size), batch_size=args.batch_size, shuffle=False,
                        num_workers=0, pin_memory=device.type == "cuda")
    started = time.perf_counter()
    if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode():
        done = 0
        for images, names in loader:
            with amp(config, device):
                result = model(images.to(device, non_blocking=True))
            scores = semantic_scores(result["pred_logits"], result["pred_masks"],
                                     output_size=(args.image_size, args.image_size),
                                     query_chunk=config["evaluation"]["query_chunk"])
            labels = scores.argmax(1).cpu().numpy().astype(np.uint8) + 1
            for label, name in zip(labels, names):
                Image.fromarray(label).save(output_dir / f"{Path(name).stem}.png")
            done += len(names)
            print(json.dumps({"event": "inference_progress", "done": done, "total": len(paths)}), flush=True)

    report = {
        "checkpoint": str(checkpoint), "checkpoint_epoch": epoch, "images": len(paths),
        "input_dir": str(image_dir), "output_dir": str(output_dir), "image_size": args.image_size,
        "device": str(device), "seconds": time.perf_counter() - started,
        "peak_memory_gib": torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0,
        "official_mask_ids": "1..8; 0 is ignore and is not emitted for model predictions",
    }
    (output_dir / "inference_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"event": "inference_complete", **report}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
'''


def make_payload() -> str:
    wanted_prefixes = ("aic_dual_m2f/", "vendor/dinov3-main/dinov3/")
    with tarfile.open(ARCHIVE, "r:gz") as source, io.BytesIO() as buffer:
        import zipfile
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as out:
            for member in source.getmembers():
                name = member.name.removeprefix("./")
                if not name.endswith(".py") or not name.startswith(wanted_prefixes):
                    continue
                data = source.extractfile(member)
                if data is not None:
                    out.writestr(name, data.read())
        return base64.b64encode(zlib.compress(buffer.getvalue(), 9)).decode("ascii")


def main() -> None:
    if not ARCHIVE.is_file():
        raise FileNotFoundError(ARCHIVE)
    payload = make_payload()
    output = RUNNER.replace("__PAYLOAD_B64__", payload)
    OUT.write_text(output, encoding="utf-8", newline="\n")
    print(f"Wrote {OUT} ({OUT.stat().st_size / 2**20:.2f} MiB)")


if __name__ == "__main__":
    main()
