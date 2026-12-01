from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor


PROMPT_TEMPLATES = (
    "a bad photo of a {0}.",
    "a photo of many {0}.",
    "a sculpture of a {0}.",
    "a photo of the hard to see {0}.",
    "a low resolution photo of the {0}.",
    "a rendering of a {0}.",
    "graffiti of a {0}.",
    "a bad photo of the {0}.",
    "a cropped photo of the {0}.",
    "a tattoo of a {0}.",
    "the embroidered {0}.",
    "a photo of a hard to see {0}.",
    "a bright photo of a {0}.",
    "a photo of a clean {0}.",
    "a photo of a dirty {0}.",
    "a dark photo of the {0}.",
    "a drawing of a {0}.",
    "a photo of my {0}.",
    "the plastic {0}.",
    "a photo of the cool {0}.",
    "a close-up photo of a {0}.",
    "a black and white photo of the {0}.",
    "a painting of the {0}.",
    "a painting of a {0}.",
    "a pixelated photo of the {0}.",
    "a sculpture of the {0}.",
    "a bright photo of the {0}.",
    "a cropped photo of a {0}.",
    "a plastic {0}.",
    "a photo of the dirty {0}.",
    "a jpeg corrupted photo of a {0}.",
    "a blurry photo of the {0}.",
    "a photo of the {0}.",
    "a good photo of the {0}.",
    "a rendering of the {0}.",
    "a {0} in a video game.",
    "a photo of one {0}.",
    "a doodle of a {0}.",
    "a close-up photo of the {0}.",
    "a photo of a {0}.",
    "the origami {0}.",
    "the {0} in a video game.",
    "a sketch of a {0}.",
    "a doodle of the {0}.",
    "a origami {0}.",
    "a low resolution photo of a {0}.",
    "the toy {0}.",
    "a rendition of the {0}.",
    "a photo of the clean {0}.",
    "a photo of a large {0}.",
    "a rendition of a {0}.",
    "a photo of a nice {0}.",
    "a photo of a weird {0}.",
    "a blurry photo of a {0}.",
    "a cartoon {0}.",
    "art of a {0}.",
    "a sketch of the {0}.",
    "a embroidered {0}.",
    "a pixelated photo of a {0}.",
    "itap of the {0}.",
    "a jpeg corrupted photo of the {0}.",
    "a good photo of a {0}.",
    "a plushie {0}.",
    "a photo of the nice {0}.",
    "a photo of the small {0}.",
    "a photo of the weird {0}.",
    "the cartoon {0}.",
    "art of the {0}.",
    "a drawing of the {0}.",
    "a photo of the large {0}.",
    "a black and white photo of a {0}.",
    "the plushie {0}.",
    "a dark photo of a {0}.",
    "itap of a {0}.",
    "graffiti of the {0}.",
    "a toy {0}.",
    "itap of my {0}.",
    "a photo of a cool {0}.",
    "a photo of a small {0}.",
    "a tattoo of the {0}.",
)


def short_side_shape(height: int, width: int, size: int) -> tuple[int, int]:
    if min(height, width, size) <= 0:
        raise ValueError("Image dimensions and resize must be positive")
    if width < height:
        return int(size * height / width), size
    return size, int(size * width / height)


def sliding_windows(height: int, width: int, side: int, stride: int) -> list[tuple[int, int, int, int]]:
    if min(height, width, side, stride) <= 0:
        raise ValueError("Sliding-window dimensions must be positive")
    h_grids = max(height - side + stride - 1, 0) // stride + 1
    w_grids = max(width - side + stride - 1, 0) // stride + 1
    windows: list[tuple[int, int, int, int]] = []
    for i in range(h_grids):
        for j in range(w_grids):
            y1 = i * stride
            x1 = j * stride
            y2 = min(y1 + side, height)
            x2 = min(x1 + side, width)
            y1 = max(y2 - side, 0)
            x1 = max(x2 - side, 0)
            windows.append((y1, y2, x1, x2))
    return windows


def build_transform() -> Callable:
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)

    def transform(image) -> Tensor:
        array = np.asarray(image, dtype=np.float32)
        if array.ndim != 3 or array.shape[2] != 3:
            raise ValueError(f"Expected RGB image array, got {array.shape}")
        tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous().div_(255.0)
        return (tensor - mean) / std

    return transform


def encode_image(model, img: Tensor) -> tuple[Tensor | None, Tensor]:
    batch, _, height, width = img.shape
    patch = int(model.visual_model.backbone.patch_size)
    new_height = math.ceil(height / patch) * patch
    new_width = math.ceil(width / patch) * patch
    if (height, width) != (new_height, new_width):
        img = F.interpolate(img, size=(new_height, new_width), mode="bicubic", align_corners=False)
    _, _, height, width = img.shape
    _, _, patch_tokens = model.visual_model.get_class_and_patch_tokens(img)
    blocks_patches = patch_tokens.reshape(batch, height // patch, width // patch, -1).contiguous()
    return None, blocks_patches


def predict_whole(model, img: Tensor, text_features: Tensor) -> Tensor:
    if img.ndim != 4:
        raise ValueError(f"Expected batched image tensor [B,C,H,W], got {tuple(img.shape)}")
    _, blocks_features = encode_image(model, img)
    blocks_features = F.normalize(blocks_features, p=2, dim=-1)
    return torch.einsum("cd,bhwd->bchw", text_features, blocks_features)


def predict_slide(model, img: Tensor, text_features: Tensor, side: int, stride: int) -> Tensor:
    _, height, width = img.shape
    probs = torch.zeros(
        (text_features.shape[0], height, width), device=img.device, dtype=torch.float32
    )
    counts = torch.zeros((height, width), device=img.device, dtype=torch.float32)
    for y1, y2, x1, x2 in sliding_windows(height, width, side, stride):
        image_window = img[:, y1:y2, x1:x2]
        cosine = predict_whole(model, image_window.unsqueeze(0), text_features).squeeze(0)
        cosine = F.interpolate(
            cosine.unsqueeze(0),
            size=image_window.shape[1:],
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
        probs[:, y1:y2, x1:x2] += cosine.softmax(dim=0).float()
        counts[y1:y2, x1:x2] += 1
    if torch.any(counts == 0):
        raise RuntimeError("Sliding-window inference left uncovered pixels")
    return probs / counts.unsqueeze(0)


def encode_text_features(
    model,
    tokenizer: Callable[[Sequence[str]], Tensor],
    class_names: Sequence[str],
    device: str,
) -> Tensor:
    features = []
    with torch.inference_mode():
        for class_name in class_names:
            text = [template.format(class_name) for template in PROMPT_TEMPLATES]
            tokens = tokenizer(text).to(device, non_blocking=True)
            encoded = model.encode_text(tokens)
            encoded = encoded[:, encoded.shape[1] // 2 :]
            encoded = F.normalize(encoded, p=2, dim=-1)
            encoded = F.normalize(encoded.mean(dim=0), p=2, dim=-1)
            features.append(encoded)
    return torch.stack(features)


def _prepare_hub_cache(cache_dir: Path, weight_paths: Sequence[Path]) -> None:
    hub_dir = Path(cache_dir).resolve()
    checkpoints = hub_dir / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    torch.hub.set_dir(str(hub_dir))
    for source in weight_paths:
        destination = checkpoints / source.name
        if destination.exists() or destination.is_symlink():
            if destination.resolve() != source.resolve():
                raise FileExistsError(f"Unexpected cached checkpoint: {destination}")
            continue
        try:
            destination.symlink_to(source.resolve())
        except OSError:
            os.link(source.resolve(), destination)


def load_official_dinotxt(
    repo: Path,
    backbone_weights: Path,
    dinotxt_weights: Path,
    bpe_path: Path,
    cache_dir: Path,
    device: str,
):
    repo = Path(repo).resolve()
    _prepare_hub_cache(Path(cache_dir), [Path(backbone_weights), Path(dinotxt_weights)])
    repo_text = str(repo)
    if repo_text not in sys.path:
        sys.path.insert(0, repo_text)
    from dinov3.hub.dinotxt import dinov3_vitl16_dinotxt_tet1280d20h24l

    model, tokenizer = dinov3_vitl16_dinotxt_tet1280d20h24l(
        weights=str(Path(dinotxt_weights).resolve()),
        backbone_weights=str(Path(backbone_weights).resolve()),
        bpe_path_or_url=str(Path(bpe_path).resolve()),
        check_hash=True,
    )
    model.requires_grad_(False)
    model.eval()
    model.to(device, non_blocking=True)
    return model, tokenizer.tokenize
