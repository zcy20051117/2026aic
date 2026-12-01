from __future__ import annotations

import torch
from PIL import Image

from ..dinotxt_adapter import (
    PROMPT_TEMPLATES,
    build_transform,
    predict_whole,
    short_side_shape,
    sliding_windows,
)


class _FakeBackbone:
    patch_size = 16


class _FakeVisualModel:
    backbone = _FakeBackbone()

    def get_class_and_patch_tokens(self, images: torch.Tensor):
        batch, _, height, width = images.shape
        patch_count = (height // 16) * (width // 16)
        tokens = torch.arange(
            batch * patch_count * 4, dtype=images.dtype, device=images.device
        ).reshape(batch, patch_count, 4)
        return None, None, tokens


class _FakeModel:
    visual_model = _FakeVisualModel()


def test_official_prompt_templates_are_frozen() -> None:
    assert len(PROMPT_TEMPLATES) == 80
    assert PROMPT_TEMPLATES[0] == "a bad photo of a {0}."
    assert PROMPT_TEMPLATES[32] == "a photo of the {0}."
    assert PROMPT_TEMPLATES[-1] == "a tattoo of the {0}."


def test_short_side_shape_preserves_aspect_ratio() -> None:
    assert short_side_shape(1024, 1024, 512) == (512, 512)
    assert short_side_shape(1000, 2000, 500) == (500, 1000)
    assert short_side_shape(2000, 1000, 500) == (1000, 500)


def test_slide_grid_covers_512_square_with_official_geometry() -> None:
    assert sliding_windows(512, 512, side=384, stride=192) == [
        (0, 384, 0, 384),
        (0, 384, 128, 512),
        (128, 512, 0, 384),
        (128, 512, 128, 512),
    ]


def test_slide_grid_covers_every_pixel() -> None:
    windows = sliding_windows(517, 643, side=384, stride=192)
    counts = torch.zeros(517, 643, dtype=torch.int32)
    for y1, y2, x1, x2 in windows:
        counts[y1:y2, x1:x2] += 1
    assert torch.all(counts > 0)


def test_predict_whole_preserves_original_image_batch_dimension() -> None:
    images = torch.zeros(2, 3, 32, 32)
    text_features = torch.nn.functional.normalize(torch.ones(8, 4), dim=-1)

    logits = predict_whole(_FakeModel(), images, text_features)

    assert logits.shape == (2, 8, 2, 2)


def test_full_image_transform_preserves_1024_square() -> None:
    image = Image.new("RGB", (1024, 1024), (10, 20, 30))

    tensor = build_transform()(image)

    assert tensor.shape == (3, 1024, 1024)
