"""AIC raster labels expressed through SAM3's public training dataclasses.

This adapter deliberately creates no instances or boxes.  It supplies eight
semantic text queries per image and carries the AIC Ignore validity mask beside
the official ``BatchedFindTarget`` so the local criterion can mask reductions.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F

from sam3.train.data.collator import collate_fn_api
from sam3.train.data.sam3_image_dataset import (
    Datapoint,
    FindQueryLoaded,
    Image,
    InferenceMetadata,
)

from .constants import INPUT_SIZE, PROMPTS
from .data import build_eight_targets
from .transforms import normalize_image, resize_targets_and_valid_mask


def _resize_image(image: torch.Tensor) -> torch.Tensor:
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError("image must be a CHW RGB tensor")
    if not torch.is_floating_point(image):
        raise TypeError("image must be float in [0, 1]")
    if image.shape[-2:] != (1024, 1024):
        raise ValueError("baseline source images must be 1024x1024")
    if not torch.isfinite(image).all() or image.min() < 0 or image.max() > 1:
        raise ValueError("image values must be finite and in [0, 1]")
    return F.interpolate(
        image.unsqueeze(0), size=(INPUT_SIZE, INPUT_SIZE), mode="bilinear", align_corners=False
    ).squeeze(0)


def _make_datapoint(image: torch.Tensor, gt: torch.Tensor, sample_id: str) -> tuple[Datapoint, torch.Tensor]:
    if gt.shape != (1024, 1024):
        raise ValueError("baseline source labels must be 1024x1024")
    targets, valid = build_eight_targets(gt.cpu())
    targets, valid = resize_targets_and_valid_mask(targets, valid, INPUT_SIZE)
    image = normalize_image(_resize_image(image.cpu()).contiguous())
    metadata = []
    queries = []
    for query_id, (prompt, semantic_target) in enumerate(zip(PROMPTS, targets, strict=True)):
        metadata.append(
            InferenceMetadata(
                coco_image_id=query_id,
                original_image_id=query_id,
                original_category_id=query_id + 1,
                original_size=(1024, 1024),
                object_id=query_id,
                frame_index=0,
            )
        )
        queries.append(
            FindQueryLoaded(
                query_text=prompt,
                image_id=0,
                object_ids_output=[],
                is_exhaustive=True,
                semantic_target=semantic_target.bool(),
                is_pixel_exhaustive=True,
                inference_metadata=metadata[-1],
            )
        )
    return Datapoint(find_queries=queries, images=[Image(data=image, objects=[], size=(INPUT_SIZE, INPUT_SIZE))]), valid


def collate_aic_semantic_samples(
    samples: Sequence[tuple[torch.Tensor, torch.Tensor, str]], dict_key: str = "aic"
) -> dict[str, object]:
    """Collate ``(RGB[0,1], official-GT, id)`` samples using SAM3's collator."""
    if not samples:
        raise ValueError("at least one sample is required")
    datapoints: list[Datapoint] = []
    query_valid_masks: list[torch.Tensor] = []
    for image, gt, sample_id in samples:
        datapoint, valid = _make_datapoint(image, gt, str(sample_id))
        datapoints.append(datapoint)
        query_valid_masks.extend([valid] * len(PROMPTS))
    batch = collate_fn_api(datapoints, dict_key=dict_key, with_seg_masks=False, repeats=0)
    target = batch[dict_key].find_targets[0]
    # SAM3's dataclass is intentionally open; this external field avoids changes
    # to the official source while remaining aligned to semantic query order.
    target.valid_pixel_masks = torch.stack(query_valid_masks, dim=0).bool()
    return batch


def move_aic_batch_to_device(batch: dict[str, object], device: torch.device | str, dict_key: str = "aic") -> dict[str, object]:
    """Move the official batch plus the external validity tensor to ``device``."""
    datapoint = batch[dict_key]
    datapoint.img_batch = datapoint.img_batch.to(device, non_blocking=True)
    for stage in datapoint.find_inputs:
        for field_name in ("img_ids", "text_ids", "input_boxes", "input_boxes_mask", "input_boxes_label", "input_points", "input_points_mask"):
            setattr(stage, field_name, getattr(stage, field_name).to(device, non_blocking=True))
    for target in datapoint.find_targets:
        for field_name in ("num_boxes", "boxes", "boxes_padded", "repeated_boxes", "semantic_segments", "is_exhaustive", "object_ids", "object_ids_padded", "valid_pixel_masks"):
            value = getattr(target, field_name, None)
            if value is not None:
                setattr(target, field_name, value.to(device, non_blocking=True))
    return batch


def backconvert_aic_target(model: object, batched_target: object) -> dict[str, torch.Tensor]:
    """Use SAM3's target conversion and append our external valid-pixel field."""
    target = model.back_convert(batched_target)
    target["valid_pixel_masks"] = batched_target.valid_pixel_masks
    return target
