"""Official SAM3 batch dataclasses with direct AIC semantic queries."""
from __future__ import annotations
from collections.abc import Sequence
import torch
import torch.nn.functional as F
from sam3.train.data.collator import collate_fn_api
from sam3.train.data.sam3_image_dataset import Datapoint, FindQueryLoaded, Image, InferenceMetadata
from .constants import INPUT_SIZE, PROMPTS
from .data import build_eight_targets
from .transforms import normalize_image, resize_targets_and_valid_mask


def _make_datapoint(image: torch.Tensor, gt: torch.Tensor):
    if image.shape != (3, 1024, 1024) or gt.shape != (1024, 1024):
        raise ValueError("AIC inputs must be RGB/GT at 1024 square")
    targets, valid = build_eight_targets(gt.cpu())
    targets, valid = resize_targets_and_valid_mask(targets, valid, INPUT_SIZE)
    image = F.interpolate(image.cpu()[None], size=(INPUT_SIZE, INPUT_SIZE), mode="bilinear", align_corners=False)[0]
    image = normalize_image(image.contiguous())
    metadata, queries = [], []
    for i, (prompt, target) in enumerate(zip(PROMPTS, targets, strict=True)):
        m = InferenceMetadata(coco_image_id=i, original_image_id=i, original_category_id=i+1,
                              original_size=(1024, 1024), object_id=i, frame_index=0)
        metadata.append(m)
        queries.append(FindQueryLoaded(query_text=prompt, image_id=0, object_ids_output=[], is_exhaustive=True,
                       semantic_target=target.bool(), is_pixel_exhaustive=True, inference_metadata=m))
    return Datapoint(find_queries=queries, images=[Image(data=image, objects=[], size=(INPUT_SIZE, INPUT_SIZE))]), valid


def collate_aic_semantic_samples(samples: Sequence[tuple[torch.Tensor, torch.Tensor, str]], dict_key="aic"):
    datapoints, masks = [], []
    for image, gt, _ in samples:
        datapoint, valid = _make_datapoint(image, gt)
        datapoints.append(datapoint); masks.extend([valid] * len(PROMPTS))
    batch = collate_fn_api(datapoints, dict_key=dict_key, with_seg_masks=False, repeats=0)
    batch[dict_key].find_targets[0].valid_pixel_masks = torch.stack(masks).bool()
    return batch


def move_aic_batch_to_device(batch, device, dict_key="aic"):
    datapoint = batch[dict_key]
    datapoint.img_batch = datapoint.img_batch.to(device, non_blocking=True)
    for stage in datapoint.find_inputs:
        for field in ("img_ids", "text_ids", "input_boxes", "input_boxes_mask", "input_boxes_label", "input_points", "input_points_mask"):
            setattr(stage, field, getattr(stage, field).to(device, non_blocking=True))
    for target in datapoint.find_targets:
        for field in ("num_boxes", "boxes", "boxes_padded", "repeated_boxes", "semantic_segments", "is_exhaustive", "object_ids", "object_ids_padded", "valid_pixel_masks"):
            value = getattr(target, field, None)
            if value is not None: setattr(target, field, value.to(device, non_blocking=True))
    return batch


def backconvert_aic_target(model, batched_target):
    target = model.back_convert(batched_target)
    target["valid_pixel_masks"] = batched_target.valid_pixel_masks
    return target
