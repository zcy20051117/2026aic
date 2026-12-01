"""V2-owned SAM3 dataclass adapter for direct eight-query AIC semantics."""
from __future__ import annotations
from collections.abc import Sequence
import torch
import torch.nn.functional as F
from sam3.train.data.collator import collate_fn_api
from sam3.train.data.sam3_image_dataset import Datapoint, FindQueryLoaded, Image, InferenceMetadata
from .constants import SAM3_INPUT_SIZE
from .data import build_eight_targets
from .prompt_protocol import PROMPT_RECORDS
from .transforms import normalize_image, resize_targets_and_valid_mask


def _datapoint(image: torch.Tensor, gt: torch.Tensor):
    if image.shape != (3, 1024, 1024) or gt.shape != (1024, 1024): raise ValueError('AIC samples must be 1024 RGB/GT')
    targets, valid = build_eight_targets(gt.cpu()); targets, valid = resize_targets_and_valid_mask(targets, valid, SAM3_INPUT_SIZE)
    image = normalize_image(F.interpolate(image.cpu()[None], size=(SAM3_INPUT_SIZE, SAM3_INPUT_SIZE), mode='bilinear', align_corners=False)[0].contiguous())
    queries = []
    for record, target in zip(PROMPT_RECORDS, targets, strict=True):
        meta = InferenceMetadata(coco_image_id=record.internal_id, original_image_id=record.internal_id, original_category_id=record.official_id, original_size=(1024,1024), object_id=record.internal_id, frame_index=0)
        queries.append(FindQueryLoaded(query_text=record.prompt, image_id=0, object_ids_output=[], is_exhaustive=True, semantic_target=target.bool(), is_pixel_exhaustive=True, inference_metadata=meta))
    return Datapoint(find_queries=queries, images=[Image(data=image, objects=[], size=(SAM3_INPUT_SIZE,SAM3_INPUT_SIZE))]), valid


def collate_aic_semantic_samples(samples: Sequence[tuple[torch.Tensor, torch.Tensor, str]], dict_key='aic'):
    points, masks = [], []
    for image, gt, _ in samples:
        point, valid = _datapoint(image, gt); points.append(point); masks.extend([valid]*len(PROMPT_RECORDS))
    batch = collate_fn_api(points, dict_key=dict_key, with_seg_masks=False, repeats=0)
    batch[dict_key].find_targets[0].valid_pixel_masks = torch.stack(masks).bool(); return batch


def move_aic_batch_to_device(batch, device, dict_key='aic'):
    point=batch[dict_key]; point.img_batch=point.img_batch.to(device,non_blocking=True)
    for stage in point.find_inputs:
        for field in ('img_ids','text_ids','input_boxes','input_boxes_mask','input_boxes_label','input_points','input_points_mask'):
            setattr(stage,field,getattr(stage,field).to(device,non_blocking=True))
    for target in point.find_targets:
        for field in ('num_boxes','boxes','boxes_padded','repeated_boxes','semantic_segments','is_exhaustive','object_ids','object_ids_padded','valid_pixel_masks'):
            value=getattr(target,field,None)
            if value is not None:setattr(target,field,value.to(device,non_blocking=True))
    return batch


def backconvert_aic_target(model, batched_target):
    target=model.back_convert(batched_target); target['valid_pixel_masks']=batched_target.valid_pixel_masks; return target
