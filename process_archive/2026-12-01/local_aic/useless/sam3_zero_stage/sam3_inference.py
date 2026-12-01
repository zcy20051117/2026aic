"""Native SAM3 image-feature reuse and fixed prompt score-map construction."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def _to_numpy(value: Any) -> np.ndarray:
    candidate = value
    detach = getattr(candidate, "detach", None)
    if callable(detach):
        candidate = detach()
    # NumPy has no bfloat16 scalar type; official CUDA inference returns BF16
    # detector scores, so convert every tensor result to stable FP32 first.
    as_float = getattr(candidate, "float", None)
    if callable(as_float):
        candidate = as_float()
    cpu = getattr(candidate, "cpu", None)
    if callable(cpu):
        candidate = cpu()
    as_numpy = getattr(candidate, "numpy", None)
    if callable(as_numpy):
        candidate = as_numpy()
    return np.asarray(candidate, dtype=np.float32)


def aggregate_batched_prompt_outputs(masks: Any, scores: Any) -> np.ndarray:
    """Aggregate C x N candidate masks without collapsing the concept axis."""
    mask_array = _to_numpy(masks)
    score_array = _to_numpy(scores)
    if mask_array.ndim == 5 and mask_array.shape[2] == 1:
        mask_array = mask_array[:, :, 0]
    if mask_array.ndim != 4 or score_array.ndim != 2:
        raise ValueError(f"Expected CxNxHxW masks and CxN scores, got {mask_array.shape}, {score_array.shape}")
    if mask_array.shape[:2] != score_array.shape:
        raise ValueError(
            f"Class/candidate mismatch: masks {mask_array.shape}, scores {score_array.shape}"
        )
    if mask_array.shape[1] == 0:
        return np.zeros((mask_array.shape[0], *mask_array.shape[2:]), dtype=np.float32)
    return np.max(mask_array * score_array[:, :, None, None], axis=1).astype(np.float32, copy=False)


def batched_prompt_score_maps(model: Any, processor: Any, image: Any, prompts: Sequence[str]) -> np.ndarray:
    """Encode all text concepts once and ground them together against one image.

    This follows the official training collator's mapping: every concept maps to
    image 0 through ``img_ids``, while ``text_ids`` selects each entry from the
    single batched ``forward_text`` result.
    """
    if not prompts:
        raise ValueError("At least one prompt is required")
    import torch
    from sam3.model.data_misc import FindStage, interpolate

    state = processor.set_image(image)
    concept_count = len(prompts)
    text_outputs = model.backbone.forward_text(list(prompts), device=processor.device)
    state["backbone_out"].update(text_outputs)
    find_input = FindStage(
        img_ids=torch.zeros(concept_count, device=processor.device, dtype=torch.long),
        text_ids=torch.arange(concept_count, device=processor.device, dtype=torch.long),
        input_boxes=None,
        input_boxes_mask=None,
        input_boxes_label=None,
        input_points=None,
        input_points_mask=None,
    )
    outputs = model.forward_grounding(
        backbone_out=state["backbone_out"],
        find_input=find_input,
        find_target=None,
        geometric_prompt=model._get_dummy_prompt(num_prompts=concept_count),
    )
    probabilities = outputs["pred_logits"].sigmoid()
    presence = outputs["presence_logit_dec"].sigmoid().unsqueeze(1)
    scores = (probabilities * presence).squeeze(-1)
    masks = outputs["pred_masks"]
    if masks.ndim != 4 or scores.ndim != 2 or masks.shape[:2] != scores.shape:
        raise ValueError(f"Unexpected batched SAM3 outputs: masks={masks.shape}, scores={scores.shape}")

    height = int(state["original_height"])
    width = int(state["original_width"])
    class_maps: list[np.ndarray] = []
    for class_index in range(concept_count):
        keep = scores[class_index] > processor.confidence_threshold
        if not bool(keep.any()):
            class_maps.append(np.zeros((height, width), dtype=np.float32))
            continue
        class_masks = interpolate(
            masks[class_index, keep].unsqueeze(1),
            (height, width),
            mode="bilinear",
            align_corners=False,
        ).sigmoid()
        class_map = torch.amax(
            class_masks[:, 0].float() * scores[class_index, keep].float()[:, None, None],
            dim=0,
        )
        class_maps.append(_to_numpy(class_map))
    result = np.stack(class_maps, axis=0)
    if result.shape != (concept_count, height, width) or not np.isfinite(result).all():
        raise ValueError(f"Invalid batched prompt maps: {result.shape}")
    return result


def prompt_score_maps(processor: Any, image: Any, prompts: Sequence[str]) -> np.ndarray:
    """Create comparable maps from SAM3's native resized mask probabilities/scores.

    ``Sam3Processor.set_image`` produces backbone features once.  For each text
    prompt, its processor output already contains sigmoid-ed mask probabilities
    in ``masks_logits`` and sigmoid-ed detector/presence scores in ``scores``.
    This function deliberately does not apply another sigmoid or any GT-driven
    calibration; it uses the fixed pixelwise maximum of probability times score.
    """
    if not prompts:
        raise ValueError("At least one prompt is required")
    state = processor.set_image(image)
    class_maps: list[np.ndarray] = []
    output_shape: tuple[int, int] | None = None
    for prompt in prompts:
        state = processor.set_text_prompt(prompt, state)
        masks = _to_numpy(state["masks_logits"])
        scores = _to_numpy(state["scores"])
        if masks.ndim == 4 and masks.shape[1] == 1:
            masks = masks[:, 0]
        if masks.ndim != 3:
            raise ValueError(f"Expected N x 1 x H x W or N x H x W masks for {prompt!r}, got {masks.shape}")
        if scores.ndim != 1 or scores.shape[0] != masks.shape[0]:
            raise ValueError(f"Mask/score mismatch for {prompt!r}: {masks.shape} and {scores.shape}")
        if output_shape is None:
            output_shape = (int(masks.shape[1]), int(masks.shape[2]))
        elif output_shape != tuple(masks.shape[1:]):
            raise ValueError(f"Prompt {prompt!r} changed output shape from {output_shape} to {masks.shape[1:]}")
        if masks.shape[0] == 0:
            class_maps.append(np.zeros(output_shape, dtype=np.float32))
            continue
        class_maps.append(np.max(masks * scores[:, None, None], axis=0).astype(np.float32, copy=False))
    return np.stack(class_maps, axis=0)
