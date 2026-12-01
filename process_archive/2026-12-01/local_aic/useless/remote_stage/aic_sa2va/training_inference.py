from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .hf_inference import PromptResult


def extract_seg_hidden_states(generate_output: Any, *, seg_token_id: int) -> torch.Tensor:
    last_layer_steps = [step[-1][0] for step in generate_output.hidden_states]
    hidden = torch.cat(last_layer_steps, dim=0)
    output_ids = generate_output.sequences[0][:-1]
    output_length = len(output_ids)
    return hidden[-output_length:][output_ids == seg_token_id]


def _sha256_tensor(value: torch.Tensor) -> str:
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def run_training_model_prompt(
    model: Any,
    *,
    image: Any,
    prompt: str,
    processor: Any,
    max_new_tokens: int = 64,
) -> PromptResult:
    """Deterministic prompt inference through the trainable official source model."""
    from qwen_vl_utils import process_vision_info

    device = next(model.parameters()).device
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
        min_pixels=512 * 28 * 28,
        max_pixels=2048 * 28 * 28,
    ).to(device)
    if "pixel_values" in inputs:
        inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
    with torch.autocast(
        device_type="cuda",
        dtype=torch.bfloat16,
        enabled=device.type == "cuda",
    ):
        generated = model.mllm.model.generate(
            **inputs,
            do_sample=False,
            num_beams=1,
            num_return_sequences=1,
            max_new_tokens=max_new_tokens,
            output_hidden_states=True,
            return_dict_in_generate=True,
        )
        trimmed = [
            output_ids[len(input_ids):]
            for input_ids, output_ids in zip(inputs.input_ids, generated.sequences)
        ]
        decoded = processor.batch_decode(trimmed, skip_special_tokens=False)[0].strip()
        seg_hidden = extract_seg_hidden_states(generated, seg_token_id=model.seg_token_idx)
        width, height = image.size
        if len(seg_hidden) == 0:
            logits = torch.full((height, width), -30.0, device=device)
            has_segmentation = False
        else:
            language_embeddings = model.text_hidden_fcs(seg_hidden)
            resized = np.asarray(image.resize((model.grounding_img_size, model.grounding_img_size)))
            grounding_pixels = torch.from_numpy(resized).permute(2, 0, 1).contiguous().to(device)
            grounding_pixels = model.grounding_encoder.preprocess_image(grounding_pixels)
            grounding_pixels = grounding_pixels.unsqueeze(0).to(model.torch_dtype)
            sam_states = model.grounding_encoder.get_sam2_embeddings(grounding_pixels)
            pred_masks = model.grounding_encoder.inject_language_embd(
                sam_states,
                language_embeddings[:, None],
                nf_nobj=(1, len(language_embeddings)),
            ).flatten(0, 1)
            if pred_masks.ndim == 4 and pred_masks.shape[1] == 1:
                pred_masks = pred_masks[:, 0]
            logits = F.interpolate(
                pred_masks.unsqueeze(1).float(),
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )[:, 0].max(dim=0).values
            has_segmentation = True
    return PromptResult(
        text=decoded,
        raw_logits=logits,
        generated_ids_sha256=_sha256_tensor(generated.sequences),
        has_segmentation_token=has_segmentation,
    )
