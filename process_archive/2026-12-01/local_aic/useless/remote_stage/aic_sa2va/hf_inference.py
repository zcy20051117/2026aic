from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class PromptResult:
    text: str
    raw_logits: torch.Tensor
    generated_ids_sha256: str
    has_segmentation_token: bool


def _tensor_sha256(value: torch.Tensor | None) -> str:
    if value is None:
        return hashlib.sha256(b"").hexdigest()
    array = value.detach().cpu().contiguous().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def run_prompt_with_raw_logits(
    model: Any,
    *,
    image: Any,
    prompt: str,
    processor: Any,
    max_new_tokens: int = 64,
) -> PromptResult:
    """Run the official HF predict path while retaining pre-sigmoid mask logits."""
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    captured_logits: list[torch.Tensor] = []
    captured_ids: torch.Tensor | None = None
    grounding = model.grounding_encoder
    language_inference = grounding.language_embd_inference
    generate = model.model.generate

    def capture_language(*args: Any, **kwargs: Any) -> torch.Tensor:
        logits = language_inference(*args, **kwargs)
        captured_logits.append(logits)
        return logits

    def deterministic_generate(*args: Any, **kwargs: Any) -> Any:
        nonlocal captured_ids
        kwargs.pop("temperature", None)
        kwargs.pop("top_p", None)
        kwargs.pop("top_k", None)
        kwargs.update(
            {
                "do_sample": False,
                "num_beams": 1,
                "num_return_sequences": 1,
                "max_new_tokens": max_new_tokens,
            }
        )
        output = generate(*args, **kwargs)
        captured_ids = output.sequences.detach()
        return output

    grounding.language_embd_inference = capture_language
    model.model.generate = deterministic_generate
    try:
        output = model.predict_forward(
            image=image,
            text=prompt,
            tokenizer=getattr(processor, "tokenizer", None),
            processor=processor,
        )
    finally:
        grounding.language_embd_inference = language_inference
        model.model.generate = generate

    width, height = image.size
    if captured_logits:
        logits = torch.cat(captured_logits, dim=0)
        if logits.ndim == 4 and logits.shape[1] == 1:
            logits = logits[:, 0]
        if logits.ndim != 3:
            raise ValueError(f"unexpected SAM3 logits shape: {tuple(logits.shape)}")
        logits = F.interpolate(
            logits.unsqueeze(1).float(),
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )[:, 0]
        logits = logits.max(dim=0).values
        has_segmentation = True
    else:
        logits = torch.full((height, width), -30.0, device=model.device)
        has_segmentation = False
    return PromptResult(
        text=str(output["prediction"]),
        raw_logits=logits,
        generated_ids_sha256=_tensor_sha256(captured_ids),
        has_segmentation_token=has_segmentation,
    )
