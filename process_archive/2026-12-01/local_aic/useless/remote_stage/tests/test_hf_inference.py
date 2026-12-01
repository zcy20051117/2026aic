from __future__ import annotations

from types import SimpleNamespace

import torch
from PIL import Image

from aic_sa2va.hf_inference import run_prompt_with_raw_logits


class FakeGeneration:
    def __init__(self) -> None:
        self.kwargs = None

    def generate(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(sequences=torch.tensor([[1, 2, 3]]))


class FakeGrounding:
    def language_embd_inference(self, *args, **kwargs):
        return torch.tensor([[[[-2.0, 2.0], [1.0, -1.0]]]])


class FakeModel:
    device = torch.device("cpu")

    def __init__(self) -> None:
        self.model = FakeGeneration()
        self.grounding_encoder = FakeGrounding()

    def predict_forward(self, *, image, text, tokenizer, processor):
        self.model.generate(max_new_tokens=2048, do_sample=True, temperature=0.8, top_p=0.9)
        self.grounding_encoder.language_embd_inference(None)
        return {"prediction": "[SEG]."}


def test_adapter_captures_raw_logits_and_forces_greedy_generation() -> None:
    model = FakeModel()
    original_generate = model.model.generate
    original_language = model.grounding_encoder.language_embd_inference
    result = run_prompt_with_raw_logits(
        model,
        image=Image.new("RGB", (4, 4)),
        prompt="segment",
        processor=SimpleNamespace(tokenizer=object()),
        max_new_tokens=16,
    )

    assert result.raw_logits.shape == (4, 4)
    assert result.has_segmentation_token is True
    assert result.text == "[SEG]."
    assert model.model.kwargs == {
        "max_new_tokens": 16,
        "do_sample": False,
        "num_beams": 1,
        "num_return_sequences": 1,
    }
    assert model.model.generate == original_generate
    assert model.grounding_encoder.language_embd_inference == original_language
