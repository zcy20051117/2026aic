from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from aic_sa2va.pretrained import (
    build_qwen_view,
    load_hf_auxiliary_weights,
    map_hf_key_to_official,
)


def test_hf_keys_map_to_official_training_names() -> None:
    assert map_hf_key_to_official("model.language_model.layers.0.weight") is None
    assert map_hf_key_to_official("grounding_encoder.sam2_model.x") == "grounding_encoder.sam2_model.x"
    assert map_hf_key_to_official("text_hidden_fcs.0.weight") == "text_hidden_fcs.0.weight"
    assert map_hf_key_to_official(
        "grounding_encoder.sam2_model.maskmem_backbone.fuser.layers.0.g_weight"
    ) == "grounding_encoder.sam2_model.maskmem_backbone.fuser.layers.0.gamma"


def test_qwen_view_filters_index_and_rewrites_config(tmp_path: Path) -> None:
    snapshot = tmp_path / "snapshot"
    view = tmp_path / "qwen_view"
    snapshot.mkdir()
    (snapshot / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Sa2VAChatModelQwen"],
                "auto_map": {"AutoModel": "custom.Model"},
                "model_type": "sa2va_chat",
                "text_config": {"model_type": "qwen3_vl_text"},
                "vision_config": {"model_type": "qwen3_vl"},
            }
        ),
        encoding="utf-8",
    )
    (snapshot / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 10},
                "weight_map": {
                    "model.language_model.weight": "model-1.safetensors",
                    "grounding_encoder.weight": "model-2.safetensors",
                },
            }
        ),
        encoding="utf-8",
    )
    for name in ("model-1.safetensors", "model-2.safetensors", "tokenizer.json"):
        (snapshot / name).write_bytes(b"x")

    result = build_qwen_view(snapshot, view)

    config = json.loads((view / "config.json").read_text(encoding="utf-8"))
    assert config["model_type"] == "qwen3_vl"
    assert config["architectures"] == ["Qwen3VLForConditionalGeneration"]
    assert "auto_map" not in config
    assert not (view / "model.safetensors.index.json").exists()
    assert not (view / "model-1.safetensors").exists()
    assert not (view / "model-2.safetensors").exists()
    assert (view / "tokenizer.json").exists()
    assert result["qwen_weight_count"] == 1
    assert result["qwen_shard_count"] == 1


def test_auxiliary_loader_streams_only_grounding_and_bridge(tmp_path: Path) -> None:
    class TinyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.grounding_encoder = torch.nn.Linear(1, 1, bias=False)
            self.text_hidden_fcs = torch.nn.Linear(1, 1, bias=False)

    shard = tmp_path / "model-1.safetensors"
    save_file(
        {
            "model.language_model.weight": torch.tensor([[99.0]]),
            "grounding_encoder.weight": torch.tensor([[2.0]]),
            "text_hidden_fcs.weight": torch.tensor([[3.0]]),
        },
        shard,
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.language_model.weight": shard.name,
                    "grounding_encoder.weight": shard.name,
                    "text_hidden_fcs.weight": shard.name,
                }
            }
        ),
        encoding="utf-8",
    )
    model = TinyModel()

    report = load_hf_auxiliary_weights(model, tmp_path)

    assert model.grounding_encoder.weight.item() == 2.0
    assert model.text_hidden_fcs.weight.item() == 3.0
    assert report["loaded_tensors"] == 2
