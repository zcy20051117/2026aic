from pathlib import Path

import pytest
import torch

from sam3_lora_v2.checkpoints import adapter_state_dict, load_adapter, save_adapter
from sam3_lora_v2.injection import freeze_base_parameters, inject_seven_module_lora
from sam3_lora_v2.model_introspection import scan_non_backbone
from test_injection import SyntheticSAM3


def prepared_model():
    model = SyntheticSAM3()
    metadata = inject_seven_module_lora(model, scan_non_backbone(model))
    freeze_base_parameters(model)
    return model, metadata


def test_adapter_round_trip_restores_exact_named_tensors(tmp_path: Path):
    model, metadata = prepared_model()
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.data.uniform_(-0.1, 0.1)
    destination = tmp_path / "adapter.pt"
    hashes = {"base": "abc", "split": "def"}

    save_adapter(destination, model, metadata, hashes=hashes, epoch=3, metric=0.25)
    restored, restored_metadata = prepared_model()
    payload = load_adapter(destination, restored, expected_hashes=hashes)

    assert payload["epoch"] == 3
    assert payload["metric"] == pytest.approx(0.25)
    assert payload["targets"] == metadata == restored_metadata
    for name, value in adapter_state_dict(model).items():
        assert torch.equal(value, adapter_state_dict(restored)[name])


def test_adapter_load_rejects_hash_mismatch(tmp_path: Path):
    model, metadata = prepared_model()
    destination = tmp_path / "adapter.pt"
    save_adapter(destination, model, metadata, hashes={"base": "abc"}, epoch=0, metric=0.0)
    restored, _ = prepared_model()

    with pytest.raises(RuntimeError, match="hash"):
        load_adapter(destination, restored, expected_hashes={"base": "different"})
