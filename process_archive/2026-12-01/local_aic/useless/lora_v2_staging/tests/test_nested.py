from collections import namedtuple

import torch

from sam3_lora_v2.nested import detach_nested


def test_detach_nested_preserves_layout_dtype_devices_and_container_types():
    source = torch.arange(6, dtype=torch.float64).reshape(2, 3).requires_grad_()
    source_t = source.t()
    value = {
        "tensor": source,
        "items": [source_t, ("unchanged", 7)],
        "none": None,
    }

    detached = detach_nested(value)

    assert list(detached) == ["tensor", "items", "none"]
    assert isinstance(detached, dict)
    assert isinstance(detached["items"], list)
    assert isinstance(detached["items"][1], tuple)
    assert detached["items"][1] == ("unchanged", 7)
    assert detached["none"] is None
    for original, result in ((source, detached["tensor"]), (source_t, detached["items"][0])):
        assert result is not original
        assert not result.requires_grad
        assert result.dtype == original.dtype
        assert result.device == original.device
        assert result.shape == original.shape
        assert result.stride() == original.stride()
        assert torch.equal(result, original)


def test_detach_nested_preserves_reconstructible_namedtuple_outputs():
    ModelOutput = namedtuple("ModelOutput", ("features", "metadata"))
    source = torch.randn(2, 3, requires_grad=True)
    value = ModelOutput(features=source, metadata={"stage": "neck"})

    detached = detach_nested(value)

    assert isinstance(detached, ModelOutput)
    assert detached.metadata == {"stage": "neck"}
    assert isinstance(detached.features, torch.Tensor)
    assert not isinstance(detached.features, torch.nn.Parameter)
    assert not detached.features.requires_grad
    assert torch.equal(detached.features, source)


def test_detach_nested_turns_parameters_into_plain_detached_tensors():
    parameter = torch.nn.Parameter(torch.ones(2), requires_grad=True)

    detached = detach_nested(parameter)

    assert type(detached) is torch.Tensor
    assert not detached.requires_grad
    assert torch.equal(detached, parameter)
