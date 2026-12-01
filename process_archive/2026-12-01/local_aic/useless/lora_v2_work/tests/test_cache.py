import torch
from torch import nn

from sam3_lora_v2.cache import CachedTrunkController, cast_feature_tree, combine_feature_records
from test_frozen_backbone import TinyModel


def test_cast_feature_tree_preserves_structure_and_uses_bfloat16():
    source = [torch.randn(1, 3, 2, 2), {"mask": torch.ones(1, 2, dtype=torch.bool)}]
    converted = cast_feature_tree(source)

    assert isinstance(converted, list)
    assert converted[0].dtype == torch.bfloat16
    assert converted[1]["mask"].dtype == torch.bool
    assert converted[0].device.type == "cpu"


def test_combine_feature_records_concatenates_tensor_batch_dimension():
    records = [
        [torch.full((1, 2, 2), 1.0, dtype=torch.bfloat16)],
        [torch.full((1, 2, 2), 2.0, dtype=torch.bfloat16)],
    ]
    combined = combine_feature_records(records, torch.device("cpu"))

    assert combined[0].shape == (2, 2, 2)
    assert combined[0][:1].eq(1).all()
    assert combined[0][1:].eq(2).all()


def test_cached_trunk_controller_ignores_images_and_restores_live_forward():
    model = TinyModel().eval()
    trunk = model.backbone.vision_backbone.trunk
    inputs = torch.randn(2, 3)
    expected_live = trunk(inputs)
    controller = CachedTrunkController(trunk)
    cached = torch.full((2, 3), 7.0)

    controller.set_output(cached)
    assert torch.equal(trunk(torch.randn(2, 3)), cached)
    controller.restore()
    assert torch.equal(trunk(inputs), expected_live)
