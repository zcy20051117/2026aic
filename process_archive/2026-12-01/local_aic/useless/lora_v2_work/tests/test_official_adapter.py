import torch

from sam3_lora_v2.official_adapter import _datapoint
from sam3_lora_v2.prompt_protocol import PROMPT_RECORDS


def test_one_image_creates_eight_queries_for_one_batched_model_call():
    image = torch.zeros(3, 1024, 1024)
    target = (
        torch.tensor([[1, 2], [0, 8]], dtype=torch.uint8)
        .repeat_interleave(512, dim=0)
        .repeat_interleave(512, dim=1)
    )

    point, valid = _datapoint(image, target)

    assert len(point.images) == 1
    assert len(point.find_queries) == 8
    assert [query.query_text for query in point.find_queries] == [
        record.prompt for record in PROMPT_RECORDS
    ]
    assert [query.image_id for query in point.find_queries] == [0] * 8
    assert [
        query.inference_metadata.original_category_id for query in point.find_queries
    ] == list(range(1, 9))
    assert all(
        query.semantic_target.shape == (1008, 1008)
        for query in point.find_queries
    )
    assert valid.shape == (1008, 1008)
