import pytest
import torch

from scripts.export_test2_fusion import encode_top_two


def test_encode_top_two_preserves_winner_and_records_runner_up():
    scores = torch.zeros((1, 8, 1, 2), dtype=torch.float32)
    scores[0, 4, 0, 0] = 6
    scores[0, 2, 0, 0] = 3
    scores[0, 1, 0, 0] = 1
    scores[0, 0, 0, 1] = 9
    scores[0, 1, 0, 1] = 1

    mask, confidence, second_class, second_confidence = encode_top_two(scores)

    assert mask.dtype == torch.uint8
    assert mask.tolist() == [[[5, 1]]]
    assert confidence.tolist() == [[[153, 230]]]
    assert second_class.tolist() == [[[3, 2]]]
    assert second_confidence.tolist() == [[[76, 26]]]


def test_encode_top_two_rejects_missing_evidence():
    with pytest.raises(ValueError, match="positive"):
        encode_top_two(torch.zeros((1, 8, 1, 1)))
