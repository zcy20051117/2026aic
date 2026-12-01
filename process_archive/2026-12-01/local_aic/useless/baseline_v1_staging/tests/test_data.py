import torch


def test_eight_targets_reconstruct_all_valid_pixels():
    from sam3_baseline_v1.data import build_eight_targets, reconstruct_labels

    gt = torch.tensor([[0, 1, 2], [8, 5, 0]], dtype=torch.uint8)
    targets, valid = build_eight_targets(gt)
    assert targets.shape == (8, 2, 3)
    assert valid.tolist() == [[False, True, True], [True, True, False]]
    assert targets[:, 0, 0].sum() == 0
    assert targets[0].sum() == 1
    assert targets[1].sum() == 1
    assert targets[4].sum() == 1
    assert targets[7].sum() == 1
    assert torch.equal(reconstruct_labels(targets, valid), gt)


def test_absent_classes_remain_zero_and_nearest_resize_preserves_binary_masks():
    from sam3_baseline_v1.data import build_eight_targets
    from sam3_baseline_v1.transforms import resize_targets_and_valid_mask

    targets, valid = build_eight_targets(torch.tensor([[1, 1], [0, 1]], dtype=torch.uint8))
    resized_targets, resized_valid = resize_targets_and_valid_mask(targets, valid, 4)
    assert resized_targets.shape == (8, 4, 4)
    assert resized_valid.shape == (4, 4)
    assert set(resized_targets.unique().tolist()) <= {0, 1}
    assert resized_targets[1:].sum() == 0
    assert resized_valid.sum() == 12
