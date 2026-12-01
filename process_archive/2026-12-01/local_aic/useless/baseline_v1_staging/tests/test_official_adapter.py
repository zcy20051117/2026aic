import torch


def test_aic_sample_collates_to_eight_official_semantic_queries():
    from sam3_baseline_v1.official_adapter import collate_aic_semantic_samples

    image = torch.zeros(3, 1024, 1024, dtype=torch.float32)
    gt = torch.zeros(1024, 1024, dtype=torch.uint8)
    gt[0, 0] = 1
    gt[32, 64] = 8

    batch = collate_aic_semantic_samples([(image, gt, "sample-1")])
    datapoint = batch["aic"]
    target = datapoint.find_targets[0]

    assert datapoint.img_batch.shape == (1, 3, 1008, 1008)
    assert datapoint.find_text_batch == [
        "background", "building", "road", "water", "barren land",
        "vegetation", "agricultural land", "vehicle",
    ]
    assert target.semantic_segments.shape == (8, 1008, 1008)
    assert target.valid_pixel_masks.shape == (8, 1008, 1008)
    assert target.valid_pixel_masks.dtype is torch.bool
    assert torch.equal(target.valid_pixel_masks[0], target.valid_pixel_masks[7])
    assert target.num_boxes.tolist() == [0] * 8
