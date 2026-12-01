import torch


def test_evaluator_excludes_ignore_and_computes_8_class_metrics():
    from sam3_baseline_v1.evaluator import AICMetricsAccumulator

    metric = AICMetricsAccumulator()
    pred = torch.tensor([[1, 2, 8], [3, 4, 5]], dtype=torch.uint8)
    gt = torch.tensor([[0, 2, 1], [3, 4, 5]], dtype=torch.uint8)
    metric.update(pred, gt)
    result = metric.summary()
    assert result["evaluated_pixels"] == 5
    assert result["pixel_accuracy"] == 0.8
    assert result["confusion_matrix"].shape == (8, 8)
    assert result["per_class_iou"].shape == (8,)
    assert 0 <= result["miou"] <= 1


def test_continuous_scores_resize_before_argmax_and_return_official_ids():
    from sam3_baseline_v1.evaluator import scores_to_official_ids

    scores = torch.full((8, 1, 1), -5.0)
    scores[3] = 5.0
    prediction = scores_to_official_ids(scores, (2, 2))
    assert prediction.shape == (2, 2)
    assert prediction.unique().tolist() == [4]
