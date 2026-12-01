from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from .. import evaluate_zero
from ..evaluate_zero import (
    assert_metrics_consistent,
    deterministic_sample_indices,
    resolve_output,
    validate_logits,
    write_feasibility_report,
)


def test_batch_indices_includes_final_partial_batch() -> None:
    assert list(evaluate_zero.batch_indices(10, 4)) == [range(0, 4), range(4, 8), range(8, 10)]


@pytest.mark.parametrize("total,batch_size", [(0, 4), (8, 0), (-1, 4), (8, -1)])
def test_batch_indices_rejects_nonpositive_sizes(total: int, batch_size: int) -> None:
    with pytest.raises(ValueError, match="positive"):
        list(evaluate_zero.batch_indices(total, batch_size))


def test_running_progress_uses_accumulated_confusion_matrix() -> None:
    cm = np.eye(8, dtype=np.int64)

    def metric_callback(received: np.ndarray) -> dict:
        np.testing.assert_array_equal(received, cm)
        return {"miou": 0.625, "pixel_accuracy": 0.875}

    assert evaluate_zero.running_progress(cm, metric_callback) == {
        "miou": 0.625,
        "pixel_accuracy": 0.875,
    }


def test_class_progress_reports_when_batch_crosses_interval_or_finishes() -> None:
    assert evaluate_zero.should_report_class_metrics(48, 52, total=1399, interval=50)
    assert not evaluate_zero.should_report_class_metrics(52, 56, total=1399, interval=50)
    assert evaluate_zero.should_report_class_metrics(1396, 1399, total=1399, interval=50)


def test_formal_output_is_fixed_inside_output_root(tmp_path: Path) -> None:
    output = resolve_output("formal", tmp_path, requested=None, limit=8)
    assert output == (tmp_path / "dinov3_vitl16_zero_v2_full1024_b4").resolve()


def test_formal_output_rejects_override(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="fixed"):
        resolve_output("formal", tmp_path, requested=tmp_path / "other", limit=8)


def test_smoke_output_must_remain_below_root(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="outside"):
        resolve_output("smoke", tmp_path, requested=tmp_path.parent / "escape", limit=8)


def test_smoke_output_records_full_image_protocol_and_batch(tmp_path: Path) -> None:
    output = resolve_output("smoke", tmp_path, requested=None, limit=8, batch_size=4)
    assert output == (tmp_path / "smoke_8_full1024_b4").resolve()


def test_resolve_batch_size_prefers_cli_and_rejects_nonpositive() -> None:
    config = {"inference": {"batch_size": 4}}
    assert evaluate_zero.resolve_batch_size(config, None) == 4
    assert evaluate_zero.resolve_batch_size(config, 2) == 2
    with pytest.raises(ValueError, match="positive"):
        evaluate_zero.resolve_batch_size(config, 0)


def test_metrics_require_arithmetic_mean_of_eight_iou() -> None:
    payload = {"per_class_iou": {str(i): i / 10 for i in range(8)}, "miou": 0.35}
    assert_metrics_consistent(payload)
    payload["miou"] = 0.34
    with pytest.raises(ValueError, match="mIoU"):
        assert_metrics_consistent(payload)


def test_validate_logits_rejects_nonfinite_or_wrong_classes() -> None:
    validate_logits(np.zeros((8, 4, 4), dtype=np.float32), "ok.png")
    with pytest.raises(RuntimeError, match="8 classes"):
        validate_logits(np.zeros((7, 4, 4), dtype=np.float32), "bad.png")
    bad = np.zeros((8, 4, 4), dtype=np.float32)
    bad[0, 0, 0] = np.nan
    with pytest.raises(RuntimeError, match="Non-finite"):
        validate_logits(bad, "bad.png")


def test_sample_indices_are_deterministic_and_bounded() -> None:
    first = deterministic_sample_indices(1399, 32, seed=20260912)
    second = deterministic_sample_indices(1399, 32, seed=20260912)
    assert first == second
    assert len(first) == 32
    assert len(set(first)) == 32
    assert min(first) >= 0 and max(first) < 1399


def test_missing_component_writes_feasibility_not_metrics(tmp_path: Path) -> None:
    report = write_feasibility_report(tmp_path, ["dinotxt_weights"])
    assert report.name == "ZERO_SHOT_FEASIBILITY_REPORT.md"
    assert "dinotxt_weights" in report.read_text(encoding="utf-8")
    assert not (tmp_path / "metrics.json").exists()
