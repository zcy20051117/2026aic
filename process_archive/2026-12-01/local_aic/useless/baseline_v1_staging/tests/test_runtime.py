import pytest


def test_gpu_gate_stops_before_model_work_when_cuda_unavailable(monkeypatch):
    import sam3_baseline_v1.runtime as runtime

    monkeypatch.setattr(runtime.torch.cuda, "is_available", lambda: False)
    with pytest.raises(runtime.GPUNotAvailable, match="GPU NOT AVAILABLE"):
        runtime.require_cuda_bf16()
