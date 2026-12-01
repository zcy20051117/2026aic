from __future__ import annotations

import subprocess

import torch


def require_idle_cuda() -> dict[str, object]:
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError("CUDA is unavailable; enable the GPU before this stage")
    completed = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True,
    )
    active = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    if active:
        raise RuntimeError(f"GPU has competing compute processes: {active}")
    properties = torch.cuda.get_device_properties(0)
    return {
        "device": properties.name,
        "total_memory_gib": properties.total_memory / 2**30,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "bf16_supported": torch.cuda.is_bf16_supported(),
    }
