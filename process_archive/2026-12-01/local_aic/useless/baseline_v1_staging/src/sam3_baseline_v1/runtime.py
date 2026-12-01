"""Hard CUDA/BF16 gate. Importing this module never constructs a SAM3 model."""

import torch


class GPUNotAvailable(RuntimeError):
    pass


def require_cuda_bf16() -> dict[str, object]:
    if not torch.cuda.is_available():
        raise GPUNotAvailable("GPU NOT AVAILABLE: CUDA is required before model construction")
    device = torch.cuda.current_device()
    if not torch.cuda.is_bf16_supported(device):
        raise GPUNotAvailable("GPU NOT AVAILABLE: visible CUDA GPU lacks required BF16 support")
    properties = torch.cuda.get_device_properties(device)
    return {
        "device": torch.cuda.get_device_name(device),
        "total_vram_bytes": properties.total_memory,
        "bf16": True,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }
