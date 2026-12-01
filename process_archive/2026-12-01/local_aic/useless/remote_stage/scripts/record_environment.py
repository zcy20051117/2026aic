from __future__ import annotations

import importlib.metadata
import json
import platform
import subprocess
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def command_output(*args: str) -> str | None:
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main() -> None:
    cuda_available = torch.cuda.is_available()
    report = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "pytorch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": cuda_available,
        "bf16_available": torch.cuda.is_bf16_supported() if cuda_available else False,
        "gpu": torch.cuda.get_device_name(0) if cuda_available else None,
        "peak_vram_bytes": torch.cuda.max_memory_allocated() if cuda_available else 0,
        "transformers": package_version("transformers"),
        "peft": package_version("peft"),
        "xtuner": package_version("xtuner"),
        "flash_attn": package_version("flash-attn"),
        "sa2va_commit": command_output("git", "-C", str(ROOT / "Sa2VA"), "rev-parse", "HEAD"),
        "gpu_gate": "ready" if cuda_available else "blocked_no_gpu_device",
    }
    (ROOT / "environment_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
