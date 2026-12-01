"""Probe BF16 microbatch memory, then run the five-epoch baseline."""

import argparse
import subprocess
import sys

import torch
from .preflight import require_host_memory


def candidate_batches():
    return (4, 2, 1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; start a GPU instance first")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("GPU does not support BF16; inspect precision before training")
    require_host_memory()
    selected = None
    for batch_size in candidate_batches():
        print(f"Probing full-resolution batch_size={batch_size}", flush=True)
        result = subprocess.run(
            [sys.executable, "-u", "-m", "baseline.smoke", "--batch-size", str(batch_size)],
            check=False,
        )
        if result.returncode == 0:
            selected = batch_size
            break
        if result.returncode != 42:
            raise RuntimeError(f"smoke failed for non-OOM reason: exit={result.returncode}")
    if selected is None:
        raise RuntimeError("1024x1024 training OOM even at batch_size=1; no training started")
    print(f"Selected batch_size={selected}, accumulation={8 // selected}, effective batch=8",
          flush=True)
    if args.smoke_only:
        return 0
    return subprocess.run(
        [sys.executable, "-u", "-m", "baseline.train", "--batch-size", str(selected),
         "--workers", str(args.workers)],
        check=False,
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
