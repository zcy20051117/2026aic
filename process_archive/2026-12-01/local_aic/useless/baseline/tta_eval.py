"""Evaluate plain, four-flip and twelve-view Fold0 predictions together."""

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from .data import AICDataset
from .model import build_model
from .preflight import require_host_memory
from .train import dataset_paths
from .tta import evaluate_all_modes
from .weighted_experiment import barren_precision_recall, load_model_only


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, choices=(1, 2, 4, 8), default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None,
                        help="smoke check only; omit for the full 1399-image Fold0")
    args = parser.parse_args(argv)
    if args.workers < 0 or (args.limit is not None and args.limit < 1):
        parser.error("workers must be nonnegative and limit must be positive")
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint does not exist: {args.checkpoint}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for full-resolution TTA")
    require_host_memory()
    torch.set_num_threads(2)
    _, val_paths = dataset_paths()
    val_data = AICDataset(*val_paths)
    if len(val_data) != 1399:
        raise RuntimeError("fixed Fold0 count changed")
    if args.limit is not None:
        val_data = Subset(val_data, range(min(args.limit, len(val_data))))
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=True)
    model, _ = build_model()
    source = load_model_only(model, args.checkpoint)
    model.cuda()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    metrics = evaluate_all_modes(model, val_loader, torch.device("cuda"))
    seconds = time.monotonic() - start
    for result in metrics.values():
        result.update(barren_precision_recall(result))
    report = {
        "source": source, "samples": len(val_data), "batch_size": args.batch_size,
        "brightness_factors": [1.0, 0.9, 1.1],
        "flips": ["identity", "horizontal", "vertical", "horizontal_vertical"],
        "seconds": seconds,
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1),
        "metrics": metrics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "status": "TTA_EVAL_OK", "source": source, "samples": len(val_data),
        "seconds": round(seconds, 2),
        "summary": {name: {"mIoU": result["mIoU"],
                           "barren_iou": result["per_class_iou"][4]}
                    for name, result in metrics.items()},
        "output": str(args.output),
    }, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
