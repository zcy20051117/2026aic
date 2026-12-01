from __future__ import annotations

import argparse
import json

import torch
import yaml

from common.custom_semantic import BaselineSemanticTrainer
from common.paths import CODE_ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, required=True)
    args = parser.parse_args()
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    cfg = yaml.safe_load((CODE_ROOT / "configs" / "yolo26l_sem_baseline_v1.yaml").read_text())
    cfg.update({
        "data": str(CODE_ROOT / "configs" / "overfit32.yaml"), "project": str(CODE_ROOT / "outputs" / "train"),
        "name": f"batch_probe_b{args.batch}", "epochs": 1, "batch": args.batch, "workers": 0,
        "patience": 0, "exist_ok": True, "plots": False, "val": False, "save": False,
    })
    trainer = BaselineSemanticTrainer(overrides=cfg)
    trainer.train()
    peak = torch.cuda.max_memory_reserved() / 1024**3
    total = torch.cuda.get_device_properties(0).total_memory / 1024**3
    actual = int(trainer.batch_size)
    status = "PASS" if actual == args.batch else "AUTO_REDUCED"
    payload = {"batch": args.batch, "actual_batch": actual, "status": status, "peak_reserved_gib": peak, "margin_gib": total - peak}
    out = CODE_ROOT / "outputs" / "train" / f"batch_probe_b{args.batch}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "probe_result.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    if status != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
