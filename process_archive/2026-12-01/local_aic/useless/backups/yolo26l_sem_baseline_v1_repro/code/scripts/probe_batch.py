from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import torch
import yaml

from common.paths import CODE_ROOT


def main() -> None:
    probe_script = CODE_ROOT / "train" / "run_probe_candidate.py"
    results = []
    selected = None
    total_gib = torch.cuda.get_device_properties(0).total_memory / 1024**3
    for batch in (8, 6, 4, 2, 1):
        proc = subprocess.run([sys.executable, str(probe_script), "--batch", str(batch)], text=True, capture_output=True)
        result_file = CODE_ROOT / "outputs" / "train" / f"batch_probe_b{batch}" / "probe_result.json"
        if proc.returncode == 0 and result_file.exists():
            result = json.loads(result_file.read_text())
            result["stdout_tail"] = proc.stdout[-2000:]
            results.append(result)
            if result["margin_gib"] >= 2.5:
                selected = batch
                break
        else:
            results.append({"batch": batch, "status": "OOM_OR_FAIL", "returncode": proc.returncode, "stderr_tail": proc.stderr[-2000:]})
    if selected is None:
        raise RuntimeError(f"No stable batch at 1024 with >=2.5 GiB margin: {results}")
    summary = {"status": "PASS", "selected_batch": selected, "total_vram_gib": total_gib, "candidates": results}
    out = CODE_ROOT / "outputs" / "train" / "batch_probe_summary.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    config_path = CODE_ROOT / "configs" / "yolo26l_sem_baseline_v1.yaml"
    cfg = yaml.safe_load(config_path.read_text())
    cfg["batch"] = selected
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
