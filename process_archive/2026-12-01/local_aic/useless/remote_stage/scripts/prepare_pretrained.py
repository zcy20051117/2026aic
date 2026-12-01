from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download

from aic_sa2va.pretrained import build_qwen_view


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "run_config.json").read_text(encoding="utf-8"))
SNAPSHOT = ROOT / "pretrained" / "sa2va_hf"
QWEN_VIEW = ROOT / "pretrained" / "qwen3vl_view"
MIN_FREE_BYTES = 25 * 1024**3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-low-disk", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    free = shutil.disk_usage(ROOT).free
    if free < MIN_FREE_BYTES and not args.allow_low_disk and not SNAPSHOT.exists():
        raise SystemExit(
            f"Refusing 21.2 GB checkpoint download with only {free / 1024**3:.1f} GiB free; "
            "provide at least 25 GiB or pass --allow-low-disk after checking cache behavior."
        )
    resolved = snapshot_download(
        repo_id=CONFIG["model_id"],
        revision=CONFIG["model_revision"],
        local_dir=SNAPSHOT,
    )
    if Path(resolved).resolve() != SNAPSHOT.resolve():
        raise RuntimeError(f"unexpected snapshot location: {resolved}")
    report = build_qwen_view(SNAPSHOT, QWEN_VIEW)
    report.update(
        {
            "model_id": CONFIG["model_id"],
            "revision": CONFIG["model_revision"],
            "snapshot": str(SNAPSHOT),
            "qwen_view": str(QWEN_VIEW),
        }
    )
    (ROOT / "pretrained" / "PREPARED.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
