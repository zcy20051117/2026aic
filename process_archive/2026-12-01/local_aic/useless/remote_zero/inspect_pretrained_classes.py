from __future__ import annotations

import argparse
import json
from pathlib import Path

import ultralytics
from ultralytics import YOLO

from zero.evaluate_yolo26l_pretrained_zero import (
    MODEL_PATH,
    ZERO_ROOT,
    checkpoint_metadata,
    load_mapping,
    resolve_mapping,
    verify_checkpoint,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect the frozen official yolo26l-sem checkpoint")
    parser.add_argument("--checkpoint", type=Path, default=MODEL_PATH)
    parser.add_argument("--mapping", type=Path, default=ZERO_ROOT / "zero_class_mapping.yaml")
    args = parser.parse_args()

    checkpoint_sha = verify_checkpoint(args.checkpoint)
    model = YOLO(str(args.checkpoint), task="semantic")
    metadata = checkpoint_metadata(model, args.checkpoint, checkpoint_sha, ultralytics.__version__)
    _, resolved = resolve_mapping(model.names, load_mapping(args.mapping))
    metadata["model_names"] = model.names
    metadata["source_dataset"] = resolved["source_dataset"]
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
