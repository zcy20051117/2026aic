from __future__ import annotations

import json
import os
from pathlib import Path

import torch

from aic_sa2va.checkpointing import sha256_file
from scripts.train import ROOT, checkpoint_metadata, load_run_config


def main() -> None:
    source = ROOT / "checkpoints" / "tiny_overfit_v1" / "last.pt"
    destination = source.with_name("last_autocast_fix.pt")
    temporary = destination.with_name(destination.name + ".tmp")
    config = load_run_config(ROOT / "tiny_overfit" / "runtime_config.json")
    expected = checkpoint_metadata(config)
    payload = torch.load(source, map_location="cpu", weights_only=False)
    saved = payload["metadata"]
    mismatched = sorted(
        key
        for key in set(saved) | set(expected)
        if saved.get(key) != expected.get(key)
    )
    if mismatched != ["integration_source_sha256"]:
        raise RuntimeError(f"refusing metadata migration; mismatched keys={mismatched}")
    if payload["run_state"]["epoch"] != 2:
        raise RuntimeError(f"expected epoch 2 checkpoint, got {payload['run_state']}")
    if payload["optimizer"] is None:
        raise RuntimeError("resume checkpoint has no optimizer state")

    old_sha256 = sha256_file(source)
    payload["metadata"] = expected
    torch.save(payload, temporary)
    os.replace(temporary, destination)
    print(
        json.dumps(
            {
                "source": str(source),
                "source_sha256": old_sha256,
                "destination": str(destination),
                "destination_sha256": sha256_file(destination),
                "migrated_keys": mismatched,
                "run_state": payload["run_state"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
