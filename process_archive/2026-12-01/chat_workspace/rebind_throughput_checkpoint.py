"""Rebind an epoch-boundary checkpoint after an authorized throughput change."""
import copy
import json
import os
from pathlib import Path

import yaml

from common import ROOT, signature, torch


checkpoint = ROOT / "weights" / "last.pth"
config_path = ROOT / "configs" / "memorization.yaml"
config = yaml.safe_load(config_path.read_text())
config["training"].update(
    batch_size=8,
    gradient_accumulation_steps=1,
    gradient_checkpointing=True,
    num_workers=8,
)

state = torch.load(checkpoint, map_location="cpu", weights_only=False)
assert state["format"] == "aic_memorization_full_v1"
assert state["signature"] == signature(state["config"])

previous = state["config"]
permitted = ("batch_size", "gradient_accumulation_steps", "gradient_checkpointing", "num_workers")
comparison = copy.deepcopy(config)
for key in permitted:
    comparison["training"][key] = previous["training"][key]
assert comparison == previous, "Only authorized throughput fields may change"
assert state["epoch"] >= 1, "Checkpoint must be at an epoch boundary"
assert config["training"]["batch_size"] * config["training"]["gradient_accumulation_steps"] == 8

state["throughput_migration"] = {
    "from": {key: previous["training"][key] for key in permitted},
    "to": {key: config["training"][key] for key in permitted},
    "reason": "User requested higher GPU memory utilization; batch 8 without checkpointing OOMed, batch 8 with checkpointing passed.",
    "checkpoint_epoch": state["epoch"],
    "checkpoint_global_step": state["global_step"],
}
state["config"] = config
state["signature"] = signature(config)
temporary = checkpoint.with_suffix(".rebind.tmp")
torch.save(state, temporary)
os.replace(temporary, checkpoint)
config_path.write_text(yaml.safe_dump(config, sort_keys=False))
(ROOT / "migration" / "throughput_reconfiguration.json").write_text(
    json.dumps(state["throughput_migration"], indent=2)
)
print(json.dumps(state["throughput_migration"], indent=2))
