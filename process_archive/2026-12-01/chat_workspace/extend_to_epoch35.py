"""Adopt the epoch-20 checkpoint for the user-authorized 15-epoch extension."""
import copy
import json
import os

from common import ROOT, load_config, signature, torch, write_json


checkpoint = ROOT / "weights" / "last.pth"
config = load_config()
state = torch.load(checkpoint, map_location="cpu", weights_only=False)
assert state["format"] == "aic_memorization_full_v1"
previous = state["config"]
assert previous["training"]["max_epochs"] == 20
assert config["training"]["max_epochs"] == 35

# The extension changes only its explicit duration and three newly scheduled,
# fixed-subset evaluations. Everything else remains identical.
comparison = copy.deepcopy(config)
comparison["training"]["max_epochs"] = 20
for epoch in (25, 30, 35):
    comparison["evaluation"]["schedule"].pop(epoch)
assert comparison == previous, "Unexpected experiment configuration change"
assert state["signature"] == signature(previous)
assert state["epoch"] == 20

record = {
    "from_epoch": 20,
    "to_epoch": 35,
    "added_evaluation_epochs": [25, 30, 35],
    "subset": "sample1078",
    "subset_count": 1078,
    "scheduler_note": "Cosine scheduler is reconstructed for the 35-epoch duration and resumes at the saved global step.",
}
state["epoch_extension"] = record
state["config"] = config
state["signature"] = signature(config)
temporary = checkpoint.with_suffix(".extension.tmp")
torch.save(state, temporary)
os.replace(temporary, checkpoint)
write_json(ROOT / "migration" / "epoch35_extension.json", record)
print(json.dumps(record, indent=2))
