from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from scripts.train import (
    ROOT,
    TRAIN_LIST,
    TRAIN_ROOT,
    build_real_components,
    load_run_config,
    make_training_factory,
)
from aic_sa2va.training_inference import run_training_model_prompt


def inference_tensor_attributes(model: torch.nn.Module) -> list[str]:
    found: list[str] = []
    for module_name, module in model.named_modules():
        for attribute, value in vars(module).items():
            if torch.is_tensor(value) and value.is_inference():
                found.append(f"{module_name}.{attribute}")
    return sorted(found)


def main() -> None:
    run_config = load_run_config(ROOT / "tiny_overfit" / "runtime_config.json")
    _, dataset, collate, model, processor = build_real_components(run_config)
    device = next(model.parameters()).device
    batches, _ = make_training_factory(dataset, collate, run_config, device)

    model.train()
    first_batch = next(iter(batches(0)))
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        first_losses = model(data=first_batch, mode="loss")
    sum(first_losses.values()).backward()
    model.zero_grad(set_to_none=True)

    filename = next(line.strip() for line in TRAIN_LIST.read_text().splitlines() if line.strip())
    image = Image.open(TRAIN_ROOT / "images" / filename).convert("RGB")
    semantic = np.asarray(Image.open(TRAIN_ROOT / "masks" / filename).convert("L"))
    class_id = next(int(value) for value in np.unique(semantic) if 2 <= int(value) <= 8)
    prompts = json.loads((ROOT / "prompts" / "prompts_v1.json").read_text())["classes"]

    model.eval()
    with torch.inference_mode():
        run_training_model_prompt(
            model,
            image=image,
            prompt=prompts[str(class_id)]["prompt"],
            processor=processor,
        )

    print("INFERENCE_ATTRIBUTES", json.dumps(inference_tensor_attributes(model), indent=2))
    torch.clear_autocast_cache()
    print("AUTocast_CACHE_CLEARED")

    layer = model.text_hidden_fcs[0]

    def inspect_linear(_module, args):
        value = args[0]
        print(
            "BRIDGE_INPUT",
            json.dumps(
                {
                    "is_inference": value.is_inference(),
                    "requires_grad": value.requires_grad,
                    "weight_is_inference": layer.weight.is_inference(),
                    "weight_requires_grad": layer.weight.requires_grad,
                    "bias_is_inference": layer.bias.is_inference() if layer.bias is not None else None,
                }
            ),
        )

    hook = layer.register_forward_pre_hook(inspect_linear)
    try:
        model.train()
        second_batch = next(iter(batches(1)))
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            model(data=second_batch, mode="loss")
    finally:
        hook.remove()


if __name__ == "__main__":
    main()
