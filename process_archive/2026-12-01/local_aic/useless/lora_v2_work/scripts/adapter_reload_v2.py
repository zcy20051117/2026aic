"""Train one adapter step, save it, reload into a fresh SAM3, and compare outputs."""

import csv
import gc
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sam3.model_builder import build_sam3_image_model

from sam3_lora_v2.checkpoints import adapter_state_dict, load_adapter, save_adapter
from sam3_lora_v2.frozen_backbone import install_no_grad_vision_trunk
from sam3_lora_v2.injection import freeze_base_parameters, inject_seven_module_lora
from sam3_lora_v2.loss import OfficialMaskedSemanticCriterion
from sam3_lora_v2.official_adapter import (
    backconvert_aic_target,
    collate_aic_semantic_samples,
    move_aic_batch_to_device,
)
from sam3_lora_v2.sam3_training_compat import install_trainable_vit_mlp
from sam3_lora_v2.training import build_adapter_optimizer


ROOT = Path("/root/autodl-tmp/aic")
PROJECT = ROOT / "code2/lora_v2"
OUT = PROJECT / "outputs/sam3_lora_v2/preflight"
CHECKPOINT = ROOT / "code2/models/sam3_justin331_main/sam3.pt"
MODULE_MAP = OUT / "non_backbone_module_map.csv"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_raw_sample():
    name = next(line.strip() for line in open(ROOT / "splits/v1/train.txt") if line.strip())
    image = torch.from_numpy(
        np.array(Image.open(ROOT / "train/images" / name).convert("RGB"), dtype=np.float32, copy=True)
    ).permute(2, 0, 1) / 255
    target = torch.from_numpy(
        np.array(Image.open(ROOT / "train/masks" / name), dtype=np.uint8, copy=True)
    )
    return image, target, name


def build_model(rows):
    model = build_sam3_image_model(
        checkpoint_path=str(CHECKPOINT), load_from_HF=False, device="cuda",
        eval_mode=False, enable_segmentation=True, enable_inst_interactivity=False, compile=False,
    )
    install_trainable_vit_mlp(model)
    metadata = inject_seven_module_lora(model, rows)
    freeze_base_parameters(model)
    install_no_grad_vision_trunk(model)
    return model, metadata


def inference_scores(model, raw):
    model.eval()
    install_no_grad_vision_trunk(model)
    batch = move_aic_batch_to_device(collate_aic_semantic_samples([raw]), "cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        output = model(batch["aic"])[0]
    return output["semantic_seg"].float().cpu(), output["presence_logit_dec"].float().cpu()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    status_path = OUT / "adapter_reload_test.json"
    status_path.write_text(json.dumps({"phase": "starting"}, indent=2), encoding="utf8")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    try:
        rows = list(csv.DictReader(MODULE_MAP.open()))
        raw = load_raw_sample()
        hashes = {"sam3_pt_sha256": sha256(CHECKPOINT)}
        model, metadata = build_model(rows)
        optimizer = build_adapter_optimizer(model)
        criterion = OfficialMaskedSemanticCriterion(
            {"loss_semantic_seg": 20.0, "loss_semantic_dice": 30.0, "loss_semantic_presence": 1.0}
        ).cuda()
        model.train()
        install_no_grad_vision_trunk(model)
        batch = move_aic_batch_to_device(collate_aic_semantic_samples([raw]), "cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = model(batch["aic"])[0]
            losses = criterion(output, backconvert_aic_target(model, batch["aic"].find_targets[0]))
        losses["core_loss"].backward()
        optimizer.step()
        before_state = adapter_state_dict(model)
        before_scores, before_presence = inference_scores(model, raw)
        checkpoint_path = OUT / "adapter_reload_temporary.pt"
        save_adapter(checkpoint_path, model, metadata, hashes=hashes, epoch=0, metric=0.0)
        del optimizer, criterion, batch, output, losses, model
        gc.collect()
        torch.cuda.empty_cache()

        restored, restored_metadata = build_model(rows)
        payload = load_adapter(checkpoint_path, restored, expected_hashes=hashes)
        after_state = adapter_state_dict(restored)
        after_scores, after_presence = inference_scores(restored, raw)
        adapter_equal = set(before_state) == set(after_state) and all(
            torch.equal(before_state[name], after_state[name]) for name in before_state
        )
        score_delta = (before_scores - after_scores).abs()
        presence_delta = (before_presence - after_presence).abs()
        report = {
            "phase": "complete",
            "gate_passed": bool(
                adapter_equal and torch.equal(before_scores, after_scores)
                and torch.equal(before_presence, after_presence)
            ),
            "adapter_parameter_tensors": len(before_state),
            "adapter_equal": adapter_equal,
            "target_metadata_equal": payload["targets"] == metadata == restored_metadata,
            "score_max_abs_diff": float(score_delta.max()),
            "score_mean_abs_diff": float(score_delta.mean()),
            "presence_max_abs_diff": float(presence_delta.max()),
            "sam3_pt_sha256": hashes["sam3_pt_sha256"],
        }
        status_path.write_text(json.dumps(report, indent=2), encoding="utf8")
        if not report["gate_passed"]:
            raise RuntimeError("adapter reload gate failed")
    except Exception as error:
        failed = {"phase": "failed", "gate_passed": False, "reason": f"{type(error).__name__}: {error}"}
        status_path.write_text(json.dumps(failed, indent=2), encoding="utf8")
        raise


if __name__ == "__main__":
    main()
