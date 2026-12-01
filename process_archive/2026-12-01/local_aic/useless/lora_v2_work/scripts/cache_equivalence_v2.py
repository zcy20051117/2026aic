"""Eight-image online FP32 trunk versus BF16 cached-trunk equivalence gate."""

import json
import os

import torch

from sam3_lora_v2.cache import CachedTrunkController, cast_feature_tree, combine_feature_records
from sam3_lora_v2.official_adapter import collate_aic_semantic_samples, move_aic_batch_to_device
from sam3_lora_v2.runtime import OUTPUT, build_v2_model, load_sample, split_names


def main():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    path = OUTPUT / "preflight/feature_cache_equivalence.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"phase": "starting"}, indent=2), encoding="utf8")
    model, _metadata, _runtime = build_v2_model("cuda")
    model.eval()
    names = split_names("train")[:8]
    records = {}
    online = {}
    trunk = model.backbone.vision_backbone.trunk

    for name in names:
        captured = []
        hook = trunk.register_forward_hook(lambda _module, _inputs, output: captured.append(output))
        raw = load_sample(name)
        batch = move_aic_batch_to_device(collate_aic_semantic_samples([raw]), "cuda")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            output = model(batch["aic"])[0]
        hook.remove()
        if len(captured) != 1:
            raise RuntimeError(f"expected one trunk capture for {name}, got {len(captured)}")
        records[name] = cast_feature_tree(captured[0], torch.bfloat16)
        online[name] = (
            output["semantic_seg"].float().cpu(),
            output["presence_logit_dec"].float().cpu(),
        )

    controller = CachedTrunkController(trunk)
    rows = []
    try:
        for name in names:
            raw = load_sample(name)
            batch = move_aic_batch_to_device(collate_aic_semantic_samples([raw]), "cuda")
            controller.set_output(combine_feature_records([records[name]], torch.device("cuda")))
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                output = model(batch["aic"])[0]
            cached_scores = output["semantic_seg"].float().cpu()
            cached_presence = output["presence_logit_dec"].float().cpu()
            score_delta = (online[name][0] - cached_scores).abs()
            presence_delta = (online[name][1] - cached_presence).abs()
            agreement = float(
                (online[name][0][:, 0].argmax(0) == cached_scores[:, 0].argmax(0)).float().mean()
            )
            rows.append({
                "image": name,
                "score_max_abs_diff": float(score_delta.max()),
                "score_mean_abs_diff": float(score_delta.mean()),
                "presence_max_abs_diff": float(presence_delta.max()),
                "argmax_agreement": agreement,
            })
    finally:
        controller.restore()

    report = {
        "phase": "complete",
        "gate_passed": all(
            row["argmax_agreement"] >= 0.9999 and row["score_mean_abs_diff"] <= 5e-4
            for row in rows
        ),
        "cache_dtype": "torch.bfloat16",
        "images": rows,
        "mean_argmax_agreement": sum(row["argmax_agreement"] for row in rows) / len(rows),
        "minimum_argmax_agreement": min(row["argmax_agreement"] for row in rows),
        "max_score_abs_diff": max(row["score_max_abs_diff"] for row in rows),
    }
    path.write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report), flush=True)
    if not report["gate_passed"]:
        raise RuntimeError("BF16 feature cache equivalence gate failed")


if __name__ == "__main__":
    main()
