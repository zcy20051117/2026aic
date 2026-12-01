from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

from aic_sa2va.competition_metric import CompetitionMetric, PromptDiagnostics
from aic_sa2va.hf_inference import run_prompt_with_raw_logits, stage_local_snapshot_modules
from aic_sa2va.inference import fuse_probabilities, to_probability
from aic_sa2va.visualization import deterministic_subset, render_prediction_overlay


ROOT = Path(__file__).resolve().parents[1]
TRAIN_ROOT = Path("/root/autodl-tmp/aic/train")
VAL_LIST = Path("/root/autodl-tmp/aic/splits/v1/val.txt")
SNAPSHOT = ROOT / "pretrained" / "sa2va_hf"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--all-prompts", action="store_true", required=True)
    return parser.parse_args()


def write_blocked(reason: str) -> None:
    output = ROOT / "zero_shot"
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.md").write_text(
        "# Zero-shot Engineering Diagnostic\n\n"
        "- Status: BLOCKED\n"
        f"- Reason: {reason}\n"
        "- Selection use: diagnostic only; never used for checkpoint, prompt, or threshold selection.\n",
        encoding="utf-8",
    )


def mask_hash(probabilities: torch.Tensor) -> str:
    return hashlib.sha256(probabilities.detach().cpu().numpy().tobytes()).hexdigest()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        reason = "CUDA is unavailable; restart AutoDL with a GPU"
        write_blocked(reason)
        raise SystemExit(f"GPU_GATE_BLOCKED: {reason}")
    if not (SNAPSHOT / "model.safetensors.index.json").is_file():
        reason = "pinned ByteDance snapshot is absent; run scripts/prepare_pretrained.py"
        write_blocked(reason)
        raise SystemExit(f"PRETRAINED_GATE_BLOCKED: {reason}")

    prompts = json.loads((ROOT / "prompts" / "prompts_v1.json").read_text(encoding="utf-8"))["classes"]
    names = [line.strip() for line in VAL_LIST.read_text(encoding="utf-8").splitlines() if line.strip()]
    selected = deterministic_subset(names, args.count, args.seed)
    staged_modules = stage_local_snapshot_modules(SNAPSHOT)
    print(f"Staged {staged_modules} local Sa2VA dynamic modules")
    processor = AutoProcessor.from_pretrained(SNAPSHOT, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        SNAPSHOT,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map="auto",
    ).eval()
    torch.cuda.reset_peak_memory_stats()

    metric = CompetitionMetric()
    diagnostics = PromptDiagnostics()
    timings = []
    records = []
    prediction_dir = ROOT / "zero_shot" / "predictions"
    overlay_dir = ROOT / "zero_shot" / "overlays"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir.mkdir(parents=True, exist_ok=True)
    first_probabilities = None
    first_token_hashes = None

    with torch.inference_mode():
        for filename in selected:
            image = Image.open(TRAIN_ROOT / "images" / filename).convert("RGB")
            semantic = np.asarray(Image.open(TRAIN_ROOT / "masks" / filename).convert("L"), dtype=np.uint8)
            valid = semantic != 0
            class_probabilities = []
            token_hashes = []
            texts = []
            for class_id in range(2, 9):
                started = time.perf_counter()
                result = run_prompt_with_raw_logits(
                    model,
                    image=image,
                    prompt=prompts[str(class_id)]["prompt"],
                    processor=processor,
                )
                probabilities = to_probability(result.raw_logits, output_kind="logits")
                timings.append(time.perf_counter() - started)
                class_probabilities.append(probabilities)
                token_hashes.append(result.generated_ids_sha256)
                texts.append(result.text)
                diagnostics.update(
                    class_id=class_id,
                    predicted_mask=(probabilities >= 0.5),
                    target_mask=(semantic == class_id),
                    valid_mask=valid,
                )
            stacked = torch.stack(class_probabilities)
            prediction = fuse_probabilities(stacked, threshold=0.5).cpu().numpy()
            metric.update(prediction, semantic)
            Image.fromarray(prediction).save(prediction_dir / filename)
            render_prediction_overlay(image, prediction).save(overlay_dir / filename)
            records.append(
                {
                    "filename": filename,
                    "probability_sha256": mask_hash(stacked),
                    "generated_ids_sha256": token_hashes,
                    "texts": texts,
                }
            )
            if first_probabilities is None:
                first_probabilities = stacked.detach().cpu()
                first_token_hashes = token_hashes

        repeat_probabilities = []
        repeat_hashes = []
        image = Image.open(TRAIN_ROOT / "images" / selected[0]).convert("RGB")
        for class_id in range(2, 9):
            result = run_prompt_with_raw_logits(
                model,
                image=image,
                prompt=prompts[str(class_id)]["prompt"],
                processor=processor,
            )
            repeat_probabilities.append(to_probability(result.raw_logits, output_kind="logits").cpu())
            repeat_hashes.append(result.generated_ids_sha256)
    repeated = torch.stack(repeat_probabilities)
    deterministic = bool(torch.equal(first_probabilities, repeated) and first_token_hashes == repeat_hashes)
    if not deterministic:
        raise RuntimeError("determinism gate failed on repeated fixed sample")

    result = {
        "status": "PASS",
        "diagnostic_only": True,
        "seed": args.seed,
        "images": len(selected),
        "prompt_inferences": len(selected) * 7,
        "determinism_repeat_prompts": 7,
        "deterministic": deterministic,
        "competition_metric": metric.compute(),
        "prompt_diagnostics": diagnostics.compute(),
        "mean_seconds_per_prompt": float(np.mean(timings)),
        "peak_vram_bytes": torch.cuda.max_memory_allocated(),
        "records": records,
    }
    output = ROOT / "zero_shot"
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (output / "report.md").write_text(
        "# Zero-shot Engineering Diagnostic\n\n"
        "- Status: PASS\n"
        f"- Images / prompt inferences: {len(selected)} / {len(selected) * 7}\n"
        f"- Determinism repeat: {'PASS' if deterministic else 'FAIL'}\n"
        f"- Diagnostic mIoU: {result['competition_metric']['miou']:.6f}\n"
        "- Selection use: diagnostic only; never used for checkpoint, prompt, or threshold selection.\n",
        encoding="utf-8",
    )
    print(json.dumps({key: result[key] for key in ("status", "images", "prompt_inferences", "deterministic")}))


if __name__ == "__main__":
    main()
