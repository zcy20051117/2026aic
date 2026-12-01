from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import subprocess
import time
from collections import Counter
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
from mmengine.config import Config
from PIL import Image
from torch.utils.data import DataLoader, Subset
from transformers import Qwen3VLProcessor
from xtuner.registry import BUILDER

from aic_sa2va.checkpointing import load_trainable_checkpoint, sha256_file
from aic_sa2va.competition_metric import CompetitionMetric, PromptDiagnostics
from aic_sa2va.dataset import build_targets, load_prompt_records, select_query_for_semantic
from aic_sa2va.inference import fuse_probabilities, to_probability
from aic_sa2va.model_checks import assert_bf16_frozen_base, assert_parameter_policy
from aic_sa2va.run_state import RunState
from aic_sa2va.train_loop import run_training
from aic_sa2va.training_inference import run_training_model_prompt
from aic_sa2va.visualization import deterministic_subset


ROOT = Path(__file__).resolve().parents[1]
TRAIN_ROOT = Path("/root/autodl-tmp/aic/train")
VAL_LIST = Path("/root/autodl-tmp/aic/splits/v1/val.txt")
TRAIN_LIST = Path("/root/autodl-tmp/aic/splits/v1/train.txt")
PROJECT_CONTRACT = ROOT / "run_config.json"
SA2VA_PATCH = ROOT / "patches" / "sa2va_valid_mask.patch"
SA2VA_PATCHED_PATHS = (
    "projects/sa2va/models/sa2va.py",
    "projects/sa2va/datasets/data_utils.py",
    "projects/sa2va/models/mllm/qwen3vl.py",
)
INTEGRATION_SOURCE_PATHS = (
    "aic_sa2va/checkpointing.py",
    "aic_sa2va/dataset.py",
    "aic_sa2va/hf_inference.py",
    "aic_sa2va/losses.py",
    "aic_sa2va/model_checks.py",
    "aic_sa2va/pretrained.py",
    "aic_sa2va/sampling.py",
    "aic_sa2va/train_loop.py",
    "aic_sa2va/training_inference.py",
    "prompts/prompts_v1.json",
    "scripts/train.py",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume")
    return parser.parse_args()


def move_to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=True)
    if isinstance(value, list):
        return [move_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(move_to_device(item, device) for item in value)
    if isinstance(value, dict):
        return {key: move_to_device(item, device) for key, item in value.items()}
    return value


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def build_optimizer_and_scheduler(model: torch.nn.Module, *, total_steps: int):
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=4e-5,
        betas=(0.9, 0.999),
        weight_decay=0.05,
    )
    warmup_steps = max(1, int(total_steps * 0.05))

    def multiplier(step: int) -> float:
        if step < warmup_steps:
            return max(1e-5, step / warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def load_run_config(path: str | Path) -> dict[str, Any]:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if config["validation_mode"] not in {"positive", "all_prompts"}:
        raise ValueError("validation_mode must be positive or all_prompts")
    if config["validation_mode"] == "all_prompts" and config["validation_images"] != 1399:
        raise ValueError("formal validation must use all 1399 Fold0 images")
    if config["validation_source"] not in {"train", "fold0"}:
        raise ValueError("validation_source must be train or fold0")
    if config["validation_mode"] == "all_prompts" and config["validation_source"] != "fold0":
        raise ValueError("formal validation must use Fold0")
    return config


def immutable_run_config_sha256(run_config: dict[str, Any]) -> str:
    immutable = {key: value for key, value in run_config.items() if key != "max_epochs"}
    canonical_config = json.dumps(
        immutable,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical_config).hexdigest()


def _integration_source_sha256() -> str:
    manifest = {
        relative: sha256_file(ROOT / relative)
        for relative in INTEGRATION_SOURCE_PATHS
    }
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _live_sa2va_patch_sha256() -> str:
    result = subprocess.run(
        ["git", "-C", str(ROOT / "Sa2VA"), "diff", "--", *SA2VA_PATCHED_PATHS],
        check=True,
        capture_output=True,
    )
    live_sha = hashlib.sha256(result.stdout).hexdigest()
    tracked_sha = sha256_file(SA2VA_PATCH)
    if live_sha != tracked_sha:
        raise RuntimeError(
            "live Sa2VA modifications do not match patches/sa2va_valid_mask.patch"
        )
    return live_sha


def checkpoint_metadata(run_config: dict[str, Any]) -> dict[str, Any]:
    project = json.loads(PROJECT_CONTRACT.read_text(encoding="utf-8"))
    return {
        "run_name": run_config["run_name"],
        "model_id": project["model_id"],
        "model_revision": project["model_revision"],
        "sa2va_commit": project["sa2va_commit"],
        "sa2va_patch_sha256": _live_sa2va_patch_sha256(),
        "integration_source_sha256": _integration_source_sha256(),
        "fold_assignment_sha256": project["fold_assignment_sha256"],
        "train_list_sha256": sha256_file(TRAIN_LIST),
        "val_list_sha256": sha256_file(VAL_LIST),
        "base_config_sha256": sha256_file(ROOT / run_config["base_config"]),
        "run_config_sha256": immutable_run_config_sha256(run_config),
    }


def resolve_collate_fn(spec: Any) -> Callable[[list[Any]], Any]:
    if callable(spec):
        return spec
    if isinstance(spec, Mapping):
        factory = spec.get("type")
        if callable(factory) and not isinstance(factory, type):
            kwargs = {key: value for key, value in spec.items() if key != "type"}
            return partial(factory, **kwargs) if kwargs else factory
    return BUILDER.build(spec)


def build_real_components(run_config: dict[str, Any]):
    base = Config.fromfile(ROOT / run_config["base_config"])
    for required in (
        Path(base.HF_SNAPSHOT) / "model.safetensors.index.json",
        Path(base.QWEN_VIEW) / "config.json",
    ):
        if not required.is_file():
            raise SystemExit(f"PRETRAINED_GATE_BLOCKED: missing {required}; run scripts/prepare_pretrained.py")
    dataset = BUILDER.build(base.train_dataset)
    collate = resolve_collate_fn(base.train_dataloader.collate_fn)
    model = BUILDER.build(base.model)
    assert_parameter_policy(model)
    assert_bf16_frozen_base(model)
    model = model.cuda()
    processor = Qwen3VLProcessor.from_pretrained(base.QWEN_VIEW, trust_remote_code=False)
    return base, dataset, collate, model, processor


def make_training_factory(dataset, collate, run_config, device):
    all_indices = list(range(len(dataset)))
    if run_config["train_images"] is not None:
        names = deterministic_subset(dataset.filenames, run_config["train_images"], run_config["seed"])
        lookup = {name: index for index, name in enumerate(dataset.filenames)}
        all_indices = [lookup[name] for name in names]

    def batches(epoch: int):
        dataset_epoch = (
            run_config["fixed_dataset_epoch"]
            if run_config["fixed_dataset_epoch"] is not None
            else epoch
        )
        dataset.set_epoch(dataset_epoch)
        generator = torch.Generator().manual_seed(run_config["seed"] + epoch)

        def collate_with_query_modes(instances):
            modes = [str(instance["query_mode"]) for instance in instances]
            return collate(instances)["data"], modes

        loader = DataLoader(
            Subset(dataset, all_indices),
            batch_size=1,
            shuffle=True,
            generator=generator,
            num_workers=0,
            collate_fn=collate_with_query_modes,
        )
        counts: Counter[str] = Counter()
        for batch, modes in loader:
            counts.update(modes)
            yield move_to_device(batch, device)
        print(
            json.dumps(
                {
                    "event": "training_query_counts",
                    "epoch": epoch + 1,
                    "dataset_epoch": dataset_epoch,
                    "foreground_positive": counts["foreground_positive"],
                    "background_positive": counts["background_positive"],
                    "foreground_absent": counts["foreground_absent"],
                },
                sort_keys=True,
            ),
            flush=True,
        )

    return batches, len(all_indices)


def make_evaluator(model, processor, run_config, run_dir):
    prompt_file = ROOT / "prompts" / "prompts_v1.json"
    prompts = json.loads(prompt_file.read_text(encoding="utf-8"))["classes"]
    training_prompts = load_prompt_records(prompt_file)
    list_path = TRAIN_LIST if run_config["validation_source"] == "train" else VAL_LIST
    val_names = [line.strip() for line in list_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    selected = deterministic_subset(val_names, run_config["validation_images"], run_config["seed"])

    def evaluate(_model, epoch: int) -> dict[str, float]:
        started = time.perf_counter()
        if run_config["validation_mode"] == "all_prompts":
            metric = CompetitionMetric()
            diagnostics = PromptDiagnostics()
            prompt_count = 0
            for filename in selected:
                image = Image.open(TRAIN_ROOT / "images" / filename).convert("RGB")
                semantic = np.asarray(Image.open(TRAIN_ROOT / "masks" / filename).convert("L"), dtype=np.uint8)
                probability_maps = []
                for class_id in range(2, 9):
                    output = run_training_model_prompt(
                        model,
                        image=image,
                        prompt=prompts[str(class_id)]["prompt"],
                        processor=processor,
                    )
                    probability = to_probability(output.raw_logits, output_kind="logits")
                    probability_maps.append(probability)
                    diagnostics.update(
                        class_id=class_id,
                        predicted_mask=probability >= 0.5,
                        target_mask=semantic == class_id,
                        valid_mask=semantic != 0,
                    )
                    prompt_count += 1
                prediction = fuse_probabilities(torch.stack(probability_maps), threshold=0.5)
                metric.update(prediction, semantic)
            detailed = {
                "competition_metric": metric.compute(),
                "prompt_diagnostics": diagnostics.compute(),
                "prompt_count": prompt_count,
                "seconds": time.perf_counter() - started,
            }
            (run_dir / f"validation_epoch_{epoch:02d}.json").write_text(
                json.dumps(detailed, indent=2) + "\n", encoding="utf-8"
            )
            return {
                "miou": detailed["competition_metric"]["miou"],
                "valid_pixels": float(detailed["competition_metric"]["valid_pixels"]),
                "validation_seconds": detailed["seconds"],
                "prompt_count": float(prompt_count),
            }

        intersection = 0
        union = 0
        fixed_epoch = run_config["fixed_dataset_epoch"] or 0
        for filename in selected:
            semantic = np.asarray(Image.open(TRAIN_ROOT / "masks" / filename).convert("L"), dtype=np.uint8)
            query = select_query_for_semantic(
                filename,
                fixed_epoch,
                semantic,
                run_config["seed"],
            )
            image = Image.open(TRAIN_ROOT / "images" / filename).convert("RGB")
            output = run_training_model_prompt(
                model,
                image=image,
                prompt=str(training_prompts[str(query.class_id)]["prompt"]),
                processor=processor,
            )
            predicted = (to_probability(output.raw_logits, output_kind="logits") >= 0.5).cpu().numpy()
            target, valid = build_targets(
                semantic,
                query.class_id,
                positive=query.positive,
            )
            intersection += int(np.logical_and(predicted, target & valid).sum())
            union += int(np.logical_and(np.logical_or(predicted, target), valid).sum())
        binary_iou = intersection / union if union else 0.0
        return {
            "miou": binary_iou,
            "binary_iou": binary_iou,
            "validation_seconds": time.perf_counter() - started,
            "prompt_count": float(len(selected)),
        }

    return evaluate


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("GPU_GATE_BLOCKED: CUDA is unavailable; restart AutoDL with a GPU")
    run_config = load_run_config(args.config)
    seed_everything(run_config["seed"])
    base, dataset, collate, model, processor = build_real_components(run_config)
    run_dir = ROOT / "runs" / run_config["run_name"]
    checkpoint_dir = ROOT / "checkpoints" / run_config["run_name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "resolved_config.json").write_text(
        json.dumps(run_config, indent=2) + "\n", encoding="utf-8"
    )
    batches, train_images = make_training_factory(dataset, collate, run_config, next(model.parameters()).device)
    updates_per_epoch = math.ceil(train_images / run_config["gradient_accumulation"])
    optimizer, scheduler = build_optimizer_and_scheduler(
        model,
        total_steps=updates_per_epoch
        * run_config.get("scheduler_max_epochs", run_config["max_epochs"]),
    )
    metadata = checkpoint_metadata(run_config)
    state = RunState()
    if args.resume:
        state = load_trainable_checkpoint(
            args.resume,
            model,
            optimizer,
            scheduler,
            expected_metadata=metadata,
        )
    evaluator = make_evaluator(model, processor, run_config, run_dir)
    final_state = run_training(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        batches_for_epoch=batches,
        evaluate=evaluator,
        output_dir=run_dir,
        checkpoint_dir=checkpoint_dir,
        max_epochs=run_config["max_epochs"],
        accumulation_steps=run_config["gradient_accumulation"],
        initial_state=state,
        early_stopping_patience=run_config["early_stopping_patience"],
        early_stopping_min_delta=run_config["early_stopping_min_delta"],
        checkpoint_metadata=metadata,
    )
    summary = {**final_state.to_dict(), "peak_vram_bytes": torch.cuda.max_memory_allocated()}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
