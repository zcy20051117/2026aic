#!/usr/bin/env python3
"""Stage A/E1 supervised SAM3.1 fine-tuning entry point for AIC."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import fcntl
import json
import math
import os
import random
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as torch_f
import torch.distributed as dist
from torch.utils.data import DataLoader, Sampler, Subset, WeightedRandomSampler
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data.distributed import DistributedSampler
import torchvision


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAM3_SOURCE = PROJECT_ROOT / "sam3-main"
if str(SAM3_SOURCE) not in sys.path:
    sys.path.insert(0, str(SAM3_SOURCE))


# The worker image's wandb protobuf is incompatible with timm's eager import.
# Training does not use wandb, so keep the dependency out of the import path.
sys.modules["wandb"] = types.ModuleType("wandb")


def patch_empty_roi_align() -> None:
    """Bypass a missing CUDA kernel for SAM3's empty geometry prompt."""
    original = torchvision.ops.roi_align

    def safe_roi_align(input_tensor, boxes, output_size, *args, **kwargs):
        if isinstance(boxes, (list, tuple)):
            box_count = sum(int(box.shape[0]) for box in boxes)
        else:
            box_count = int(boxes.shape[0])
        if box_count == 0:
            if isinstance(output_size, int):
                height = width = output_size
            else:
                height, width = output_size
            return input_tensor.new_empty(
                (0, input_tensor.shape[1], height, width)
            )
        return original(input_tensor, boxes, output_size, *args, **kwargs)

    torchvision.ops.roi_align = safe_roi_align


patch_empty_roi_align()

from sam3.model import vitdet  # noqa: E402


def _training_addmm_act(activation, linear, mat1):
    """Use autograd-compatible kernels on the worker training path."""
    output = torch_f.linear(mat1, linear.weight, linear.bias)
    if activation in (torch.nn.functional.gelu, torch.nn.GELU):
        return torch_f.gelu(output)
    if activation in (torch.nn.functional.relu, torch.nn.ReLU):
        return torch_f.relu(output)
    raise ValueError(f"Unsupported activation: {activation}")


# The official fused inference kernel rejects any enabled autograd context.
# AIC Stage A/C needs autograd, so replace only this helper with its equivalent.
vitdet.addmm_act = _training_addmm_act

from sam3.model.sam3_image import Sam3Image  # noqa: E402
from sam3.model.geometry_encoders import Prompt  # noqa: E402
from sam3.model.utils.misc import copy_data_to_device  # noqa: E402
from sam3.model_builder import build_sam3_image_model  # noqa: E402

from aic_closed_set import (  # noqa: E402
    AICCalibrationHead,
    AICClosedSetLoss,
    AICDeepFPNRefiner,
    AICDirectSemanticHead,
    AICHighResolutionRefiner,
    NUM_CLASSES,
    finalize_metrics,
    new_metric_state,
    update_metrics,
)
from aic_gradient_surgery import (  # noqa: E402
    add_gradients,
    apply_gradient_correction,
    average_gradients_across_ranks,
    bucketed_weighted_cross_entropy,
    group_norm_square,
    new_gradient_accumulators,
    parse_class_buckets,
    project_conflicting_gradients,
    select_shared_probe_parameters,
)
from aic_ema import TrainableParameterEMA  # noqa: E402
from aic_distillation import confidence_weighted_kl  # noqa: E402
from aic_semantic_dataset import (  # noqa: E402
    AICPseudoLabelDataset,
    AICSemanticDataset,
    AICCombinedDataset,
    LoveDASemanticDataset,
    SupplementedSemanticDataset,
    aic_collate,
)
from general_semantic_dataset import GeneralSemanticDataset  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "model/sam3.1/sam3.1_multiplex.pt")
    parser.add_argument("--prompts-json", type=Path, default=PROJECT_ROOT / "outputs/aic_sam31_prompts_final.json")
    parser.add_argument("--dataset-root", type=Path, default=PROJECT_ROOT / "data/aic")
    parser.add_argument("--train-split", type=Path, default=PROJECT_ROOT / "data/aic/splits/v1/train.txt")
    parser.add_argument("--val-split", type=Path, default=PROJECT_ROOT / "data/aic/splits/v1/val.txt")
    parser.add_argument("--aic-quality-manifest", type=Path, default=None)
    parser.add_argument(
        "--primary-source",
        choices=("aic", "general", "pseudo"),
        default="aic",
    )
    parser.add_argument("--general-train-manifest", type=Path, default=None)
    parser.add_argument("--general-val-manifest", type=Path, default=None)
    parser.add_argument(
        "--primary-pseudo-label-manifest",
        type=Path,
        default=None,
        help=(
            "Use a pseudo-label manifest as the primary training source. "
            "This is intended for explicitly transductive final fitting."
        ),
    )
    parser.add_argument(
        "--val-pseudo-label-manifest",
        type=Path,
        default=None,
        help=(
            "Optional pseudo-label manifest used only for pseudo-fit "
            "diagnostics when --primary-source=pseudo."
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs/aic_sam31_supervised_stage_a")
    parser.add_argument(
        "--stage",
        choices=("A", "B", "C", "D", "E"),
        default="A",
    )
    parser.add_argument(
        "--loss-stage",
        choices=("stage1", "lovasz", "boundary", "stage2"),
        default="stage1",
    )
    parser.add_argument(
        "--class-weight-profile",
        choices=("sqrt_inv", "mild", "uniform"),
        default="sqrt_inv",
    )
    parser.add_argument(
        "--class-weights",
        default="",
        help=(
            "Optional comma-separated CE weights for class IDs 1..8. "
            "Overrides --class-weight-profile."
        ),
    )
    parser.add_argument("--ce-weight", type=float, default=None)
    parser.add_argument("--dice-weight", type=float, default=None)
    parser.add_argument("--binary-weight", type=float, default=None)
    parser.add_argument("--presence-weight", type=float, default=None)
    parser.add_argument("--lovasz-weight", type=float, default=None)
    parser.add_argument("--boundary-weight", type=float, default=None)
    parser.add_argument("--hard-pixel-fraction", type=float, default=1.0)
    parser.add_argument(
        "--pcgrad-buckets",
        default="",
        help=(
            "Semicolon-separated class buckets for shared-parameter PCGrad, "
            "for example '1;2,3,4,5,6;7;8'. Disabled by default."
        ),
    )
    parser.add_argument("--pcgrad-probe-block-count", type=int, default=4)
    parser.add_argument(
        "--pcgrad-conflict-cosine-threshold",
        type=float,
        default=0.0,
        help="Project only bucket pairs with cosine below this value.",
    )
    parser.add_argument(
        "--pcgrad-anchor-class",
        type=int,
        default=0,
        help=(
            "Preserve the singleton bucket containing this class and project "
            "other buckets only against it; 0 keeps symmetric PCGrad."
        ),
    )
    parser.add_argument(
        "--ema-decay",
        type=float,
        default=0.0,
        help="EMA decay for trainable parameters; 0 disables EMA.",
    )
    parser.add_argument("--distill-teacher", type=Path, default=None)
    parser.add_argument("--distill-weight", type=float, default=0.0)
    parser.add_argument("--distill-temperature", type=float, default=1.0)
    parser.add_argument(
        "--distill-keep-only",
        action="store_true",
        help="Apply teacher KL only to quality-weight 1.0 samples.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--val-batch-size", type=int, default=1)
    parser.add_argument("--trainadd-image-dir", type=Path, default=None)
    parser.add_argument("--trainadd-split", type=Path, default=None)
    parser.add_argument("--profile-run", action="store_true", help="Run real updates and validation without saving checkpoints")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--max-val-images", type=int, default=64)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument(
        "--augmentation-profile",
        choices=("light", "domain"),
        default="light",
    )
    parser.add_argument("--rare-aware-sampling", action="store_true")
    parser.add_argument("--samples-per-epoch", type=int, default=0)
    parser.add_argument("--rare-aware-crop", action="store_true")
    parser.add_argument(
        "--supplement-source",
        choices=("none", "aic_repeat", "loveda", "pseudo"),
        default="none",
    )
    parser.add_argument("--supplement-fraction", type=float, default=0.20)
    parser.add_argument("--supplement-loss-weight", type=float, default=0.25)
    parser.add_argument("--supplement-class-ids", default="1,6,7")
    parser.add_argument("--pseudo-label-manifest", type=Path, default=None)
    parser.add_argument(
        "--pseudo-no-augment",
        action="store_true",
        help="Keep pseudo image and stored teacher probabilities aligned.",
    )
    parser.add_argument(
        "--pseudo-soft-loss-weight",
        type=float,
        default=0.0,
        help="Entropy-weighted KL coefficient for stored pseudo probabilities.",
    )
    parser.add_argument(
        "--pseudo-soft-full-pixels",
        action="store_true",
        help=(
            "Apply uncertainty-weighted soft KL to every pseudo-label pixel. "
            "By default KL is restricted to accepted hard-anchor pixels."
        ),
    )
    parser.add_argument(
        "--loveda-train-zip",
        type=Path,
        default=PROJECT_ROOT / "data/loveda/raw/Train.zip",
    )
    parser.add_argument(
        "--loveda-manifest",
        type=Path,
        default=PROJECT_ROOT / "data/loveda/confusion_manifest.json",
    )
    parser.add_argument("--use-fpn-context", action="store_true")
    parser.add_argument("--use-deep-fpn-refiner", action="store_true")
    parser.add_argument("--use-direct-semantic-head", action="store_true")
    parser.add_argument("--use-highres-refiner", action="store_true")
    parser.add_argument("--train-new-head-only", action="store_true")
    parser.add_argument("--train-deep-fpn-only", action="store_true")
    parser.add_argument("--train-refinement-heads-only", action="store_true")
    parser.add_argument("--train-semantic-stack-only", action="store_true")
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--min-lr-ratio", type=float, default=0.05)
    parser.add_argument("--lr-scale", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=0)
    parser.add_argument("--min-delta", type=float, default=1.0e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--init-from", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--no-save-optimizer", action="store_true")
    parser.add_argument(
        "--save-final-checkpoint",
        action="store_true",
        help="Write checkpoint_final.pt from final (EMA, when enabled) weights.",
    )
    parser.add_argument("--log-every", type=int, default=10)
    return parser.parse_args()


def load_prompts(path: Path) -> dict[int, str]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    values = raw.get("selected_prompts", raw)
    prompts = {}
    for class_id in (2, 3, 4, 5, 6, 7, 8):
        value = values.get(str(class_id), values.get(class_id))
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Missing prompt for AIC class {class_id}: {path}")
        prompts[class_id] = value.strip()
    return prompts


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class EmptyMatcher(nn.Module):
    """Keep SAM3's training forward valid; AIC uses a pixel loss, not boxes."""

    def forward(self, outputs, targets, *args, **kwargs):
        device = outputs["pred_logits"].device
        empty = torch.empty(0, dtype=torch.long, device=device)
        return empty, empty, empty


class AICSupervisedModel(nn.Module):
    def __init__(
        self,
        sam3_model: Sam3Image,
        use_fpn_context: bool = False,
        use_deep_fpn_refiner: bool = False,
        use_direct_semantic_head: bool = False,
        use_highres_refiner: bool = False,
    ) -> None:
        super().__init__()
        self.sam3 = sam3_model
        self.sam3.matcher = EmptyMatcher()
        self.calibration_head = AICCalibrationHead(
            use_fpn_context=use_fpn_context,
        )
        self.deep_fpn_refiner = (
            AICDeepFPNRefiner() if use_deep_fpn_refiner else None
        )
        self.direct_semantic_head = (
            AICDirectSemanticHead() if use_direct_semantic_head else None
        )
        self.refinement_head = (
            AICHighResolutionRefiner() if use_highres_refiner else None
        )
        self.output_bias = nn.Parameter(torch.zeros(NUM_CLASSES))
        self._persistent_state_names: set[str] = set()
        self._text_cache_key: tuple[str, ...] | None = None
        self._text_cache: dict[str, torch.Tensor] | None = None

    def _forward_sam3(self, batch):
        backbone_out = {"img_batch_all_stages": batch.img_batch}
        backbone_out.update(self.sam3.backbone.forward_image(batch.img_batch))

        text_cache_key = tuple(batch.find_text_batch)
        if self._text_cache is None or self._text_cache_key != text_cache_key:
            with torch.no_grad():
                text_outputs = self.sam3.backbone.forward_text(
                    batch.find_text_batch,
                    device=self.sam3.device,
                )
            self._text_cache = {
                key: value.detach() if torch.is_tensor(value) else value
                for key, value in text_outputs.items()
            }
            self._text_cache_key = text_cache_key
        backbone_out.update(self._text_cache)

        find_input = batch.find_inputs[0]
        geometric_prompt = Prompt(
            box_embeddings=find_input.input_boxes,
            box_mask=find_input.input_boxes_mask,
            box_labels=find_input.input_boxes_label,
        )
        return self.sam3.forward_grounding(
            backbone_out=backbone_out,
            find_input=find_input,
            find_target=batch.find_targets[0],
            geometric_prompt=geometric_prompt,
        )

    def forward(self, batch):
        stage_output = self._forward_sam3(batch)
        flat_mask_logits = stage_output["semantic_seg"].squeeze(1)
        flat_presence_logits = stage_output.get("presence_logit_dec")
        if flat_presence_logits is None:
            raise RuntimeError("SAM3 decoder did not return presence_logit_dec")
        flat_presence_logits = flat_presence_logits.squeeze(-1)

        batch_size = batch.aic_labels.shape[0]
        query_count = 7
        if flat_mask_logits.shape[0] != batch_size * query_count:
            raise RuntimeError(
                "Unexpected query count: "
                f"masks={flat_mask_logits.shape}, batch={batch_size}"
            )
        mask_logits = flat_mask_logits.reshape(
            batch_size,
            query_count,
            flat_mask_logits.shape[-2],
            flat_mask_logits.shape[-1],
        )
        presence_logits = flat_presence_logits.reshape(batch_size, query_count)
        backbone_out = stage_output["prev_encoder_out"]["backbone_out"]
        closed_logits = self.calibration_head(
            mask_logits,
            presence_logits,
            fpn_features=backbone_out["backbone_fpn"],
        )
        if self.deep_fpn_refiner is not None:
            closed_logits = self.deep_fpn_refiner(
                closed_logits,
                backbone_out["backbone_fpn"],
            )
        if self.direct_semantic_head is not None:
            closed_logits = self.direct_semantic_head(
                closed_logits,
                backbone_out["backbone_fpn"],
            )
        if self.refinement_head is not None:
            closed_logits = self.refinement_head(
                closed_logits,
                batch.img_batch,
            )
        closed_logits = closed_logits + self.output_bias[None, :, None, None]
        return closed_logits, mask_logits, presence_logits


def configure_trainable(
    model: AICSupervisedModel,
    stage: str,
    train_new_head_only: bool = False,
    train_deep_fpn_only: bool = False,
    train_refinement_heads_only: bool = False,
    train_semantic_stack_only: bool = False,
) -> list[str]:
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    isolated_modes = sum(
        (
            train_new_head_only,
            train_deep_fpn_only,
            train_refinement_heads_only,
            train_semantic_stack_only,
        )
    )
    if isolated_modes > 1:
        raise ValueError(
            "--train-new-head-only, --train-deep-fpn-only, and "
            "--train-refinement-heads-only, and "
            "--train-semantic-stack-only are mutually exclusive"
        )
    if train_new_head_only:
        if model.direct_semantic_head is None:
            raise ValueError(
                "--train-new-head-only requires --use-direct-semantic-head"
            )
        trainable_names = []
        for name, parameter in model.named_parameters():
            if name.startswith("direct_semantic_head."):
                parameter.requires_grad_(True)
                trainable_names.append(name)
        return trainable_names
    if train_deep_fpn_only:
        if model.deep_fpn_refiner is None:
            raise ValueError(
                "--train-deep-fpn-only requires --use-deep-fpn-refiner"
            )
        trainable_names = []
        for name, parameter in model.named_parameters():
            if name.startswith("deep_fpn_refiner."):
                parameter.requires_grad_(True)
                trainable_names.append(name)
        return trainable_names
    if train_refinement_heads_only:
        if (
            model.direct_semantic_head is None
            or model.refinement_head is None
        ):
            raise ValueError(
                "--train-refinement-heads-only requires "
                "--use-direct-semantic-head and --use-highres-refiner"
            )
        trainable_names = []
        prefixes = [
            "direct_semantic_head.",
            "refinement_head.",
        ]
        if model.deep_fpn_refiner is not None:
            prefixes.append("deep_fpn_refiner.")
        for name, parameter in model.named_parameters():
            if name.startswith(tuple(prefixes)):
                parameter.requires_grad_(True)
                trainable_names.append(name)
        return trainable_names
    if train_semantic_stack_only:
        prefixes = (
            "calibration_head.",
            "deep_fpn_refiner.",
            "direct_semantic_head.",
            "refinement_head.",
            "sam3.segmentation_head.pixel_decoder.",
            "sam3.segmentation_head.semantic_seg_head.",
            "sam3.segmentation_head.cross_attend_prompt.",
            "sam3.segmentation_head.cross_attn_norm.",
            "sam3.transformer.decoder.presence_token",
        )
        trainable_names = []
        for name, parameter in model.named_parameters():
            if name == "output_bias" or name.startswith(prefixes):
                parameter.requires_grad_(True)
                trainable_names.append(name)
        if not trainable_names:
            raise RuntimeError("No semantic stack parameters selected")
        return trainable_names

    trainable_names = []
    for name, parameter in model.named_parameters():
        sam_name = name.removeprefix("sam3.")
        trainable = name == "output_bias" or name.startswith(
            (
                "calibration_head.",
                "deep_fpn_refiner.",
                "direct_semantic_head.",
                "refinement_head.",
            )
        )
        trainable = trainable or sam_name.startswith(
            (
                "segmentation_head.pixel_decoder.",
                "segmentation_head.semantic_seg_head.",
                "segmentation_head.cross_attend_prompt.",
                "segmentation_head.cross_attn_norm.",
                "transformer.decoder.presence_token",
                "transformer.decoder.presence_token_head.",
                "transformer.decoder.presence_token_out_norm.",
            )
        )
        if stage in {"B", "C", "D", "E"} and sam_name.startswith(
            "backbone.vision_backbone.convs."
        ):
            try:
                fpn_level = int(sam_name.split(".")[3])
                trainable = trainable or fpn_level < 3
            except (IndexError, ValueError):
                pass
        if stage in {"C", "D", "E"}:
            trainable = trainable or sam_name.startswith(
                ("transformer.encoder.", "transformer.decoder.")
            )
            if sam_name.startswith("backbone.vision_backbone.trunk.blocks."):
                try:
                    block_id = int(sam_name.split(".")[4])
                    first_trainable_block = {
                        "C": 28,
                        "D": 20,
                        "E": 0,
                    }[stage]
                    trainable = trainable or block_id >= first_trainable_block
                except (IndexError, ValueError):
                    pass
        if trainable:
            parameter.requires_grad_(True)
            trainable_names.append(name)
    if not trainable_names:
        raise RuntimeError("No trainable parameters selected")
    return trainable_names


def make_optimizer(model: AICSupervisedModel, stage: str) -> torch.optim.Optimizer:
    groups = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        lower = name.lower()
        if name.startswith(
            (
                "calibration_head.",
                "deep_fpn_refiner.",
                "direct_semantic_head.",
                "refinement_head.",
            )
        ):
            lr = {
                "A": 3.0e-4,
                "B": 3.0e-4,
                "C": 1.5e-4,
                "D": 5.0e-5,
                "E": 5.0e-5,
            }[stage]
        elif "backbone.vision_backbone.trunk.blocks." in name:
            lr = {
                "C": 2.0e-5,
                "D": 5.0e-6,
                "E": 5.0e-6,
            }[stage]
        elif "backbone.vision_backbone.convs." in name:
            lr = {
                "A": 2.0e-4,
                "B": 1.0e-4,
                "C": 2.0e-5,
                "D": 1.0e-5,
                "E": 1.0e-5,
            }[stage]
        elif name.startswith("sam3.transformer."):
            lr = {
                "A": 2.0e-4,
                "B": 2.0e-4,
                "C": 5.0e-5,
                "D": 1.0e-5,
                "E": 1.0e-5,
            }[stage]
        else:
            lr = {
                "A": 2.0e-4,
                "B": 2.0e-4,
                "C": 5.0e-5,
                "D": 1.0e-5,
                "E": 1.0e-5,
            }[stage]
        decay = 0.0 if parameter.ndim <= 1 or lower.endswith("bias") or "norm" in lower else 0.05
        groups.setdefault((lr, decay), []).append(parameter)
    return torch.optim.AdamW(
        [
            {"params": parameters, "lr": lr, "weight_decay": decay}
            for (lr, decay), parameters in groups.items()
        ],
        betas=(0.9, 0.999),
    )


class DistributedWeightedSampler(Sampler[int]):
    def __init__(
        self,
        weights: torch.Tensor,
        num_replicas: int,
        rank: int,
        seed: int,
        total_samples: int | None = None,
    ) -> None:
        self.weights = weights.to(dtype=torch.float64, device="cpu")
        self.num_replicas = num_replicas
        self.rank = rank
        self.seed = seed
        self.epoch = 0
        requested_samples = len(weights) if total_samples is None else total_samples
        if requested_samples < 1:
            raise ValueError("total_samples must be positive")
        self.num_samples = math.ceil(requested_samples / num_replicas)
        self.total_size = self.num_samples * num_replicas

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        indices = torch.multinomial(
            self.weights,
            self.total_size,
            replacement=True,
            generator=generator,
        )
        return iter(indices[self.rank : self.total_size : self.num_replicas].tolist())

    def __len__(self) -> int:
        return self.num_samples


def make_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup_steps = min(max(warmup_steps, 0), max(total_steps - 1, 0))

    def multiplier(update_step: int) -> float:
        if warmup_steps > 0 and update_step < warmup_steps:
            return max(update_step + 1, 1) / warmup_steps
        progress = (update_step - warmup_steps) / max(
            total_steps - warmup_steps - 1,
            1,
        )
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=multiplier)


def enforce_frozen_eval(model: AICSupervisedModel) -> None:
    """Disable dropout/drop-path in fully frozen submodules."""
    for module in model.modules():
        parameters = list(module.parameters(recurse=True))
        if parameters and not any(parameter.requires_grad for parameter in parameters):
            module.eval()


def move_batch(batch, device: torch.device):
    labels = batch.aic_labels.to(device=device, non_blocking=True)
    metric_labels = getattr(batch, "aic_metric_labels", None)
    names = getattr(batch, "aic_names", None)
    class_ids = getattr(batch, "aic_class_ids", None)
    supervised_classes = getattr(batch, "aic_supervised_classes", None)
    loss_weights = getattr(batch, "aic_loss_weights", None)
    sources = getattr(batch, "aic_sources", None)
    soft_probabilities = getattr(batch, "aic_soft_probabilities", None)
    if metric_labels is not None:
        metric_labels = metric_labels.to(device=device, non_blocking=True)
    if supervised_classes is not None:
        supervised_classes = supervised_classes.to(
            device=device,
            non_blocking=True,
        )
    if loss_weights is not None:
        loss_weights = loss_weights.to(device=device, non_blocking=True)
    if soft_probabilities is not None:
        soft_probabilities = soft_probabilities.to(
            device=device,
            non_blocking=True,
        )
    batch = copy_data_to_device(batch, device, non_blocking=True)
    # copy_data_to_device reconstructs official dataclasses and intentionally
    # ignores AIC-only dynamic fields.
    batch.aic_labels = labels
    batch.aic_metric_labels = metric_labels
    batch.aic_names = names
    batch.aic_class_ids = class_ids
    batch.aic_supervised_classes = supervised_classes
    batch.aic_loss_weights = loss_weights
    batch.aic_sources = sources
    batch.aic_soft_probabilities = soft_probabilities
    return batch


def pseudo_cross_entropy_loss(
    closed_logits: torch.Tensor,
    labels: torch.Tensor,
    supervised_classes: torch.Tensor,
    class_weights: torch.Tensor,
    soft_probabilities: torch.Tensor | None = None,
    soft_loss_weight: float = 0.0,
    soft_full_pixels: bool = False,
) -> dict[str, torch.Tensor]:
    """Use masked CE anchors and optional uncertainty-weighted soft KL."""
    target = torch_f.interpolate(
        labels[:, None].float(),
        size=closed_logits.shape[-2:],
        mode="nearest",
    ).squeeze(1).long()
    valid = target != 0
    target_index = (target - 1).masked_fill(~valid, -100)
    available = supervised_classes.gather(
        1,
        target_index.clamp_min(0).flatten(1),
    ).reshape_as(target_index)
    if bool((valid & ~available).any()):
        raise ValueError("Pseudo labels contain a disabled supervision class")
    class_mask = supervised_classes[:, :, None, None].to(dtype=torch.bool)
    classification_logits = closed_logits.float().masked_fill(
        ~class_mask,
        -1.0e4,
    )
    if bool(valid.any()):
        loss_ce = torch_f.cross_entropy(
            classification_logits,
            target_index,
            weight=class_weights.float(),
            ignore_index=-100,
        )
    else:
        loss_ce = closed_logits.sum() * 0.0
    loss_soft = closed_logits.sum() * 0.0
    if soft_probabilities is not None and soft_loss_weight > 0.0:
        soft_target = torch_f.interpolate(
            soft_probabilities.float(),
            size=closed_logits.shape[-2:],
            mode="bilinear",
            align_corners=False,
        ).clamp_min(0.0)
        soft_target = soft_target * class_mask.to(soft_target.dtype)
        soft_target = soft_target / soft_target.sum(
            dim=1,
            keepdim=True,
        ).clamp_min(1.0e-6)
        log_soft_target = soft_target.clamp_min(1.0e-6).log()
        entropy = -(soft_target * log_soft_target).sum(dim=1)
        reliability = (
            1.0 - entropy / math.log(float(NUM_CLASSES))
        ).clamp(0.0, 1.0).square()
        if not soft_full_pixels:
            reliability = reliability * valid.to(reliability.dtype)
        log_prediction = torch_f.log_softmax(classification_logits, dim=1)
        pixel_kl = (
            soft_target * (log_soft_target - log_prediction)
        ).sum(dim=1)
        loss_soft = (pixel_kl * reliability).sum() / reliability.sum().clamp_min(
            1.0
        )
    loss = loss_ce + soft_loss_weight * loss_soft
    zero = closed_logits.sum() * 0.0
    return {
        "loss": loss,
        "loss_ce": loss_ce.detach(),
        "loss_soft": loss_soft.detach(),
        "loss_dice": zero.detach(),
        "loss_binary": zero.detach(),
        "loss_presence": zero.detach(),
        "loss_lovasz": zero.detach(),
        "loss_boundary": zero.detach(),
        "valid_fraction": valid.float().mean().detach(),
    }


@torch.no_grad()
def evaluate(
    model: AICSupervisedModel,
    loader: DataLoader,
    loss_fn: AICClosedSetLoss,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> tuple[dict, dict]:
    was_training = model.training
    model.eval()
    metric_state = new_metric_state(device=device)
    loss_sum = torch.zeros(1, dtype=torch.float64, device=device)
    loss_count = torch.zeros(1, dtype=torch.float64, device=device)
    for batch in loader:
        batch = move_batch(batch, device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
            closed_logits, mask_logits, presence_logits = model(batch)
            losses = loss_fn(
                closed_logits,
                mask_logits,
                presence_logits,
                batch.aic_labels,
                supervised_classes=batch.aic_supervised_classes,
            )
        if not torch.isfinite(losses["loss"]):
            diagnostics = {
                "closed_finite": bool(torch.isfinite(closed_logits).all().item()),
                "mask_finite": bool(torch.isfinite(mask_logits).all().item()),
                "presence_finite": bool(torch.isfinite(presence_logits).all().item()),
                "closed_abs_max": float(closed_logits.float().abs().nan_to_num().max().item()),
                "mask_abs_max": float(mask_logits.float().abs().nan_to_num().max().item()),
                "presence_abs_max": float(presence_logits.float().abs().nan_to_num().max().item()),
            }
            raise FloatingPointError(f"Non-finite validation loss: {diagnostics}")
        loss_sum += losses["loss"].detach().double()
        loss_count += 1
        metric_labels = (
            batch.aic_metric_labels
            if batch.aic_metric_labels is not None
            else batch.aic_labels
        )
        metric_logits = closed_logits.float().masked_fill(
            ~batch.aic_supervised_classes[:, :, None, None],
            -1.0e4,
        )
        update_metrics(metric_state, metric_logits, metric_labels)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(metric_state["confusion"], op=dist.ReduceOp.SUM)
        dist.all_reduce(metric_state["valid_pixels"], op=dist.ReduceOp.SUM)
        dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(loss_count, op=dist.ReduceOp.SUM)
    metrics = finalize_metrics(metric_state)
    metrics["loss"] = float((loss_sum / loss_count.clamp_min(1.0)).item())
    if was_training:
        model.train()
        enforce_frozen_eval(model)
    return metrics, metric_state


def load_model_checkpoint(
    model: AICSupervisedModel,
    path: Path,
) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("model", checkpoint)
    incompatible = model.load_state_dict(state_dict, strict=False)
    if incompatible.unexpected_keys:
        raise RuntimeError(
            f"Unexpected checkpoint keys in {path}: {incompatible.unexpected_keys}"
        )
    model._persistent_state_names.update(state_dict)
    return checkpoint


def save_checkpoint(
    path: Path,
    model: AICSupervisedModel,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    step: int,
    metrics: dict,
    args: argparse.Namespace,
    scheduler: torch.optim.lr_scheduler.LambdaLR | None = None,
    include_optimizer: bool = True,
    best_miou: float | None = None,
    ema: TrainableParameterEMA | None = None,
) -> None:
    if getattr(args, "profile_run", False):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    trainable_names = {
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    }
    state_names = trainable_names | model._persistent_state_names
    state_dict = {
        name: value.detach().cpu()
        for name, value in model.state_dict().items()
        if name in state_names
    }
    checkpoint = {
        "format": "aic_sam31_trainable_state_v2",
        "model": state_dict,
        "trainable_names": sorted(trainable_names),
        "state_names": sorted(state_names),
        "epoch": epoch,
        "step": step,
        "metrics": metrics,
        "args": vars(args),
        "best_miou": metrics.get("miou") if best_miou is None else best_miou,
    }
    if include_optimizer:
        checkpoint["optimizer"] = optimizer.state_dict()
        if scheduler is not None:
            checkpoint["scheduler"] = scheduler.state_dict()
        if ema is not None:
            checkpoint["ema"] = ema.state_dict()
    checkpoint["args"] = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in checkpoint["args"].items()
    }
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, temporary_path)
    os.replace(temporary_path, path)


def acquire_output_lock(output_dir: Path):
    """Keep independent torchrun launches from sharing an output directory."""
    lock_path = output_dir / ".run.lock"
    handle = lock_path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        handle.seek(0)
        owner = handle.read().strip() or "unknown"
        handle.close()
        raise RuntimeError(
            f"Output directory is already active: {output_dir} (pid={owner})"
        ) from error
    handle.seek(0)
    handle.truncate()
    handle.write(f"{os.getpid()}\n")
    handle.flush()
    return handle


def main() -> int:
    args = parse_args()
    if args.smoke:
        args.max_images = args.max_images or 64
        args.max_val_images = min(args.max_val_images, 64)
        args.max_steps = args.max_steps or 200
        args.grad_accum = 1
        args.epochs = max(args.epochs, math.ceil(args.max_steps / max(args.max_images, 1)))
        args.output_dir = args.output_dir / "smoke"
    if args.grad_accum < 1:
        raise ValueError("--grad-accum must be at least 1")
    if args.samples_per_epoch < 0:
        raise ValueError("--samples-per-epoch must be non-negative")
    if args.samples_per_epoch and not args.rare_aware_sampling:
        raise ValueError(
            "--samples-per-epoch requires --rare-aware-sampling"
        )
    if not 0.0 <= args.min_lr_ratio <= 1.0:
        raise ValueError("--min-lr-ratio must be in [0, 1]")
    if args.lr_scale <= 0.0:
        raise ValueError("--lr-scale must be positive")
    custom_class_weights = None
    if args.class_weights:
        try:
            custom_class_weights = tuple(
                float(value.strip())
                for value in args.class_weights.split(",")
            )
        except ValueError as error:
            raise ValueError(
                "--class-weights must contain comma-separated numbers"
            ) from error
        if (
            len(custom_class_weights) != NUM_CLASSES
            or not all(
                math.isfinite(weight) and weight > 0.0
                for weight in custom_class_weights
            )
        ):
            raise ValueError(
                f"--class-weights must contain {NUM_CLASSES} positive "
                "finite values"
            )
    if not 0.0 < args.hard_pixel_fraction <= 1.0:
        raise ValueError("--hard-pixel-fraction must be in (0, 1]")
    pcgrad_buckets = (
        parse_class_buckets(args.pcgrad_buckets, NUM_CLASSES)
        if args.pcgrad_buckets
        else None
    )
    if pcgrad_buckets is not None and args.hard_pixel_fraction != 1.0:
        raise ValueError(
            "PCGrad currently requires --hard-pixel-fraction 1.0 so its "
            "bucket gradients exactly decompose the training CE"
        )
    if not -1.0 <= args.pcgrad_conflict_cosine_threshold <= 0.0:
        raise ValueError(
            "--pcgrad-conflict-cosine-threshold must be in [-1, 0]"
        )
    pcgrad_anchor_index = None
    if args.pcgrad_anchor_class:
        if pcgrad_buckets is None:
            raise ValueError("--pcgrad-anchor-class requires --pcgrad-buckets")
        matches = [
            index
            for index, bucket in enumerate(pcgrad_buckets)
            if args.pcgrad_anchor_class in bucket
        ]
        if len(matches) != 1 or pcgrad_buckets[matches[0]] != (
            args.pcgrad_anchor_class,
        ):
            raise ValueError(
                "--pcgrad-anchor-class must identify a singleton bucket"
            )
        pcgrad_anchor_index = matches[0]
    if args.ema_decay != 0.0 and not 0.0 < args.ema_decay < 1.0:
        raise ValueError("--ema-decay must be 0 or a value in (0, 1)")
    if args.distill_weight < 0.0:
        raise ValueError("--distill-weight must be non-negative")
    if args.distill_temperature <= 0.0:
        raise ValueError("--distill-temperature must be positive")
    if (args.distill_teacher is None) != (args.distill_weight == 0.0):
        raise ValueError(
            "--distill-teacher and a positive --distill-weight "
            "must be provided together"
        )
    if not 0.0 < args.supplement_fraction < 1.0:
        raise ValueError("--supplement-fraction must be in (0, 1)")
    if args.supplement_loss_weight <= 0.0:
        raise ValueError("--supplement-loss-weight must be positive")
    if args.pseudo_soft_loss_weight < 0.0:
        raise ValueError("--pseudo-soft-loss-weight must be non-negative")
    if args.pseudo_soft_full_pixels and args.pseudo_soft_loss_weight <= 0.0:
        raise ValueError(
            "--pseudo-soft-full-pixels requires a positive "
            "--pseudo-soft-loss-weight"
        )
    if args.supplement_source == "pseudo":
        if args.pseudo_label_manifest is None:
            raise ValueError(
                "--pseudo-label-manifest is required for pseudo supplementation"
            )
        if args.batch_size != 1:
            raise ValueError(
                "Pseudo supplementation currently requires --batch-size 1"
            )
        if args.pseudo_soft_loss_weight > 0.0 and not args.pseudo_no_augment:
            raise ValueError(
                "--pseudo-soft-loss-weight requires --pseudo-no-augment"
            )
    if args.primary_source == "general":
        if (
            args.general_train_manifest is None
            or args.general_val_manifest is None
        ):
            raise ValueError(
                "General primary source requires train and validation manifests"
            )
        if args.supplement_source != "none":
            raise ValueError(
                "General manifests already define source mixing; "
                "--supplement-source must be none"
            )
    if args.primary_source == "pseudo":
        if args.primary_pseudo_label_manifest is None:
            raise ValueError(
                "--primary-source=pseudo requires "
                "--primary-pseudo-label-manifest"
            )
        if args.supplement_source != "none":
            raise ValueError(
                "Primary pseudo training already defines its data source; "
                "--supplement-source must be none"
            )
        if args.pseudo_soft_loss_weight > 0.0 and not args.pseudo_no_augment:
            raise ValueError(
                "Primary pseudo soft loss requires --pseudo-no-augment"
            )
    supplement_class_ids = tuple(
        int(value)
        for value in args.supplement_class_ids.split(",")
        if value.strip()
    )
    if (
        not supplement_class_ids
        or len(set(supplement_class_ids)) != len(supplement_class_ids)
        or any(class_id < 1 or class_id > NUM_CLASSES for class_id in supplement_class_ids)
    ):
        raise ValueError(
            "--supplement-class-ids must be unique IDs in 1..8"
        )

    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    run_lock = acquire_output_lock(args.output_dir) if rank == 0 else None
    prompts = load_prompts(args.prompts_json)
    if rank == 0:
        (args.output_dir / "resolved_args.json").write_text(
            json.dumps(
                {
                    key: str(value) if isinstance(value, Path) else value
                    for key, value in vars(args).items()
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    distributed = world_size > 1
    if distributed:
        if not torch.cuda.is_available():
            raise RuntimeError("DDP training requires CUDA")
        dist.init_process_group(backend="nccl")

    device = torch.device(args.device)
    if device.type == "cuda":
        if distributed:
            device = torch.device("cuda", local_rank)
        elif device.index is None:
            device = torch.device("cuda", 0)
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("high")
    amp_dtype = torch.bfloat16

    if args.primary_source == "general":
        primary_train_dataset = GeneralSemanticDataset(
            manifest=args.general_train_manifest,
            prompts=prompts,
            training=True,
            max_images=args.max_images,
            augment=not args.no_augment,
            augmentation_profile=args.augmentation_profile,
        )
    elif args.primary_source == "pseudo":
        primary_train_dataset = AICPseudoLabelDataset(
            manifest=args.primary_pseudo_label_manifest,
            prompts=prompts,
            training=True,
            augment=not args.pseudo_no_augment,
            augmentation_profile=args.augmentation_profile,
            load_soft_probabilities=args.pseudo_soft_loss_weight > 0.0,
        )
    else:
        primary_train_dataset = AICSemanticDataset(
            dataset_root=args.dataset_root,
            split_file=args.train_split,
            prompts=prompts,
            training=True,
            max_images=args.max_images,
            augment=not args.no_augment,
            augmentation_profile=args.augmentation_profile,
            rare_aware_crop=args.rare_aware_crop,
            quality_manifest=args.aic_quality_manifest,
        )
    if (args.trainadd_image_dir is None) != (args.trainadd_split is None):
        raise ValueError("Both --trainadd-image-dir and --trainadd-split are required")
    if args.trainadd_image_dir is not None:
        if args.primary_source != "aic" or args.supplement_source != "none":
            raise ValueError("This trainadd entry point requires labeled AIC training without supplementation")
        # Validate full lists even during small profiling runs.
        from aic_semantic_dataset import read_split
        original_names = set(read_split(args.train_split))
        validation_names = set(read_split(args.val_split))
        added_names = set(read_split(args.trainadd_split))
        if original_names & validation_names or added_names & validation_names:
            raise ValueError("Training/validation names overlap")
        if not added_names <= original_names:
            raise ValueError("Trainadd names must be inside the selected training split")
        added_dataset = AICSemanticDataset(
            dataset_root=args.dataset_root, split_file=args.trainadd_split,
            prompts=prompts, training=True, max_images=args.max_images,
            augment=not args.no_augment, augmentation_profile=args.augmentation_profile,
            rare_aware_crop=args.rare_aware_crop, image_dir=args.trainadd_image_dir,
        )
        primary_train_dataset = AICCombinedDataset(primary_train_dataset, added_dataset)
    train_dataset = primary_train_dataset
    auxiliary_count = 0
    if args.supplement_source != "none":
        auxiliary_count = max(
            1,
            round(
                len(primary_train_dataset)
                * args.supplement_fraction
                / (1.0 - args.supplement_fraction)
            ),
        )
        if args.supplement_source == "aic_repeat":
            auxiliary_dataset = primary_train_dataset
        elif args.supplement_source == "pseudo":
            auxiliary_dataset = AICPseudoLabelDataset(
                manifest=args.pseudo_label_manifest,
                prompts=prompts,
                training=True,
                augment=not args.no_augment and not args.pseudo_no_augment,
                augmentation_profile=args.augmentation_profile,
                rare_aware_crop=args.rare_aware_crop,
                load_soft_probabilities=args.pseudo_soft_loss_weight > 0.0,
            )
        else:
            auxiliary_dataset = LoveDASemanticDataset(
                train_zip=args.loveda_train_zip,
                manifest=args.loveda_manifest,
                prompts=prompts,
                augment=not args.no_augment,
                augmentation_profile=args.augmentation_profile,
                rare_aware_crop=args.rare_aware_crop,
                seed=args.seed,
            )
        train_dataset = SupplementedSemanticDataset(
            base=primary_train_dataset,
            auxiliary=auxiliary_dataset,
            auxiliary_count=auxiliary_count,
            auxiliary_loss_weight=args.supplement_loss_weight,
            auxiliary_source=args.supplement_source,
            auxiliary_supervised_classes=torch.tensor(
                [
                    class_id in supplement_class_ids
                    for class_id in range(1, NUM_CLASSES + 1)
                ],
                dtype=torch.bool,
            ),
            seed=args.seed,
        )
    if args.primary_source == "general":
        val_dataset = GeneralSemanticDataset(
            manifest=args.general_val_manifest,
            prompts=prompts,
            training=False,
            max_images=args.max_val_images,
            augment=False,
            augmentation_profile="none",
        )
    elif args.primary_source == "pseudo":
        val_dataset = AICPseudoLabelDataset(
            manifest=(
                args.val_pseudo_label_manifest
                or args.primary_pseudo_label_manifest
            ),
            prompts=prompts,
            training=False,
            augment=False,
            augmentation_profile="none",
            load_soft_probabilities=False,
        )
    else:
        val_dataset = AICSemanticDataset(
            dataset_root=args.dataset_root,
            split_file=args.val_split,
            prompts=prompts,
            training=False,
            max_images=args.max_val_images,
            augment=False,
            augmentation_profile="none",
        )
    if args.rare_aware_sampling:
        if rank == 0:
            sample_weights = train_dataset.rare_sample_weights().to(device)
        else:
            sample_weights = torch.empty(
                len(train_dataset),
                dtype=torch.float64,
                device=device,
            )
        if distributed:
            dist.broadcast(sample_weights, src=0)
            train_sampler = DistributedWeightedSampler(
                weights=sample_weights.cpu(),
                num_replicas=world_size,
                rank=rank,
                seed=args.seed,
                total_samples=args.samples_per_epoch or None,
            )
        else:
            train_sampler = WeightedRandomSampler(
                weights=sample_weights.cpu(),
                num_samples=args.samples_per_epoch or len(train_dataset),
                replacement=True,
                generator=torch.Generator().manual_seed(args.seed),
            )
    else:
        train_sampler = (
            DistributedSampler(
                train_dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=True,
                seed=args.seed,
            )
            if distributed
            else None
        )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=aic_collate,
        drop_last=False,
    )
    val_view = (
        Subset(val_dataset, range(rank, len(val_dataset), world_size))
        if distributed
        else val_dataset
    )
    val_loader = DataLoader(
        val_view,
        batch_size=args.val_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=aic_collate,
    )

    if rank == 0:
        print(f"Loading official SAM3.1 model from {args.checkpoint}", flush=True)
    sam3_model = build_sam3_image_model(
        device=str(device),
        # Build in eval mode to avoid importing the unused box Hungarian
        # matcher (the worker image intentionally has no scipy package).
        eval_mode=True,
        checkpoint_path=str(args.checkpoint),
        load_from_HF=False,
        enable_segmentation=True,
        enable_inst_interactivity=False,
        compile=False,
    )
    model = AICSupervisedModel(
        sam3_model,
        use_fpn_context=args.use_fpn_context,
        use_deep_fpn_refiner=args.use_deep_fpn_refiner,
        use_direct_semantic_head=args.use_direct_semantic_head,
        use_highres_refiner=args.use_highres_refiner,
    ).to(device)
    initialization_checkpoint = None
    if args.init_from is not None:
        initialization_checkpoint = load_model_checkpoint(model, args.init_from)
        if rank == 0:
            print(f"Initialized model weights from {args.init_from}", flush=True)
    if args.resume is not None:
        initialization_checkpoint = load_model_checkpoint(model, args.resume)
    teacher_model = None
    if args.distill_teacher is not None:
        teacher_metadata = torch.load(
            args.distill_teacher,
            map_location="cpu",
            weights_only=False,
        )
        teacher_args = teacher_metadata.get("args", {})
        teacher_model = AICSupervisedModel(
            build_sam3_image_model(
                device=str(device),
                eval_mode=True,
                checkpoint_path=str(args.checkpoint),
                load_from_HF=False,
                enable_segmentation=True,
                enable_inst_interactivity=False,
                compile=False,
            ),
            use_fpn_context=bool(teacher_args.get("use_fpn_context", False)),
            use_deep_fpn_refiner=bool(
                teacher_args.get("use_deep_fpn_refiner", False)
            ),
            use_direct_semantic_head=bool(
                teacher_args.get("use_direct_semantic_head", False)
            ),
            use_highres_refiner=bool(
                teacher_args.get("use_highres_refiner", False)
            ),
        ).to(device)
        load_model_checkpoint(teacher_model, args.distill_teacher)
        teacher_model.requires_grad_(False)
        teacher_model.eval()
        del teacher_metadata
    trainable_names = configure_trainable(
        model,
        args.stage,
        train_new_head_only=args.train_new_head_only,
        train_deep_fpn_only=args.train_deep_fpn_only,
        train_refinement_heads_only=args.train_refinement_heads_only,
        train_semantic_stack_only=args.train_semantic_stack_only,
    )
    pcgrad_probe_parameters: tuple[torch.nn.Parameter, ...] = ()
    pcgrad_probe_names: list[str] = []
    if pcgrad_buckets is not None:
        pcgrad_probes = select_shared_probe_parameters(
            model,
            args.pcgrad_probe_block_count,
        )
        pcgrad_probe_names = [name for name, _ in pcgrad_probes]
        pcgrad_probe_parameters = tuple(
            parameter for _, parameter in pcgrad_probes
        )
    optimizer = make_optimizer(model, args.stage)
    for parameter_group in optimizer.param_groups:
        parameter_group["lr"] *= args.lr_scale
        parameter_group["initial_lr"] = parameter_group["lr"]
    updates_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_updates = max(updates_per_epoch * args.epochs, 1)
    scheduler = make_scheduler(
        optimizer,
        total_steps=total_updates,
        warmup_steps=args.warmup_steps,
        min_lr_ratio=args.min_lr_ratio,
    )
    loss_fn = AICClosedSetLoss(
        stage=args.loss_stage,
        ce_weight=args.ce_weight,
        dice_weight=args.dice_weight,
        binary_weight=args.binary_weight,
        presence_weight=args.presence_weight,
        lovasz_weight=args.lovasz_weight,
        boundary_weight=args.boundary_weight,
        class_weight_profile=args.class_weight_profile,
        class_weights=custom_class_weights,
        hard_pixel_fraction=args.hard_pixel_fraction,
    ).to(device)
    ema = (
        TrainableParameterEMA(model, args.ema_decay)
        if args.ema_decay > 0.0
        else None
    )

    start_epoch = 0
    step = 0
    best_miou = -math.inf
    stale_epochs = 0
    if args.resume is not None:
        checkpoint = initialization_checkpoint
        if "optimizer" not in checkpoint:
            raise RuntimeError(f"Resume checkpoint has no optimizer state: {args.resume}")
        optimizer.load_state_dict(checkpoint["optimizer"])
        if "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])
        if ema is not None:
            if "ema" not in checkpoint:
                raise RuntimeError(
                    f"Resume checkpoint has no EMA state: {args.resume}"
                )
            ema.load_state_dict(checkpoint["ema"])
        start_epoch = int(checkpoint.get("epoch", -1)) + 1
        step = int(checkpoint.get("step", 0))
        best_miou = float(
            checkpoint.get(
                "best_miou",
                checkpoint.get("metrics", {}).get("miou", -math.inf),
            )
        )
    if distributed:
        model = DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            broadcast_buffers=False,
            find_unused_parameters=True,
        )

    if rank == 0:
        trainable_parameter_count = sum(
            parameter.numel()
            for parameter in (model.module if distributed else model).parameters()
            if parameter.requires_grad
        )
        print(
            f"Train images={len(train_dataset)} val images={len(val_dataset)} "
            f"primary_images={len(primary_train_dataset)} "
            f"primary_source={args.primary_source} "
            f"source_counts={getattr(primary_train_dataset, 'source_counts', {})} "
            f"auxiliary_images={auxiliary_count} "
            f"supplement_source={args.supplement_source} "
            f"trainable_tensors={len(trainable_names)} "
            f"trainable_parameters={trainable_parameter_count} "
            f"pcgrad_buckets={pcgrad_buckets} "
            f"pcgrad_probe_parameters={sum(parameter.numel() for parameter in pcgrad_probe_parameters)} "
            f"pcgrad_conflict_cosine_threshold={args.pcgrad_conflict_cosine_threshold} "
            f"pcgrad_anchor_class={args.pcgrad_anchor_class} "
            f"ema_decay={args.ema_decay} "
            f"distill_teacher={args.distill_teacher} "
            f"distill_weight={args.distill_weight} "
            f"loss_weights="
            f"{loss_fn.ce_weight:.4f}/"
            f"{loss_fn.dice_weight:.4f}/"
            f"{loss_fn.binary_weight:.4f}/"
            f"{loss_fn.presence_weight:.4f}/"
            f"{loss_fn.lovasz_weight:.4f}/"
            f"{loss_fn.boundary_weight:.4f} "
            f"world_size={world_size}",
            flush=True,
        )
    log_path = args.output_dir / "train.jsonl"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    start_time = time.time()
    model.train()
    enforce_frozen_eval(model.module if distributed else model)
    optimizer.zero_grad(set_to_none=True)
    pcgrad_accumulators = (
        new_gradient_accumulators(
            len(pcgrad_buckets),
            pcgrad_probe_parameters,
        )
        if pcgrad_buckets is not None
        else None
    )
    pcgrad_last_stats = None
    latest_metrics = None
    for epoch in range(start_epoch, args.epochs):
        if hasattr(train_sampler, "set_epoch"):
            train_sampler.set_epoch(epoch)
        for batch_index, batch in enumerate(train_loader):
            if args.max_steps and step >= args.max_steps:
                break
            group_start = (batch_index // args.grad_accum) * args.grad_accum
            accumulation_target = min(
                args.grad_accum,
                len(train_loader) - group_start,
            )
            optimizer_step = (
                (batch_index + 1) % args.grad_accum == 0
                or batch_index + 1 == len(train_loader)
                or (args.max_steps and step + 1 >= args.max_steps)
            )
            batch = move_batch(batch, device)
            loss_weight = batch.aic_loss_weights.mean()
            if pcgrad_accumulators is not None:
                cpu_rng_state = torch.get_rng_state()
                cuda_rng_state = (
                    torch.cuda.get_rng_state(device)
                    if device.type == "cuda"
                    else None
                )
                pcgrad_synchronization = (
                    model.no_sync() if distributed else nullcontext()
                )
                try:
                    with pcgrad_synchronization:
                        with torch.autocast(
                            device_type=device.type,
                            dtype=amp_dtype,
                            enabled=device.type == "cuda",
                        ):
                            pcgrad_closed_logits, _, _ = model(batch)
                        bucket_losses = bucketed_weighted_cross_entropy(
                            pcgrad_closed_logits,
                            batch.aic_labels,
                            batch.aic_supervised_classes,
                            loss_fn.class_weights,
                            pcgrad_buckets,
                        )
                        ce_scale = (
                            1.0
                            if batch.aic_sources == ["pseudo"]
                            else loss_fn.ce_weight
                        )
                        for bucket_index, bucket_loss in enumerate(bucket_losses):
                            bucket_gradients = torch.autograd.grad(
                                bucket_loss
                                * loss_weight
                                * ce_scale
                                / accumulation_target,
                                pcgrad_probe_parameters,
                                retain_graph=bucket_index + 1 < len(bucket_losses),
                                allow_unused=True,
                            )
                            add_gradients(
                                pcgrad_accumulators[bucket_index],
                                bucket_gradients,
                            )
                finally:
                    torch.set_rng_state(cpu_rng_state)
                    if cuda_rng_state is not None:
                        torch.cuda.set_rng_state(cuda_rng_state, device=device)
            synchronization = (
                model.no_sync()
                if distributed and not optimizer_step
                else nullcontext()
            )
            with synchronization:
                with torch.autocast(
                    device_type=device.type,
                    dtype=amp_dtype,
                    enabled=device.type == "cuda",
                ):
                    closed_logits, mask_logits, presence_logits = model(batch)
                    if batch.aic_sources == ["pseudo"]:
                        losses = pseudo_cross_entropy_loss(
                            closed_logits,
                            batch.aic_labels,
                            batch.aic_supervised_classes,
                            loss_fn.class_weights,
                            soft_probabilities=batch.aic_soft_probabilities,
                            soft_loss_weight=args.pseudo_soft_loss_weight,
                            soft_full_pixels=args.pseudo_soft_full_pixels,
                        )
                    else:
                        losses = loss_fn(
                            closed_logits,
                            mask_logits,
                            presence_logits,
                            batch.aic_labels,
                            supervised_classes=batch.aic_supervised_classes,
                        )
                    distill_loss = closed_logits.sum() * 0.0
                    use_distillation = (
                        teacher_model is not None
                        and (
                            not args.distill_keep_only
                            or bool((batch.aic_loss_weights >= 0.999).all())
                        )
                    )
                    if use_distillation:
                        with torch.no_grad():
                            teacher_logits, _, _ = teacher_model(batch)
                        distill_loss = confidence_weighted_kl(
                            closed_logits,
                            teacher_logits,
                            batch.aic_labels,
                            temperature=args.distill_temperature,
                        )
                        losses["loss"] = (
                            losses["loss"]
                            + args.distill_weight * distill_loss
                        )
                    losses["loss_distill"] = distill_loss.detach()
                    scaled_loss = (
                        losses["loss"] * loss_weight / accumulation_target
                    )
                if not torch.isfinite(losses["loss"]):
                    diagnostics = {
                        key: {
                            "value": (
                                float(value.detach().float().item())
                                if value.numel() == 1
                                else None
                            ),
                            "finite": bool(torch.isfinite(value).all().item()),
                        }
                        for key, value in losses.items()
                    }
                    diagnostics.update(
                        {
                            "names": list(batch.aic_names),
                            "sources": list(batch.aic_sources),
                            "label_ids": sorted(
                                torch.unique(batch.aic_labels).tolist()
                            ),
                            "closed_logits_finite": bool(
                                torch.isfinite(closed_logits).all().item()
                            ),
                            "closed_logits_abs_max": float(
                                closed_logits.float().abs().nan_to_num().max().item()
                            ),
                        }
                    )
                    raise FloatingPointError(
                        f"Non-finite training loss at epoch={epoch}, "
                        f"step={step}: {diagnostics}"
                    )
                scaled_loss.backward()

            if optimizer_step:
                if pcgrad_accumulators is not None:
                    average_gradients_across_ranks(pcgrad_accumulators)
                    projected_gradients, conflicts = project_conflicting_gradients(
                        pcgrad_accumulators,
                        conflict_cosine_threshold=(
                            args.pcgrad_conflict_cosine_threshold
                        ),
                        anchor_index=pcgrad_anchor_index,
                    )
                    correction_norm = apply_gradient_correction(
                        pcgrad_probe_parameters,
                        pcgrad_accumulators,
                        projected_gradients,
                    )
                    pcgrad_last_stats = {
                        "pcgrad_conflict_count": len(conflicts),
                        "pcgrad_conflicts": [
                            {
                                "left_bucket": list(pcgrad_buckets[left]),
                                "right_bucket": list(pcgrad_buckets[right]),
                                "dot": dot,
                            }
                            for left, right, dot in conflicts
                        ],
                        "pcgrad_bucket_gradient_norms": [
                            float(group_norm_square(group).sqrt().item())
                            for group in pcgrad_accumulators
                        ],
                        "pcgrad_correction_norm": correction_norm,
                    }
                    pcgrad_accumulators = new_gradient_accumulators(
                        len(pcgrad_buckets),
                        pcgrad_probe_parameters,
                    )
                gradient_norm = torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    max_norm=0.5,
                )
                optimizer.step()
                if ema is not None:
                    ema.update(model.module if distributed else model)
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            else:
                gradient_norm = None

            step += 1
            if step == 1 or step % args.log_every == 0:
                record = {
                    "epoch": epoch,
                    "step": step,
                    "loss": float(losses["loss"].item()),
                    "loss_ce": float(losses["loss_ce"].item()),
                    "loss_dice": float(losses["loss_dice"].item()),
                    "loss_binary": float(losses["loss_binary"].item()),
                    "loss_presence": float(losses["loss_presence"].item()),
                    "loss_lovasz": float(losses["loss_lovasz"].item()),
                    "loss_boundary": float(losses["loss_boundary"].item()),
                    "loss_distill": float(losses["loss_distill"].item()),
                    "learning_rates": [
                        group["lr"] for group in optimizer.param_groups
                    ],
                    "gradient_norm": (
                        float(gradient_norm.item())
                        if gradient_norm is not None
                        else None
                    ),
                    "loss_weight": float(loss_weight.item()),
                    "sources": batch.aic_sources,
                    "elapsed_sec": time.time() - start_time,
                    "cuda_peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0,
                    "cuda_peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30 if device.type == "cuda" else 0,
                }
                if pcgrad_last_stats is not None:
                    record.update(pcgrad_last_stats)
                if rank == 0:
                    with log_path.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(record) + "\n")
                    print(json.dumps(record), flush=True)
        if args.max_steps and step >= args.max_steps:
            break

        evaluation_model = model.module if distributed else model
        if ema is not None:
            with ema.apply(evaluation_model):
                metrics, _ = evaluate(
                    evaluation_model,
                    val_loader,
                    loss_fn,
                    device,
                    amp_dtype,
                )
            metrics["evaluated_weights"] = "ema"
            metrics["ema_decay"] = ema.decay
            metrics["ema_updates"] = ema.num_updates
        else:
            metrics, _ = evaluate(
                evaluation_model,
                val_loader,
                loss_fn,
                device,
                amp_dtype,
            )
            metrics["evaluated_weights"] = "online"
        metrics["epoch"] = epoch
        metrics["step"] = step
        selection_metric_name = (
            "miou_present"
            if args.primary_source == "general"
            else "miou"
        )
        selection_metric = metrics[selection_metric_name]
        metrics["selection_metric_name"] = selection_metric_name
        metrics["selection_metric"] = selection_metric
        latest_metrics = metrics
        improved = selection_metric > best_miou + args.min_delta
        if improved:
            best_miou = selection_metric
            stale_epochs = 0
        else:
            stale_epochs += 1
        if rank == 0:
            with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
                json.dump(metrics, handle, indent=2)
            with (args.output_dir / "metrics_history.jsonl").open(
                "a",
                encoding="utf-8",
            ) as handle:
                handle.write(json.dumps(metrics) + "\n")
            print(json.dumps({"validation": metrics}), flush=True)
            save_checkpoint(
                args.output_dir / "checkpoint_last.pt",
                model.module if distributed else model,
                optimizer,
                epoch=epoch,
                step=step,
                metrics=metrics,
                args=args,
                scheduler=scheduler,
                include_optimizer=not args.no_save_optimizer,
                best_miou=best_miou,
                ema=ema,
            )
            if improved:
                with (args.output_dir / "best_metrics.json").open(
                    "w",
                    encoding="utf-8",
                ) as handle:
                    json.dump(metrics, handle, indent=2)
                if ema is not None:
                    with ema.apply(evaluation_model):
                        save_checkpoint(
                            args.output_dir / "checkpoint_best.pt",
                            evaluation_model,
                            optimizer,
                            epoch=epoch,
                            step=step,
                            metrics=metrics,
                            args=args,
                            include_optimizer=False,
                            best_miou=best_miou,
                        )
                else:
                    save_checkpoint(
                        args.output_dir / "checkpoint_best.pt",
                        evaluation_model,
                        optimizer,
                        epoch=epoch,
                        step=step,
                        metrics=metrics,
                        args=args,
                        include_optimizer=False,
                        best_miou=best_miou,
                    )
        stop_tensor = torch.tensor(
            [
                int(
                    args.patience > 0
                    and stale_epochs >= args.patience
                )
            ],
            dtype=torch.int64,
            device=device,
        )
        if distributed:
            dist.broadcast(stop_tensor, src=0)
        if bool(stop_tensor.item()):
            if rank == 0:
                print(
                    f"Early stopping at epoch {epoch}; best_miou={best_miou:.6f}",
                    flush=True,
                )
            break

    final_epoch = locals().get("epoch", start_epoch - 1)
    if latest_metrics is None:
        evaluation_model = model.module if distributed else model
        if ema is not None:
            with ema.apply(evaluation_model):
                metrics, _ = evaluate(
                    evaluation_model,
                    val_loader,
                    loss_fn,
                    device,
                    amp_dtype,
                )
            metrics["evaluated_weights"] = "ema"
            metrics["ema_decay"] = ema.decay
            metrics["ema_updates"] = ema.num_updates
        else:
            metrics, _ = evaluate(
                evaluation_model,
                val_loader,
                loss_fn,
                device,
                amp_dtype,
            )
            metrics["evaluated_weights"] = "online"
        metrics["epoch"] = final_epoch
        metrics["step"] = step
    else:
        metrics = latest_metrics
    if rank == 0:
        with (args.output_dir / "final_metrics.json").open(
            "w",
            encoding="utf-8",
        ) as handle:
            json.dump(metrics, handle, indent=2)
        if args.smoke or args.save_final_checkpoint:
            evaluation_model = model.module if distributed else model
            if ema is not None:
                with ema.apply(evaluation_model):
                    save_checkpoint(
                        args.output_dir / "checkpoint_final.pt",
                        evaluation_model,
                        optimizer,
                        epoch=final_epoch,
                        step=step,
                        metrics=metrics,
                        args=args,
                        scheduler=scheduler,
                        include_optimizer=False,
                        best_miou=best_miou,
                    )
            else:
                save_checkpoint(
                    args.output_dir / "checkpoint_final.pt",
                    evaluation_model,
                    optimizer,
                    epoch=final_epoch,
                    step=step,
                    metrics=metrics,
                    args=args,
                    scheduler=scheduler,
                    include_optimizer=False,
                    best_miou=best_miou,
                )
        print(json.dumps({"final_validation": metrics}), flush=True)
    if distributed:
        dist.barrier()
        dist.destroy_process_group()
    del run_lock
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
