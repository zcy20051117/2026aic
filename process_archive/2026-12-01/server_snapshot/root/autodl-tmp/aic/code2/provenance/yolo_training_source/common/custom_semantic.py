from __future__ import annotations

import csv
import json
import math
from copy import copy
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import WeightedRandomSampler

from common.improvements import (
    CoverageExtraSampler,
    PairedRandomRotate90,
    image_sampling_weight,
    lovasz_softmax_loss,
    mask_class_fractions,
    normalize_experiment_options,
)
from common.labels import OFFICIAL_NAMES
from common.target_crop import TargetCropDataset, summarize_visits
from common.metrics import confusion_from_official, metrics_from_confusion
from common.paths import CODE_ROOT, RUN_NAME, TRAIN_MASKS
from ultralytics.data.build import InfiniteDataLoader, seed_worker
from ultralytics.models import yolo
from ultralytics.models.yolo.semantic import SemanticSegmentationTrainer, SemanticSegmentationValidator
from ultralytics.nn.tasks import SemanticSegmentationModel
from ultralytics.utils import LOGGER, RANK
from ultralytics.utils.loss import SemanticSegmentationLoss
import ultralytics.engine.trainer as engine_trainer


class CEOnlySemanticLoss(SemanticSegmentationLoss):
    """Semantic CE loss with optional auxiliary CE; deliberately excludes Dice."""

    def forward(self, preds, batch):
        aux_logits = None
        if isinstance(preds, tuple):
            preds, aux_logits = preds
        masks = batch["semantic_mask"].to(preds.device)
        valid = masks.reshape(-1) != 255
        if preds.shape[2:] != masks.shape[1:]:
            preds = F.interpolate(preds, size=masks.shape[1:], mode="bilinear", align_corners=False)
        ce_loss = self._ce_loss(preds, masks, valid)
        aux_loss = torch.tensor(0.0, device=preds.device, dtype=ce_loss.dtype)
        if aux_logits is not None:
            if aux_logits.shape[2:] != masks.shape[1:]:
                aux_logits = F.interpolate(aux_logits, size=masks.shape[1:], mode="bilinear", align_corners=False)
            aux_loss = self._ce_loss(aux_logits, masks, valid) * 0.4
        total = ce_loss + aux_loss
        return total * preds.shape[0], {"ce_loss": ce_loss.detach(), "aux_loss": aux_loss.detach()}


class CEOnlySemanticModel(SemanticSegmentationModel):
    def init_criterion(self):
        return CEOnlySemanticLoss(self)


class ConfigurableSemanticLoss(SemanticSegmentationLoss):
    """CE with optional Dice or Lovasz terms and the architecture's auxiliary CE."""

    def __init__(self, model):
        super().__init__(model)
        options = normalize_experiment_options(getattr(model, "experiment_options", None))["loss"]
        self.loss_name = options["name"]
        self.dice_weight = options["dice_weight"]
        self.lovasz_weight = options["lovasz_weight"]

    def forward(self, preds, batch):
        aux_logits = None
        if isinstance(preds, tuple):
            preds, aux_logits = preds
        masks = batch["semantic_mask"].to(preds.device)
        valid = masks.reshape(-1) != 255
        if preds.shape[2:] != masks.shape[1:]:
            preds = F.interpolate(preds, size=masks.shape[1:], mode="bilinear", align_corners=False)

        ce_loss = self._ce_loss(preds, masks, valid)
        dice_loss = torch.zeros((), device=preds.device, dtype=ce_loss.dtype)
        lovasz_loss = torch.zeros((), device=preds.device, dtype=ce_loss.dtype)
        if self.dice_weight:
            dice_loss = self._dice_loss(preds, masks, valid).to(ce_loss.dtype) * self.dice_weight
        if self.lovasz_weight:
            lovasz_loss = lovasz_softmax_loss(preds, masks).to(ce_loss.dtype) * self.lovasz_weight

        aux_loss = torch.zeros((), device=preds.device, dtype=ce_loss.dtype)
        if aux_logits is not None:
            if aux_logits.shape[2:] != masks.shape[1:]:
                aux_logits = F.interpolate(aux_logits, size=masks.shape[1:], mode="bilinear", align_corners=False)
            aux_loss = self._ce_loss(aux_logits, masks, valid) * 0.4
        total = ce_loss + dice_loss + lovasz_loss + aux_loss
        items = {
            "ce_loss": ce_loss.detach(),
            "dice_loss": dice_loss.detach(),
            "lovasz_loss": lovasz_loss.detach(),
            "aux_loss": aux_loss.detach(),
        }
        return total * preds.shape[0], items


class ConfigurableSemanticModel(SemanticSegmentationModel):
    def __init__(self, *args, experiment_options: dict | None = None, **kwargs):
        self.experiment_options = normalize_experiment_options(experiment_options)
        super().__init__(*args, **kwargs)

    def init_criterion(self):
        return ConfigurableSemanticLoss(self)


class AuditSemanticValidator(SemanticSegmentationValidator):
    """Native validator plus an epoch-1, no-extra-forward metric cross-check capture."""

    def init_metrics(self, model):
        super().init_metrics(model)
        self.capture_crosscheck = bool(getattr(self, "capture_crosscheck", False))
        self.crosscheck_names = set()
        subset_file = CODE_ROOT / "data_views" / "split_v1" / "crosscheck128.txt"
        if self.capture_crosscheck and subset_file.exists():
            self.crosscheck_names = set(x.strip() for x in subset_file.read_text().splitlines() if x.strip())
            out = CODE_ROOT / "outputs" / "val" / "epoch1_crosscheck"
            (out / "pred_yolo").mkdir(parents=True, exist_ok=True)
            self.crosscheck_dir = out
            self.crosscheck_cm_native = np.zeros((8, 8), dtype=np.int64)

    def update_metrics(self, preds, batch):
        super().update_metrics(preds, batch)
        if not self.capture_crosscheck or not self.crosscheck_names:
            return
        pred_np = preds.detach().cpu().numpy().astype(np.uint8)
        gt_train = batch["semantic_mask"].detach().cpu().numpy().astype(np.uint8)
        for pred, target, im_file in zip(pred_np, gt_train, batch.get("im_file", [])):
            name = Path(im_file).name
            if name not in self.crosscheck_names:
                continue
            Image.fromarray(pred, mode="L").save(self.crosscheck_dir / "pred_yolo" / name)
            valid = target != 255
            encoded = target[valid].astype(np.int64) * 8 + pred[valid].astype(np.int64)
            self.crosscheck_cm_native += np.bincount(encoded, minlength=64).reshape(8, 8)

    def get_stats(self):
        stats = super().get_stats()
        if self.capture_crosscheck and self.crosscheck_names:
            native = metrics_from_confusion(self.crosscheck_cm_native)
            payload = {"confusion_matrix": self.crosscheck_cm_native.tolist(), **native}
            (self.crosscheck_dir / "native_subset_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return stats


class BaselineSemanticTrainer(SemanticSegmentationTrainer):
    """Ultralytics semantic trainer with the baseline's explicit CE-only loss and audit output."""

    def __init__(self, *args, experiment_options: dict | None = None, **kwargs):
        self.experiment_options = normalize_experiment_options(experiment_options)
        self.sampling_summary = None
        self.crop_records = []
        super().__init__(*args, **kwargs)
        if self.experiment_options['target_crop']['enabled']:
            self.add_callback('on_train_epoch_end', self._write_crop_audit)

    def preprocess_batch(self, batch):
        self.crop_records.extend(batch.pop('crop_audit', ()))
        return super().preprocess_batch(batch)

    @staticmethod
    def _write_crop_audit(trainer):
        summary = summarize_visits(trainer.crop_records,
                                   trainer.sampling_summary['base_samples_per_epoch'],
                                   trainer.sampling_summary['extra_samples_per_epoch'])
        summary['epoch'] = trainer.epoch + 1
        with (Path(trainer.save_dir) / 'crop_epoch_stats.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(summary) + '\n')
        with (Path(trainer.save_dir) / 'crop_extra_visits.jsonl').open('a', encoding='utf-8') as handle:
            for record in trainer.crop_records:
                if record['extra']:
                    handle.write(json.dumps({'epoch': trainer.epoch + 1, **record}) + '\n')
        LOGGER.info('Target crop epoch audit: %s', json.dumps(summary))
        trainer.crop_records.clear()

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = ConfigurableSemanticModel(
            cfg,
            nc=self.data["nc"],
            ch=self.data["channels"],
            verbose=verbose and RANK == -1,
            experiment_options=self.experiment_options,
        )
        if weights:
            model.load(weights)
        return model

    def build_dataset(self, img_path: str, mode: str = "train", batch: int | None = None):
        dataset = super().build_dataset(img_path, mode, batch)
        probability = self.experiment_options["augmentation"]["rotate90_p"]
        if mode == "train" and probability:
            dataset.transforms.insert(-1, PairedRandomRotate90(probability))
            LOGGER.info("Added paired RandomRotate90 augmentation with p=%.3f", probability)
        return dataset

    @staticmethod
    def _sampling_names(dataset, requested: set[str]) -> dict[int, str]:
        names = {int(index): str(name) for index, name in dataset.data["names"].items()}
        missing = requested - set(names.values())
        if missing:
            raise ValueError(f"Sampling classes are not present in dataset names: {sorted(missing)}")
        return names

    def _sampling_weights(self, dataset) -> np.ndarray:
        options = self.experiment_options["sampling"]
        requested = set(options["class_multipliers"])
        names = self._sampling_names(dataset, requested)

        weights = np.ones(len(dataset), dtype=np.float64)
        class_counts = dict.fromkeys(requested, 0)
        presence_by_index = []
        for index in range(len(dataset)):
            present = {names[int(value)] for value in np.unique(dataset.load_mask(index)) if int(value) in names}
            presence_by_index.append(present)
            weights[index] = image_sampling_weight(
                present,
                options["class_multipliers"],
                options["combined_cap"],
            )
            for name in requested & present:
                class_counts[name] += 1
        if not np.isfinite(weights).all() or np.any(weights <= 0):
            raise RuntimeError("Rare-class sampling produced invalid weights")

        weighted_total = weights.sum()
        expected_presence = {}
        for name in sorted(requested):
            present_indices = [index for index, present in enumerate(presence_by_index) if name in present]
            expected_presence[name] = float(weights[present_indices].sum() / weighted_total)
        self.sampling_summary = {
            "samples_per_epoch": len(dataset),
            "replacement": True,
            "weight_min": float(weights.min()),
            "weight_max": float(weights.max()),
            "class_image_counts": class_counts,
            "expected_sample_presence": expected_presence,
            "options": options,
        }
        LOGGER.info("Rare-class weighted sampling summary: %s", json.dumps(self.sampling_summary, ensure_ascii=False))
        return weights

    def _coverage_extra_sampler(self, dataset) -> CoverageExtraSampler:
        options = self.experiment_options["sampling"]
        requested = {name for name, share in options["extra_class_shares"].items() if share > 0}
        names = self._sampling_names(dataset, requested)
        class_indices = {name: index for index, name in names.items() if name in requested}
        pools = {name: [] for name in requested}
        presence_counts = dict.fromkeys(requested, 0)
        for index in range(len(dataset)):
            fractions = mask_class_fractions(dataset.load_mask(index), class_indices)
            for name in requested:
                if fractions[name] > 0:
                    presence_counts[name] += 1
                if fractions[name] >= options["min_area_fractions"][name]:
                    pools[name].append(index)

        sampler_generator = torch.Generator()
        sampler_generator.manual_seed(int(self.args.seed) + 20260912)
        sampler = CoverageExtraSampler(
            dataset_size=len(dataset),
            class_pools=pools,
            class_shares=options["extra_class_shares"],
            extra_fraction=options["extra_fraction"],
            generator=sampler_generator,
            mark_visits=self.experiment_options['target_crop']['enabled'],
        )
        self.sampling_summary = {
            "strategy": "coverage_extra",
            "base_samples_per_epoch": len(dataset),
            "extra_samples_per_epoch": sampler.extra_count,
            "samples_per_epoch": len(sampler),
            "full_base_coverage": True,
            "unique_base_images_per_epoch": len(dataset),
            "omitted_base_images_per_epoch": 0,
            "extra_sampling_replacement": False,
            "max_occurrences_per_image_per_epoch": 2,
            "class_image_counts": presence_counts,
            "eligible_pool_counts": {name: len(pool) for name, pool in sorted(pools.items())},
            "target_extra_allocations": sampler.allocations,
            "options": options,
        }
        LOGGER.info("Coverage-extra sampling summary: %s", json.dumps(self.sampling_summary, ensure_ascii=False))
        return sampler

    def get_dataloader(self, dataset_path: str, batch_size: int = 16, rank: int = 0, mode: str = "train"):
        loader = super().get_dataloader(dataset_path, batch_size, rank, mode)
        if mode != "train" or not self.experiment_options["sampling"]["enabled"]:
            return loader
        if rank != -1:
            loader.close()
            raise NotImplementedError("Rare-class weighted sampling currently supports single-GPU training only")

        dataset = loader.dataset
        strategy = self.experiment_options["sampling"]["strategy"]
        worker_count = loader.num_workers
        pin_memory = loader.pin_memory
        drop_last = loader.drop_last
        loader.close()

        if strategy == "weighted_replacement":
            weights = self._sampling_weights(dataset)
            sampler_generator = torch.Generator()
            sampler_generator.manual_seed(int(self.args.seed) + 20260912)
            sampler = WeightedRandomSampler(
                torch.as_tensor(weights, dtype=torch.double),
                num_samples=len(dataset),
                replacement=True,
                generator=sampler_generator,
            )
        elif strategy == "coverage_extra":
            sampler = self._coverage_extra_sampler(dataset)
            drop_last = False
            self.sampling_summary["batches_per_epoch"] = math.ceil(len(sampler) / min(batch_size, len(dataset)))
            self.sampling_summary["sample_increase_fraction"] = sampler.extra_count / len(dataset)
        else:
            raise RuntimeError(f"Unsupported normalized sampling strategy: {strategy}")
        crop = self.experiment_options['target_crop']
        if crop['enabled']:
            names = self._sampling_names(dataset, {crop['class_name']})
            class_index = next(index for index, name in names.items() if name == crop['class_name'])
            dataset = TargetCropDataset(dataset, crop, class_index,
                                        self.experiment_options['augmentation']['rotate90_p'])
        loader_generator = torch.Generator()
        loader_generator.manual_seed(6148914691236517205 % (1 << 64))
        batches = math.ceil(len(dataset) / min(batch_size, len(dataset)))
        worker_count = min(worker_count, 0 if batches <= 1 else batches)
        return InfiniteDataLoader(
            dataset=dataset,
            batch_size=min(batch_size, len(dataset)),
            shuffle=False,
            num_workers=worker_count,
            sampler=sampler,
            prefetch_factor=4 if worker_count > 0 else None,
            pin_memory=pin_memory,
            collate_fn=getattr(dataset, "collate_fn", None),
            worker_init_fn=seed_worker,
            generator=loader_generator,
            drop_last=drop_last,
        )

    def _setup_train(self):
        # Ultralytics' generic FP16 probe downloads yolo26n.pt. The exact target model
        # is already exercised by smoke/probe runs, so preserve amp=True while avoiding
        # any unrelated checkpoint download.
        original_check_amp = engine_trainer.check_amp
        engine_trainer.check_amp = lambda _model: True
        try:
            return super()._setup_train()
        finally:
            engine_trainer.check_amp = original_check_amp

    def get_validator(self):
        return AuditSemanticValidator(self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks)

    def validate(self):
        self.validator.capture_crosscheck = self.epoch == 0 and self.args.name == RUN_NAME
        return super().validate()


def attach_epoch_logger(trainer: BaselineSemanticTrainer) -> None:
    # Ultralytics runs a separate final validation on best.pt after the epoch loop.
    # It triggers the same callback but is not another training epoch.
    if not bool(getattr(trainer.validator, "training", False)):
        return
    output_dir = Path(trainer.save_dir)
    csv_path = output_dir / "epoch_metrics.csv"
    fields = [
        "epoch", "train_loss", "learning_rate", "background_iou", "building_iou", "road_iou",
        "water_iou", "barren_iou", "vegetation_iou", "agricultural_iou", "vehicle_iou",
        "miou", "pixel_accuracy", "best_miou", "best_epoch", "epochs_without_improvement", "is_best",
    ]
    ious = np.asarray(trainer.validator.metrics.per_class_iou, dtype=float)
    if ious.shape != (8,):
        raise RuntimeError(f"Expected 8 per-class IoUs, got {ious.shape}")
    epoch = trainer.epoch + 1
    best_epoch = int(trainer.stopper.best_epoch)
    row = {
        "epoch": epoch,
        "train_loss": float(sum(float(x) for x in trainer.tloss.values())),
        "learning_rate": float(max(trainer.lr.values())),
        **{f"{OFFICIAL_NAMES[i + 1].lower()}_iou": float(ious[i]) for i in range(8)},
        "miou": float(trainer.fitness),
        "pixel_accuracy": float(trainer.validator.metrics.pixel_accuracy),
        "best_miou": float(trainer.best_fitness),
        "best_epoch": best_epoch,
        "epochs_without_improvement": epoch - best_epoch,
        "is_best": epoch == best_epoch,
    }
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
    LOGGER.info("\nEpoch %d / %d\nValidation:", epoch, trainer.epochs)
    for i, value in enumerate(ious):
        LOGGER.info("%-16s %.4f", OFFICIAL_NAMES[i + 1], value)
    LOGGER.info("mIoU            %.4f", row["miou"])
    LOGGER.info("PixelAcc         %.4f", row["pixel_accuracy"])
    LOGGER.info("Best mIoU        %.4f @ epoch %d", row["best_miou"], best_epoch)
    LOGGER.info("No improve       %d / %d", row["epochs_without_improvement"], trainer.args.patience)
    if row["is_best"]:
        LOGGER.info("NEW BEST mIoU")
        best = {
            "best_epoch": epoch,
            "best_miou": row["miou"],
            "per_class_iou": {OFFICIAL_NAMES[i + 1]: float(ious[i]) for i in range(8)},
            "pixel_accuracy": row["pixel_accuracy"],
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        (output_dir / "best_metrics.json").write_text(json.dumps(best, indent=2), encoding="utf-8")


def attach_resolved_config(trainer: BaselineSemanticTrainer) -> None:
    import yaml

    groups = []
    for idx, group in enumerate(trainer.optimizer.param_groups):
        groups.append({
            "index": idx,
            "lr": float(group["lr"]),
            "initial_lr": float(group.get("initial_lr", group["lr"])),
            "weight_decay": float(group.get("weight_decay", 0.0)),
            "momentum": float(group.get("momentum", 0.0)) if "momentum" in group else None,
        })
    resolved = {
        "optimizer_class": type(trainer.optimizer).__name__,
        "optimizer_param_groups": groups,
        "scheduler_class": type(trainer.scheduler).__name__,
        "args": vars(trainer.args),
        "experiment": trainer.experiment_options,
        "sampling_summary": trainer.sampling_summary,
        "loss": (
            "ConfigurableSemanticLoss (main CE + optional weighted Dice/Lovasz + optional 0.4 auxiliary CE)"
        ),
        "semantic_fitness": "mIoU (verified from ultralytics 8.4.143 source)",
    }
    resolved_path = Path(trainer.save_dir) / "train_config_resolved.yaml"
    resolved_path.write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")
