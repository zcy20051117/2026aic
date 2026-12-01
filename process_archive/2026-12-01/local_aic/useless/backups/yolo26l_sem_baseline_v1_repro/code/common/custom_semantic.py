from __future__ import annotations

import csv
import json
from copy import copy
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from common.labels import OFFICIAL_NAMES
from common.metrics import confusion_from_official, metrics_from_confusion
from common.paths import CODE_ROOT, TRAIN_MASKS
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

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = CEOnlySemanticModel(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose and RANK == -1)
        if weights:
            model.load(weights)
        return model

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
        self.validator.capture_crosscheck = self.epoch == 0 and self.args.name == "yolo26l_sem_baseline_v1"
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
        "loss": "CEOnlySemanticLoss (main CE + optional 0.4 auxiliary CE; no Dice)",
        "semantic_fitness": "mIoU (verified from ultralytics 8.4.143 source)",
    }
    (CODE_ROOT / "configs" / "train_config_resolved.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")
