from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
import yaml

from .models.adapter import TrainableDINOv3Adapter
from .models.backbone import load_frozen_dinov3_vitl16
from .models.upernet import DINOv3UPerNet, UPerNetHead


def load_config(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(_worker_id: int) -> None:
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def build_model(config: dict) -> DINOv3UPerNet:
    params = config["model"]
    backbone = load_frozen_dinov3_vitl16(Path(params["backbone_weights"]))
    adapter = TrainableDINOv3Adapter(
        backbone,
        interaction_indexes=list(params["interaction_indexes"]),
        pretrain_size=int(params["adapter_pretrain_size"]),
        conv_inplane=int(params["adapter_conv_inplane"]),
        deform_num_heads=int(params["adapter_deform_heads"]),
        drop_path_rate=float(params["adapter_drop_path"]),
        with_cp=False,
        convert_sync_batchnorm=True,
    )
    head = UPerNetHead(in_channels=int(backbone.embed_dim), channels=256, num_classes=8)
    return DINOv3UPerNet(adapter, head)
