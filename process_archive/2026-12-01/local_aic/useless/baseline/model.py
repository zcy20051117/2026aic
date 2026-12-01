"""Build the 8-class segmentation model from the full ADE20K checkpoint."""

import sys
from pathlib import Path

import torch

CODE4_ROOT = Path("/root/autodl-tmp/aic/code4")
SEGMENTATION_ROOT = CODE4_ROOT / "model/InternImage-master/segmentation"
CHECKPOINT = CODE4_ROOT / "model/upernet-internimagel/upernet_internimage_l_640_160k_ade20k.pth"
CONFIG = SEGMENTATION_ROOT / "configs/ade20k/upernet_internimage_l_640_160k_ade20k.py"
CLASSIFIER_KEYS = frozenset({
    "decode_head.conv_seg.weight", "decode_head.conv_seg.bias",
    "auxiliary_head.conv_seg.weight", "auxiliary_head.conv_seg.bias",
})


def select_pretrained_tensors(state):
    skipped = sorted(CLASSIFIER_KEYS.intersection(state))
    return {key: value for key, value in state.items() if key not in CLASSIFIER_KEYS}, skipped


def freeze_backbone(model):
    for parameter in model.backbone.parameters():
        parameter.requires_grad_(False)
    model.backbone.eval()
    return model


def set_head_train_mode(model):
    model.train()
    model.backbone.eval()


def build_model(checkpoint=CHECKPOINT):
    sys.path.insert(0, str(SEGMENTATION_ROOT))
    import mmseg_custom  # noqa: F401; registers InternImage and custom losses
    from mmcv import Config as MMCVConfig
    from mmseg.models import build_segmentor

    cfg = MMCVConfig.fromfile(str(CONFIG))
    cfg.model.pretrained = None
    cfg.model.backbone.init_cfg = None
    cfg.model.decode_head.num_classes = 8
    cfg.model.auxiliary_head.num_classes = 8
    model = build_segmentor(cfg.model)
    # mmap avoids eagerly materializing a second ~488 MiB checkpoint copy.
    checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    source = checkpoint_data.get("state_dict", checkpoint_data)
    if not isinstance(source, dict) or len(source) != 913:
        raise RuntimeError("unexpected ADE20K checkpoint tensor count")
    selected, skipped = select_pretrained_tensors(source)
    if set(skipped) != CLASSIFIER_KEYS:
        raise RuntimeError(f"expected four 150-class classifier tensors, got {skipped}")
    expected = model.state_dict()
    mismatched = [key for key, value in selected.items() if key not in expected or expected[key].shape != value.shape]
    if mismatched:
        raise RuntimeError(f"checkpoint/config shape mismatch: {mismatched[:12]}")
    result = model.load_state_dict(selected, strict=False)
    if set(result.missing_keys) != CLASSIFIER_KEYS or result.unexpected_keys:
        raise RuntimeError(f"unexpected checkpoint load result: {result}")
    freeze_backbone(model)
    report = {"source_tensors": len(source), "loaded_tensors": len(selected), "skipped": skipped}
    return model, report
