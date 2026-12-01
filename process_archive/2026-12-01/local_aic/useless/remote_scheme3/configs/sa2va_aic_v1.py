"""AIC Baseline V1.1: foreground-first training with pure-Background fallback."""

from mmengine.hooks import DistSamplerSeedHook, IterTimerHook, LoggerHook, ParamSchedulerHook
from mmengine.optim import AmpOptimWrapper, CosineAnnealingLR, LinearLR
from peft import LoraConfig
from torch.optim import AdamW
from transformers import AutoTokenizer, Qwen3VLProcessor
from xtuner.dataset.samplers import LengthGroupedSampler
from xtuner.engine.runner import TrainLoop
from xtuner.utils import PROMPT_TEMPLATE

from aic_sa2va.dataset import AICSa2VAOfficialDataset
from projects.sa2va.datasets import sa2va_collect_fn
from projects.sa2va.models import DirectResize, Sa2VAModel, Sam3TrackerTrainRunner
from projects.sa2va.models.mllm.qwen3vl import Qwen3VL
from third_parts.mmdet.models.losses import CrossEntropyLoss, DiceLoss


PROJECT_ROOT = "/root/autodl-tmp/aic/code2/sa2va_qwen3vl4b_sam3_v1"
HF_SNAPSHOT = PROJECT_ROOT + "/pretrained/sa2va_hf"
QWEN_VIEW = PROJECT_ROOT + "/pretrained/qwen3vl_view"
TRAIN_ROOT = "/root/autodl-tmp/aic/train"
TRAIN_LIST = "/root/autodl-tmp/aic/splits/v1/train.txt"
PROMPT_FILE = PROJECT_ROOT + "/prompts/prompts_v1.json"

batch_size = 1
accumulative_counts = 8
max_epochs = 8
warmup_ratio = 0.05
special_tokens = ["[SEG]", "<p>", "</p>", "<vp>", "</vp>"]
prompt_template = PROMPT_TEMPLATE.qwen_chat

tokenizer = dict(
    type=AutoTokenizer.from_pretrained,
    pretrained_model_name_or_path=QWEN_VIEW,
    trust_remote_code=False,
    padding_side="right",
)
extra_image_processor = dict(type=DirectResize, target_length=1008)

model = dict(
    type=Sa2VAModel,
    training_bs=batch_size,
    grounding_img_size=1008,
    special_tokens=special_tokens,
    pretrained_pth=HF_SNAPSHOT,
    loss_sample_points=True,
    frozen_sam2_decoder=False,
    arch_type="qwen",
    mllm=dict(
        type=Qwen3VL,
        model_path=HF_SNAPSHOT,
        freeze_llm=True,
        freeze_visual_encoder=True,
        llm_lora=dict(
            type=LoraConfig,
            r=128,
            lora_alpha=256,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=None,
        ),
    ),
    tokenizer=tokenizer,
    grounding_encoder=dict(type=Sam3TrackerTrainRunner, load_checkpoint=False),
    loss_mask=dict(
        type=CrossEntropyLoss,
        use_sigmoid=True,
        reduction="mean",
        loss_weight=2.0,
    ),
    loss_dice=dict(
        type=DiceLoss,
        use_sigmoid=True,
        activate=True,
        reduction="mean",
        naive_dice=True,
        eps=1.0,
        loss_weight=0.5,
    ),
)

train_dataset = dict(
    type=AICSa2VAOfficialDataset,
    name="AICHybridBackgroundV1_1",
    data_root=TRAIN_ROOT,
    split_file=TRAIN_LIST,
    prompt_file=PROMPT_FILE,
    seed=42,
    tokenizer=tokenizer,
    special_tokens=special_tokens,
    extra_image_processor=extra_image_processor,
    prompt_template=prompt_template,
    max_length=8192,
    arch_type="qwen",
    preprocessor=dict(
        type=Qwen3VLProcessor.from_pretrained,
        pretrained_model_name_or_path=QWEN_VIEW,
        trust_remote_code=False,
    ),
)

train_dataloader = dict(
    batch_size=batch_size,
    num_workers=4,
    persistent_workers=True,
    dataset=train_dataset,
    sampler=dict(
        type=LengthGroupedSampler,
        length_property="modality_length",
        per_device_batch_size=batch_size * accumulative_counts,
    ),
    collate_fn=dict(type=sa2va_collect_fn),
)

optim_wrapper = dict(
    type=AmpOptimWrapper,
    optimizer=dict(
        type=AdamW,
        lr=4e-5,
        betas=(0.9, 0.999),
        weight_decay=0.05,
    ),
    clip_grad=dict(max_norm=1.0, error_if_nonfinite=True),
    accumulative_counts=accumulative_counts,
    loss_scale="dynamic",
    dtype="bfloat16",
)
param_scheduler = [
    dict(
        type=LinearLR,
        start_factor=1e-5,
        by_epoch=True,
        begin=0,
        end=warmup_ratio * max_epochs,
        convert_to_iter_based=True,
    ),
    dict(
        type=CosineAnnealingLR,
        eta_min=0.0,
        by_epoch=True,
        begin=warmup_ratio * max_epochs,
        end=max_epochs,
        convert_to_iter_based=True,
    ),
]
train_cfg = dict(type=TrainLoop, max_epochs=max_epochs)

default_hooks = dict(
    timer=dict(type=IterTimerHook),
    logger=dict(type=LoggerHook, log_metric_by_epoch=False, interval=10),
    param_scheduler=dict(type=ParamSchedulerHook),
    sampler_seed=dict(type=DistSamplerSeedHook),
)
custom_hooks = []
env_cfg = dict(
    cudnn_benchmark=False,
    mp_cfg=dict(mp_start_method="fork", opencv_num_threads=0),
    dist_cfg=dict(backend="nccl"),
)
visualizer = None
log_level = "INFO"
load_from = None
resume = False
randomness = dict(seed=42, deterministic=True)
log_processor = dict(by_epoch=False)
