from __future__ import annotations
import random
from pathlib import Path
import numpy as np
import torch

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def seed_worker(_worker_id):
    seed=torch.initial_seed()%2**32
    random.seed(seed); np.random.seed(seed)
    torch.set_num_threads(1)

def build_model(config):
    from .models.adapter import TrainableDINOv3Adapter
    from .models.backbone import load_frozen_dinov3_vitl16
    from .models.mask2former import TrainableMask2FormerHead
    from .models.model import DualEncoderMask2Former,SingleEncoderMask2Former
    c=config['model']
    dino=load_frozen_dinov3_vitl16(Path(c['dino_weights']))
    adapter=TrainableDINOv3Adapter(dino,interaction_indexes=c['interaction_indexes'],
        pretrain_size=c['adapter_pretrain_size'],conv_inplane=c['adapter_conv_inplane'],
        deform_num_heads=c['adapter_deform_heads'],drop_path_rate=c['adapter_drop_path'],
        block_fusion_groups=c.get('block_fusion_groups'),
        with_cp=False,convert_sync_batchnorm=True)
    if c.get('encoder','dual')=='dual':
        from .models.yolo import FrozenYOLOBackbone
        from .models.fusion import MultiScaleFusion
        yolo=FrozenYOLOBackbone(c['yolo_weights'])
        fusion=MultiScaleFusion(dino_channels=dino.embed_dim,channels=c['fusion_channels'])
    decoder_keys=['num_classes','hidden_dim','mask_dim','conv_dim','pixel_decoder_encoder_layers',
                  'pixel_decoder_attention_heads','pixel_decoder_ffn_dim','transformer_decoder_layers',
                  'transformer_decoder_attention_heads','transformer_decoder_ffn_dim','num_queries','dropout','common_stride']
    decoder=TrainableMask2FormerHead(input_channels=c['fusion_channels'],**{k:c[k] for k in decoder_keys})
    if c.get('encoder')=='dino':
        return SingleEncoderMask2Former(adapter,decoder,channels=c['fusion_channels'],fft=c.get('fft'))
    return DualEncoderMask2Former(adapter,yolo,fusion,decoder)

def build_criterion(config,records):
    from .losses.matcher import HungarianMatcher
    from .losses.criterion import SourceWeightedSetCriterion
    c=config['loss']
    sampling={k:c[k] for k in ['num_points','oversample_ratio','importance_sample_ratio']}
    matcher=HungarianMatcher(class_cost=c['class_weight'],mask_cost=c['mask_weight'],dice_cost=c['dice_weight'],**sampling)
    hard=config['data']['hard_source_weight']
    expected=sum(hard if r[2]=='trainadd' else 1. for r in records)/len(records)
    return SourceWeightedSetCriterion(num_classes=8,matcher=matcher,hard_source_weight=hard,
        expected_source_weight=expected,**c)
