#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AIC 2026: 单 DINOv3 ViT-L/16 + Adapter + Mask2Former，全量训练单文件版。

版本：加入 LoveDA/FFT 之前的 dino_single_full35，模型、损失、数据增强、
梯度累积及学习率算法来自该次训练记录对应的源码。
数据：原 train + 原 val = 6832 张，加 1024 张 trainadd，共 7856 条/轮。
冻结 DINO；训练 SPM/Adapter、相邻 block 权重、投影及完整 Mask2Former。
batch=2，累积4次；AdamW lr=1e-4；35轮计划、3轮预热；trainadd权重0.5。
不做验证，不早停，每轮原子覆盖 last.pth。原标签0忽略，1..8映射0..7。

运行环境：Linux + NVIDIA CUDA，Python 3.12；已验证的库版本见 VERIFIED_ENV。
通用依赖：torch、torchvision、numpy、scipy、Pillow、PyYAML、omegaconf、
torchmetrics、termcolor。请使用匹配的 PyTorch/torchvision CUDA 版本。
不需要旧 aic_dual_m2f 目录或 dinov3 仓库；项目源码、官方必要源码、
配置和三个原始样本名单均以可读文本包含在本文件中，加载时在内存注册。
仍需自行提供数据图像/掩码和 DINO 预训练权重（本文件不包含大文件）。
官方 DINOv3 源码保留原版权头，完整许可见 THIRD_PARTY_LICENSES。

服务器现有环境：
  /root/autodl-tmp/aic/code2/.venv/bin/python dino_full_train_single.py --help
  /root/autodl-tmp/aic/code2/.venv/bin/python dino_full_train_single.py \
      --output /root/autodl-tmp/aic/code2/outputs/dino_full_single_new

复现原第25轮：保留35轮学习率计划，用 --stop-after-epoch 25 暂停。
不要使用 --epochs 25 代替；那会缩短并改变学习率曲线。
  python dino_full_train_single.py --output /data/run --stop-after-epoch 25
  python dino_full_train_single.py --resume /data/run/last.pth

迁移机器（原样本名单已内置；图像文件名应保持一致）：
  python dino_full_train_single.py --dino-weights /data/dino.pth \
      --images /data/train/images --masks /data/train/masks \
      --trainadd /data/trainadd --output /data/run

仅检查配置/数据，不启动训练：--data-check
真实1024分辨率短测（8条/轮、2轮）：--smoke-test --output /data/smoke
短测会改变轮数和预热，仅用于可运行性验证，不能用于比较分数。
"""
from __future__ import annotations
import argparse
from copy import deepcopy
import hashlib
import importlib.abc
import importlib.util
import json
import linecache
import os
from pathlib import Path
import sys

_BUNDLE_FILE = Path(__file__).resolve()
_SOURCES = {}
_PACKAGES = set()

DEFAULT_CONFIG = {'schema_version': 1,
 'seed': 42,
 'data': {'images_dir': '/root/train/images',
          'masks_dir': '/root/train/masks',
          'hard_images_dir': '/root/trainadd',
          'train_list': '/root/splits/v1/train.txt',
          'val_list': '/root/splits/v1/val.txt',
          'hard_list': '/root/splits/v1/trainadd.txt',
          'image_size': 1024,
          'original_count': 5464,
          'hard_count': 1024,
          'val_count': 1368,
          'hard_source_weight': 0.5,
          'split_mode': 'full'},
 'model': {'dino_weights': '/root/autodl-tmp/aic/code2/model/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth',
           'yolo_weights': None,
           'interaction_indexes': [5, 11, 17, 23],
           'adapter_pretrain_size': 1024,
           'adapter_conv_inplane': 64,
           'adapter_deform_heads': 16,
           'adapter_drop_path': 0.0,
           'fusion_channels': 256,
           'hidden_dim': 256,
           'mask_dim': 256,
           'conv_dim': 256,
           'pixel_decoder_encoder_layers': 6,
           'pixel_decoder_attention_heads': 8,
           'pixel_decoder_ffn_dim': 1024,
           'transformer_decoder_layers': 9,
           'transformer_decoder_attention_heads': 8,
           'transformer_decoder_ffn_dim': 2048,
           'num_queries': 100,
           'num_classes': 8,
           'common_stride': 4,
           'dropout': 0.0,
           'encoder': 'dino',
           'block_fusion_groups': [[4, 5, 6], [10, 11, 12], [16, 17, 18], [21, 22, 23]]},
 'loss': {'semantic_class_weights': [0.535, 0.662, 0.948, 1.129, 2.09, 0.528, 1.062, 3.0],
          'class_weight': 2.0,
          'mask_weight': 5.0,
          'dice_weight': 5.0,
          'no_object_weight': 0.1,
          'num_points': 12544,
          'oversample_ratio': 3.0,
          'importance_sample_ratio': 0.75},
 'training': {'output_dir': 'outputs/dino_full_single',
              'max_epochs': 35,
              'patience': None,
              'learning_rate': 0.0001,
              'weight_decay': 0.05,
              'warmup_epochs': 3,
              'warmup_start_factor': 0.001,
              'poly_power': 0.9,
              'min_learning_rate': 1e-06,
              'physical_batch_size': 2,
              'target_effective_batch': 8,
              'num_workers': 4,
              'bf16': True,
              'gradient_clip_norm': 1.0,
              'log_every_steps': 20,
              'initial_checkpoint': None},
 'augmentation': {'enabled': True,
                  'horizontal_flip_probability': 0.5,
                  'vertical_flip_probability': 0.5,
                  'rotation_probability': 0.5,
                  'color_jitter': {'brightness': 0.2,
                                   'contrast': 0.2,
                                   'saturation': 0.2,
                                   'hue': 0.04},
                  'scale_range': [0.9, 1.25],
                  'rare_crop_probability': 0.35,
                  'rare_crop_classes_official': [5, 8],
                  'rare_crop_side': 640},
 'validation': {'batch_size': 1, 'query_chunk': 20, 'loss_seed': 20261026, 'enabled': False},
 'diagnostics': {'train_limit': None, 'val_limit': None}}

VERIFIED_ENV = {'torch': '2.8.0+cu128', 'torchvision': '0.23.0+cu128', 'numpy': '2.3.2', 'scipy': '1.18.1', 'Pillow': '11.3.0', 'PyYAML': '6.0.2', 'omegaconf': '2.3.1', 'torchmetrics': '1.9.0', 'termcolor': '3.3.0'}

THIRD_PARTY_LICENSES = {'LICENSE.md': '# DINOv3 License\n\n*Last Updated: August 19, 2025*\n\n**“Agreement”** means the terms and conditions for use, reproduction, distribution and modification of the DINO Materials set forth herein.\n\n**“DINO Materials”** means, collectively, Documentation and the models, software and algorithms, including machine-learning model code, trained model weights, inference-enabling code, training-enabling code, fine-tuning enabling code, and other elements of the foregoing distributed by Meta and made available under this Agreement.\n\n**“Documentation”** means the specifications, manuals and documentation accompanying\nDINO Materials distributed by Meta.\n\n**“Licensee”** or **“you”** means you, or your employer or any other person or entity (if you are entering into this Agreement on such person or entity’s behalf), of the age required under applicable laws, rules or regulations to provide legal consent and that has legal authority to bind your employer or such other person or entity if you are entering in this Agreement on their behalf.\n\n**“Meta”** or **“we”** means Meta Platforms Ireland Limited (if you are located in or, if you are an entity, your principal place of business is in the EEA or Switzerland) or Meta Platforms, Inc. (if you are located outside of the EEA or Switzerland).\n\n**“Sanctions”** means any economic or trade sanctions or restrictions administered or enforced by the United States (including the Office of Foreign Assets Control of the U.S. Department of the Treasury (“OFAC”), the U.S. Department of State and the U.S. Department of Commerce), the United Nations, the European Union, or the United Kingdom.\n\n**“Trade Controls”** means any of the following: Sanctions and applicable export and import controls.\n\nBy clicking “I Accept” below or by using or distributing any portion or element of the DINO Materials, you agree to be bound by this Agreement.\n\n## 1. License Rights and Redistribution.\n\na. <ins>Grant of Rights</ins>. You are granted a non-exclusive, worldwide, non-transferable and royalty-free limited license under Meta’s intellectual property or other rights owned by Meta embodied in the DINO Materials to use, reproduce, distribute, copy, create derivative works of, and make modifications to the DINO Materials.\n\nb. <ins>Redistribution and Use</ins>.\n\ni. Distribution of DINO Materials, and any derivative works thereof, are subject to the terms of this Agreement. If you distribute or make the DINO Materials, or any derivative works thereof, available to a third party, you may only do so under the terms of this Agreement and you shall provide a copy of this Agreement with any such DINO Materials.\n\nii.  If you submit for publication the results of research you perform on, using, or otherwise in connection with DINO Materials, you must acknowledge the use of DINO Materials in your publication.\n\niii. Your use of the DINO Materials must comply with applicable laws and regulations, including Trade Control Laws and applicable privacy and data protection laws.\n\niv. Your use of the DINO Materials will not involve or encourage others to reverse engineer, decompile or discover the underlying components of the DINO Materials.\n\nv. You are not the target of Trade Controls and your use of DINO Materials must comply with Trade Controls. You agree not to use, or permit others to use, DINO Materials for any activities subject to the International Traffic in Arms Regulations (ITAR) or end uses prohibited by Trade Controls, including those related to military or warfare purposes, nuclear industries or applications, espionage, or the development or use of guns or illegal weapons.\n\n## 2. User Support.\n\nYour use of the DINO Materials is done at your own discretion; Meta does not process any information nor provide any service in relation to such use.  Meta is under no obligation to provide any support services for the DINO Materials. Any support provided is “as is”, “with all faults”, and without warranty of any kind.\n\n## 3. Disclaimer of Warranty.\n\nUNLESS REQUIRED BY APPLICABLE LAW, THE DINO MATERIALS AND ANY OUTPUT AND RESULTS THEREFROM ARE PROVIDED ON AN “AS IS” BASIS, WITHOUT WARRANTIES OF ANY KIND, AND META DISCLAIMS ALL WARRANTIES OF ANY KIND, BOTH EXPRESS AND IMPLIED, INCLUDING, WITHOUT LIMITATION, ANY WARRANTIES OF TITLE, NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. YOU ARE SOLELY RESPONSIBLE FOR DETERMINING THE APPROPRIATENESS OF USING OR REDISTRIBUTING THE DINO MATERIALS AND ASSUME ANY RISKS ASSOCIATED WITH YOUR USE OF THE DINO MATERIALS AND ANY OUTPUT AND RESULTS.\n\n## 4. Limitation of Liability.\n\nIN NO EVENT WILL META OR ITS AFFILIATES BE LIABLE UNDER ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, TORT, NEGLIGENCE, PRODUCTS LIABILITY, OR OTHERWISE, ARISING OUT OF THIS AGREEMENT, FOR ANY LOST PROFITS OR ANY DIRECT OR INDIRECT, SPECIAL, CONSEQUENTIAL, INCIDENTAL, EXEMPLARY OR PUNITIVE DAMAGES, EVEN IF META OR ITS AFFILIATES HAVE BEEN ADVISED OF THE POSSIBILITY OF ANY OF THE FOREGOING.\n\n## 5. Intellectual Property.\n\na. Subject to Meta’s ownership of DINO Materials and derivatives made by or for Meta, with respect to any derivative works and modifications of the DINO Materials that are made by you, as between you and Meta, you are and will be the owner of such derivative works and modifications.\n\nb. If you institute litigation or other proceedings against Meta or any entity (including a cross-claim or counterclaim in a lawsuit) alleging that the DINO Materials, outputs or results, or any portion of any of the foregoing, constitutes infringement of intellectual property or other rights owned or licensable by you, then any licenses granted to you under this Agreement shall terminate as of the date such litigation or claim is filed or instituted. You will indemnify and hold harmless Meta from and against any claim by any third party arising out of or related to your use or distribution of the DINO Materials.\n\n## 6. Term and Termination.\n\nThe term of this Agreement will commence upon your acceptance of this Agreement or access to the DINO Materials and will continue in full force and effect until terminated in accordance with the terms and conditions herein. Meta may terminate this Agreement if you are in breach of any term or condition of this Agreement. Upon termination of this Agreement, you shall delete and cease use of the DINO Materials. Sections 3, 4 and 7 shall survive the termination of this Agreement.\n\n## 7. Governing Law and Jurisdiction.\n\nThis Agreement will be governed and construed under the laws of the State of California without regard to choice of law principles, and the UN Convention on Contracts for the International Sale of Goods does not apply to this Agreement. The courts of California shall have exclusive jurisdiction of any dispute arising out of this Agreement.\n\n## 8. Modifications and Amendments.\n\nMeta may modify this Agreement from time to time; provided that they are similar in spirit to the current version of the Agreement, but may differ in detail to address new problems or concerns. All such changes will be effective immediately. Your continued use of the DINO Materials after any modification to this Agreement constitutes your agreement to such modification. Except as provided in this Agreement, no modification or addition to any provision of this Agreement will be binding unless it is in writing and signed by an authorized representative of both you and Meta.\n'}

ORIGINAL_SOURCE_SHA256 = {'aic_dual_m2f/__init__.py': 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
 'aic_dual_m2f/config.py': '223cfe5894bb2bb6b32731d0c48748684d7a3b80f8edd1cc98fc2c2b18b31601',
 'aic_dual_m2f/data/__init__.py': 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
 'aic_dual_m2f/data/constants.py': '65210b8a1e8c111cf939c43d5f44369e2e627a9d78c732f9cf01933a5bc953dd',
 'aic_dual_m2f/data/dataset.py': 'db5bcecaa07e1d0db7347a9f676fe2bae15e98627e5a0d0e615900c11ad0f7a1',
 'aic_dual_m2f/engine/__init__.py': 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
 'aic_dual_m2f/engine/checkpoint.py': '677b7ed352ed69a498154e88f98d00b884d58686958d8263538088eca26a0da0',
 'aic_dual_m2f/engine/loop.py': '50db3a418ce0451eb0d5427504821cb5087ebf1b2d8d88061ff79c498ff4cce5',
 'aic_dual_m2f/engine/optim.py': '8583b367cba491f0162146a3d2e876f1e22e791178ff4426e12a37492179413f',
 'aic_dual_m2f/evaluate.py': 'de388fba6b02ce6eddaa722dcd7c601546763f2d7595b479248e09f15135e97e',
 'aic_dual_m2f/losses/__init__.py': 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
 'aic_dual_m2f/losses/criterion.py': '052c10ca0796dfe816e95bc182cdaf14a9fb88d821f1c683058ea1f9b4020c98',
 'aic_dual_m2f/losses/matcher.py': '367a6172a1d8134087b8685eba4720594ac6f7bed3a2e4ccec2668495a085475',
 'aic_dual_m2f/losses/point_sampling.py': '761e729b008dd3a0332ad9611bd7c670c24d3442ee0dd0cbab8d0f96d8a33f8c',
 'aic_dual_m2f/metrics/__init__.py': 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
 'aic_dual_m2f/metrics/confusion.py': 'e5138821c3dd763fb10b288adbaccd3049b60a0828c97acab24ff2e482d25419',
 'aic_dual_m2f/models/__init__.py': 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
 'aic_dual_m2f/models/adapter.py': '0392fbaeee2cc0cab28edf906b258136db9cead41e2d8f23bb01f3224f0a7322',
 'aic_dual_m2f/models/backbone.py': '3b3391f17edbcaa8695e981bdd229cabc0b08721bcca2d96eb8105f010ba3ffa',
 'aic_dual_m2f/models/block_fusion.py': '7484420b096247b91277904ab5bc9eb59f50ff590b8ef29ba147febde8730a54',
 'aic_dual_m2f/models/deformable_attention.py': '2d13f77218c8f5ed137827317cf0f1a0039d7e706b7364c03d223466673abea6',
 'aic_dual_m2f/models/fusion.py': '132b04dc0fddd4dc7b9a58d2503fcdc5faae0b551bc4ebd84f4ba2bce98cdbdb',
 'aic_dual_m2f/models/mask2former.py': '7ad9a51857b4d929dc8493a78a8e29e8581bfde11f354865c7dd9dbb0efd66ff',
 'aic_dual_m2f/models/model.py': 'c96be1931fa169f129188719266d7d825766112549ee808949447a0967ebd4c0',
 'aic_dual_m2f/models/pixel_decoder.py': '72ebf971dc27794a7b1f91246d182ed4df557cf65e4594ed13ab0d0cd6815c1b',
 'aic_dual_m2f/models/postprocess.py': 'a0d82990c4e4368a9c241122ef61bce8856630672e2e700daaf4769291c55f1b',
 'aic_dual_m2f/models/yolo.py': 'c414775c3755a8b7b49f868bf9cb125e5b9d5d8f07ed53b6758879dde5464a30',
 'aic_dual_m2f/predict.py': '8ab7c48aec05199b9badbc3efc798874de15e60a6499940471c6203197ae1346',
 'aic_dual_m2f/prediction_output.py': '2667292e9f0a8db911089f0665d6ce9c9192a1e02147fb276a169cc0f1bd0509',
 'aic_dual_m2f/runtime.py': '800519a6d14af88851e842e0f10c51d63fa933fa1e3682d28af4c9fb83f39359',
 'aic_dual_m2f/train.py': '4c48af2b0e30abf0a4d541c16e05d4de1e911ba5d326a03beb5038c983cca9ed',
 'aic_dual_m2f/train_full.py': 'dd633ddaf9a524761e319b2ac91376353cbc9e23b1af376e40936e759359fde1'}

EMBEDDED_LISTS = {'train_list': '0001.png\n0003.png\n0004.png\n0005.png\n0006.png\n0007.png\n0011.png\n0012.png\n0013.png\n0014.png\n0016.png\n0017.png\n0018.png\n0019.png\n0020.png\n0022.png\n0023.png\n0024.png\n0025.png\n0026.png\n0027.png\n0029.png\n0030.png\n0033.png\n0034.png\n0035.png\n0036.png\n0037.png\n0038.png\n0040.png\n0044.png\n0045.png\n0047.png\n0048.png\n0050.png\n0051.png\n0052.png\n0053.png\n0054.png\n0055.png\n0056.png\n0057.png\n0060.png\n0062.png\n0064.png\n0065.png\n0066.png\n0067.png\n0069.png\n0070.png\n0071.png\n0073.png\n0074.png\n0076.png\n0077.png\n0078.png\n0079.png\n0080.png\n0081.png\n0082.png\n0084.png\n0086.png\n0087.png\n0088.png\n0089.png\n0091.png\n0092.png\n0093.png\n0094.png\n0095.png\n0096.png\n0097.png\n0098.png\n0100.png\n0101.png\n0102.png\n0103.png\n0104.png\n0105.png\n0106.png\n0109.png\n0111.png\n0112.png\n0113.png\n0114.png\n0115.png\n0116.png\n0117.png\n0118.png\n0119.png\n0120.png\n0121.png\n0122.png\n0123.png\n0126.png\n0127.png\n0128.png\n0129.png\n0130.png\n0131.png\n0132.png\n0133.png\n0134.png\n0136.png\n0138.png\n0139.png\n0142.png\n0143.png\n0144.png\n0145.png\n0148.png\n0149.png\n0150.png\n0152.png\n0153.png\n0156.png\n0157.png\n0158.png\n0159.png\n0161.png\n0162.png\n0163.png\n0164.png\n0166.png\n0167.png\n0168.png\n0170.png\n0172.png\n0173.png\n0174.png\n0176.png\n0179.png\n0180.png\n0181.png\n0182.png\n0183.png\n0184.png\n0185.png\n0186.png\n0187.png\n0188.png\n0190.png\n0191.png\n0192.png\n0193.png\n0194.png\n0195.png\n0196.png\n0197.png\n0198.png\n0199.png\n0200.png\n0201.png\n0202.png\n0203.png\n0205.png\n0207.png\n0208.png\n0209.png\n0210.png\n0212.png\n0213.png\n0214.png\n0215.png\n0216.png\n0217.png\n0218.png\n0219.png\n0220.png\n0221.png\n0222.png\n0223.png\n0225.png\n0227.png\n0228.png\n0229.png\n0230.png\n0232.png\n0233.png\n0234.png\n0235.png\n0237.png\n0238.png\n0239.png\n0240.png\n0241.png\n0242.png\n0245.png\n0246.png\n0247.png\n0249.png\n0251.png\n0252.png\n0253.png\n0254.png\n0255.png\n0256.png\n0257.png\n0258.png\n0259.png\n0261.png\n0263.png\n0264.png\n0265.png\n0267.png\n0268.png\n0269.png\n0271.png\n0272.png\n0273.png\n0274.png\n0275.png\n0276.png\n0277.png\n0278.png\n0279.png\n0280.png\n0281.png\n0282.png\n0283.png\n0284.png\n0285.png\n0286.png\n0287.png\n0289.png\n0290.png\n0291.png\n0292.png\n0293.png\n0294.png\n0295.png\n0296.png\n0297.png\n0298.png\n0299.png\n0300.png\n0301.png\n0302.png\n0303.png\n0304.png\n0306.png\n0307.png\n0308.png\n0309.png\n0310.png\n0312.png\n0313.png\n0315.png\n0316.png\n0317.png\n0318.png\n0320.png\n0321.png\n0322.png\n0325.png\n0326.png\n0327.png\n0328.png\n0329.png\n0330.png\n0331.png\n0332.png\n0333.png\n0334.png\n0335.png\n0336.png\n0337.png\n0338.png\n0340.png\n0341.png\n0342.png\n0345.png\n0348.png\n0349.png\n0351.png\n0352.png\n0353.png\n0354.png\n0356.png\n0358.png\n0359.png\n0360.png\n0361.png\n0363.png\n0364.png\n0365.png\n0366.png\n0368.png\n0369.png\n0371.png\n0372.png\n0373.png\n0374.png\n0375.png\n0376.png\n0379.png\n0380.png\n0382.png\n0383.png\n0385.png\n0386.png\n0387.png\n0389.png\n0390.png\n0391.png\n0392.png\n0393.png\n0394.png\n0396.png\n0397.png\n0401.png\n0402.png\n0403.png\n0404.png\n0405.png\n0407.png\n0409.png\n0410.png\n0411.png\n0413.png\n0415.png\n0416.png\n0417.png\n0418.png\n0419.png\n0420.png\n0421.png\n0422.png\n0423.png\n0424.png\n0425.png\n0427.png\n0428.png\n0431.png\n0432.png\n0433.png\n0434.png\n0435.png\n0437.png\n0438.png\n0439.png\n0441.png\n0443.png\n0444.png\n0445.png\n0446.png\n0447.png\n0448.png\n0450.png\n0451.png\n0452.png\n0454.png\n0455.png\n0456.png\n0457.png\n0458.png\n0459.png\n0461.png\n0462.png\n0463.png\n0464.png\n0465.png\n0467.png\n0469.png\n0470.png\n0471.png\n0472.png\n0473.png\n0474.png\n0475.png\n0476.png\n0477.png\n0478.png\n0479.png\n0480.png\n0481.png\n0482.png\n0483.png\n0485.png\n0487.png\n0488.png\n0490.png\n0492.png\n0493.png\n0494.png\n0495.png\n0496.png\n0497.png\n0499.png\n0500.png\n0502.png\n0504.png\n0505.png\n0506.png\n0507.png\n0508.png\n0510.png\n0513.png\n0514.png\n0516.png\n0517.png\n0518.png\n0519.png\n0520.png\n0521.png\n0522.png\n0523.png\n0524.png\n0525.png\n0526.png\n0527.png\n0528.png\n0529.png\n0530.png\n0533.png\n0534.png\n0535.png\n0537.png\n0538.png\n0539.png\n0541.png\n0543.png\n0544.png\n0545.png\n0546.png\n0547.png\n0549.png\n0550.png\n0552.png\n0553.png\n0554.png\n0555.png\n0557.png\n0558.png\n0559.png\n0560.png\n0561.png\n0562.png\n0563.png\n0564.png\n0565.png\n0566.png\n0567.png\n0568.png\n0569.png\n0570.png\n0571.png\n0572.png\n0575.png\n0578.png\n0580.png\n0581.png\n0584.png\n0585.png\n0586.png\n0587.png\n0588.png\n0589.png\n0592.png\n0593.png\n0594.png\n0595.png\n0597.png\n0599.png\n0600.png\n0602.png\n0603.png\n0604.png\n0605.png\n0607.png\n0608.png\n0610.png\n0611.png\n0612.png\n0613.png\n0614.png\n0615.png\n0616.png\n0617.png\n0618.png\n0619.png\n0620.png\n0621.png\n0623.png\n0624.png\n0625.png\n0626.png\n0627.png\n0628.png\n0629.png\n0630.png\n0631.png\n0634.png\n0635.png\n0636.png\n0637.png\n0639.png\n0640.png\n0642.png\n0643.png\n0644.png\n0645.png\n0646.png\n0649.png\n0651.png\n0653.png\n0655.png\n0656.png\n0657.png\n0659.png\n0660.png\n0661.png\n0662.png\n0663.png\n0664.png\n0665.png\n0667.png\n0668.png\n0669.png\n0670.png\n0672.png\n0673.png\n0674.png\n0675.png\n0678.png\n0679.png\n0680.png\n0682.png\n0683.png\n0684.png\n0685.png\n0686.png\n0687.png\n0691.png\n0693.png\n0694.png\n0695.png\n0696.png\n0697.png\n0698.png\n0699.png\n0702.png\n0703.png\n0704.png\n0705.png\n0706.png\n0708.png\n0709.png\n0710.png\n0711.png\n0712.png\n0713.png\n0714.png\n0715.png\n0716.png\n0717.png\n0718.png\n0720.png\n0721.png\n0724.png\n0726.png\n0727.png\n0728.png\n0729.png\n0730.png\n0731.png\n0732.png\n0733.png\n0734.png\n0735.png\n0737.png\n0738.png\n0739.png\n0740.png\n0741.png\n0742.png\n0743.png\n0745.png\n0748.png\n0749.png\n0750.png\n0751.png\n0752.png\n0753.png\n0755.png\n0757.png\n0758.png\n0759.png\n0760.png\n0761.png\n0762.png\n0763.png\n0764.png\n0765.png\n0767.png\n0768.png\n0769.png\n0770.png\n0771.png\n0772.png\n0774.png\n0775.png\n0776.png\n0777.png\n0778.png\n0780.png\n0781.png\n0782.png\n0783.png\n0786.png\n0787.png\n0790.png\n0792.png\n0794.png\n0795.png\n0796.png\n0797.png\n0799.png\n0800.png\n0802.png\n0803.png\n0804.png\n0808.png\n0809.png\n0810.png\n0811.png\n0812.png\n0813.png\n0814.png\n0815.png\n0816.png\n0817.png\n0818.png\n0819.png\n0820.png\n0821.png\n0822.png\n0823.png\n0824.png\n0825.png\n0826.png\n0829.png\n0830.png\n0831.png\n0832.png\n0833.png\n0834.png\n0835.png\n0836.png\n0837.png\n0838.png\n0839.png\n0840.png\n0841.png\n0842.png\n0844.png\n0846.png\n0850.png\n0851.png\n0853.png\n0854.png\n0855.png\n0856.png\n0858.png\n0859.png\n0860.png\n0861.png\n0863.png\n0864.png\n0865.png\n0867.png\n0868.png\n0869.png\n0870.png\n0871.png\n0872.png\n0874.png\n0875.png\n0876.png\n0877.png\n0878.png\n0879.png\n0880.png\n0881.png\n0882.png\n0883.png\n0884.png\n0885.png\n0887.png\n0888.png\n0889.png\n0891.png\n0893.png\n0894.png\n0896.png\n0897.png\n0898.png\n0899.png\n0900.png\n0902.png\n0903.png\n0904.png\n0905.png\n0906.png\n0907.png\n0908.png\n0909.png\n0910.png\n0911.png\n0912.png\n0913.png\n0915.png\n0916.png\n0917.png\n0918.png\n0920.png\n0922.png\n0923.png\n0925.png\n0927.png\n0928.png\n0929.png\n0931.png\n0933.png\n0934.png\n0935.png\n0936.png\n0937.png\n0938.png\n0940.png\n0942.png\n0943.png\n0945.png\n0946.png\n0947.png\n0948.png\n0949.png\n0950.png\n0952.png\n0953.png\n0954.png\n0955.png\n0956.png\n0957.png\n0958.png\n0959.png\n0960.png\n0961.png\n0962.png\n0964.png\n0965.png\n0967.png\n0968.png\n0969.png\n0970.png\n0971.png\n0973.png\n0974.png\n0975.png\n0976.png\n0977.png\n0979.png\n0980.png\n0981.png\n0983.png\n0984.png\n0985.png\n0987.png\n0988.png\n0989.png\n0990.png\n0991.png\n0992.png\n0993.png\n0995.png\n0996.png\n0997.png\n0998.png\n0999.png\n1000.png\n1001.png\n1002.png\n1003.png\n1004.png\n1005.png\n1006.png\n1007.png\n1008.png\n1009.png\n1010.png\n1011.png\n1012.png\n1013.png\n1014.png\n1015.png\n1017.png\n1020.png\n1021.png\n1023.png\n1024.png\n1026.png\n1027.png\n1029.png\n1030.png\n1031.png\n1032.png\n1033.png\n1035.png\n1037.png\n1038.png\n1039.png\n1040.png\n1043.png\n1044.png\n1046.png\n1047.png\n1048.png\n1049.png\n1050.png\n1051.png\n1052.png\n1053.png\n1054.png\n1055.png\n1057.png\n1058.png\n1059.png\n1060.png\n1061.png\n1062.png\n1063.png\n1065.png\n1066.png\n1067.png\n1068.png\n1069.png\n1071.png\n1072.png\n1073.png\n1074.png\n1076.png\n1079.png\n1080.png\n1081.png\n1084.png\n1085.png\n1086.png\n1088.png\n1089.png\n1090.png\n1091.png\n1092.png\n1093.png\n1094.png\n1097.png\n1099.png\n1100.png\n1101.png\n1102.png\n1103.png\n1104.png\n1105.png\n1106.png\n1107.png\n1108.png\n1109.png\n1110.png\n1111.png\n1112.png\n1114.png\n1115.png\n1116.png\n1117.png\n1118.png\n1119.png\n1120.png\n1121.png\n1122.png\n1124.png\n1125.png\n1126.png\n1129.png\n1130.png\n1131.png\n1133.png\n1135.png\n1136.png\n1137.png\n1138.png\n1139.png\n1140.png\n1142.png\n1143.png\n1144.png\n1145.png\n1146.png\n1147.png\n1148.png\n1149.png\n1150.png\n1151.png\n1152.png\n1153.png\n1154.png\n1157.png\n1158.png\n1159.png\n1160.png\n1161.png\n1162.png\n1163.png\n1164.png\n1165.png\n1166.png\n1168.png\n1169.png\n1170.png\n1171.png\n1172.png\n1173.png\n1174.png\n1175.png\n1176.png\n1177.png\n1178.png\n1179.png\n1180.png\n1182.png\n1183.png\n1184.png\n1185.png\n1187.png\n1188.png\n1189.png\n1192.png\n1198.png\n1199.png\n1201.png\n1202.png\n1203.png\n1204.png\n1205.png\n1207.png\n1208.png\n1209.png\n1210.png\n1211.png\n1212.png\n1214.png\n1215.png\n1216.png\n1217.png\n1219.png\n1220.png\n1221.png\n1222.png\n1223.png\n1224.png\n1225.png\n1226.png\n1227.png\n1228.png\n1229.png\n1230.png\n1231.png\n1232.png\n1233.png\n1234.png\n1236.png\n1237.png\n1238.png\n1240.png\n1242.png\n1244.png\n1245.png\n1246.png\n1247.png\n1248.png\n1249.png\n1250.png\n1253.png\n1256.png\n1257.png\n1260.png\n1261.png\n1262.png\n1263.png\n1264.png\n1265.png\n1266.png\n1269.png\n1270.png\n1271.png\n1272.png\n1273.png\n1274.png\n1275.png\n1276.png\n1277.png\n1278.png\n1279.png\n1280.png\n1281.png\n1283.png\n1284.png\n1285.png\n1286.png\n1287.png\n1288.png\n1289.png\n1290.png\n1291.png\n1292.png\n1293.png\n1294.png\n1296.png\n1297.png\n1298.png\n1299.png\n1300.png\n1301.png\n1302.png\n1303.png\n1304.png\n1306.png\n1308.png\n1309.png\n1310.png\n1311.png\n1313.png\n1314.png\n1315.png\n1317.png\n1318.png\n1319.png\n1320.png\n1323.png\n1324.png\n1325.png\n1326.png\n1327.png\n1328.png\n1329.png\n1330.png\n1331.png\n1333.png\n1334.png\n1335.png\n1336.png\n1337.png\n1338.png\n1339.png\n1340.png\n1342.png\n1343.png\n1344.png\n1345.png\n1346.png\n1347.png\n1348.png\n1349.png\n1351.png\n1353.png\n1354.png\n1355.png\n1356.png\n1357.png\n1358.png\n1359.png\n1360.png\n1362.png\n1363.png\n1364.png\n1365.png\n1366.png\n1367.png\n1368.png\n1369.png\n1370.png\n1371.png\n1373.png\n1374.png\n1375.png\n1376.png\n1377.png\n1378.png\n1379.png\n1380.png\n1381.png\n1382.png\n1385.png\n1386.png\n1387.png\n1388.png\n1389.png\n1390.png\n1392.png\n1393.png\n1394.png\n1395.png\n1396.png\n1397.png\n1399.png\n1401.png\n1404.png\n1405.png\n1406.png\n1407.png\n1409.png\n1410.png\n1411.png\n1412.png\n1413.png\n1414.png\n1415.png\n1416.png\n1417.png\n1418.png\n1419.png\n1420.png\n1421.png\n1422.png\n1423.png\n1424.png\n1426.png\n1427.png\n1428.png\n1429.png\n1430.png\n1432.png\n1435.png\n1436.png\n1437.png\n1439.png\n1440.png\n1441.png\n1442.png\n1443.png\n1448.png\n1449.png\n1450.png\n1452.png\n1453.png\n1454.png\n1455.png\n1456.png\n1457.png\n1458.png\n1459.png\n1460.png\n1461.png\n1463.png\n1465.png\n1466.png\n1467.png\n1468.png\n1470.png\n1471.png\n1472.png\n1473.png\n1474.png\n1475.png\n1477.png\n1478.png\n1479.png\n1480.png\n1481.png\n1482.png\n1483.png\n1484.png\n1485.png\n1486.png\n1488.png\n1489.png\n1490.png\n1491.png\n1492.png\n1493.png\n1494.png\n1495.png\n1496.png\n1498.png\n1499.png\n1500.png\n1502.png\n1503.png\n1506.png\n1507.png\n1508.png\n1511.png\n1512.png\n1513.png\n1514.png\n1515.png\n1517.png\n1518.png\n1519.png\n1520.png\n1521.png\n1522.png\n1523.png\n1524.png\n1526.png\n1529.png\n1530.png\n1531.png\n1532.png\n1533.png\n1534.png\n1535.png\n1536.png\n1537.png\n1538.png\n1540.png\n1541.png\n1542.png\n1543.png\n1544.png\n1546.png\n1547.png\n1548.png\n1549.png\n1550.png\n1551.png\n1553.png\n1554.png\n1555.png\n1556.png\n1557.png\n1558.png\n1559.png\n1560.png\n1562.png\n1563.png\n1564.png\n1565.png\n1566.png\n1568.png\n1569.png\n1570.png\n1571.png\n1572.png\n1573.png\n1574.png\n1575.png\n1576.png\n1577.png\n1578.png\n1579.png\n1580.png\n1581.png\n1582.png\n1583.png\n1584.png\n1585.png\n1586.png\n1588.png\n1589.png\n1590.png\n1591.png\n1592.png\n1593.png\n1594.png\n1595.png\n1596.png\n1598.png\n1601.png\n1602.png\n1603.png\n1604.png\n1606.png\n1608.png\n1609.png\n1611.png\n1612.png\n1613.png\n1614.png\n1616.png\n1617.png\n1618.png\n1619.png\n1620.png\n1621.png\n1622.png\n1623.png\n1624.png\n1629.png\n1630.png\n1631.png\n1635.png\n1636.png\n1637.png\n1638.png\n1640.png\n1641.png\n1642.png\n1643.png\n1645.png\n1646.png\n1647.png\n1648.png\n1649.png\n1651.png\n1652.png\n1653.png\n1654.png\n1655.png\n1656.png\n1657.png\n1659.png\n1660.png\n1661.png\n1662.png\n1663.png\n1664.png\n1665.png\n1666.png\n1667.png\n1668.png\n1669.png\n1670.png\n1671.png\n1672.png\n1673.png\n1674.png\n1676.png\n1677.png\n1679.png\n1680.png\n1681.png\n1682.png\n1685.png\n1687.png\n1688.png\n1689.png\n1690.png\n1692.png\n1693.png\n1694.png\n1695.png\n1696.png\n1697.png\n1698.png\n1699.png\n1700.png\n1702.png\n1704.png\n1705.png\n1706.png\n1707.png\n1708.png\n1709.png\n1710.png\n1711.png\n1712.png\n1714.png\n1715.png\n1716.png\n1717.png\n1719.png\n1720.png\n1722.png\n1723.png\n1724.png\n1726.png\n1727.png\n1729.png\n1730.png\n1731.png\n1733.png\n1734.png\n1738.png\n1739.png\n1741.png\n1742.png\n1743.png\n1744.png\n1745.png\n1746.png\n1747.png\n1748.png\n1749.png\n1750.png\n1751.png\n1752.png\n1753.png\n1754.png\n1756.png\n1757.png\n1758.png\n1759.png\n1760.png\n1761.png\n1762.png\n1763.png\n1764.png\n1767.png\n1768.png\n1769.png\n1771.png\n1772.png\n1773.png\n1774.png\n1778.png\n1779.png\n1780.png\n1782.png\n1783.png\n1785.png\n1787.png\n1788.png\n1789.png\n1790.png\n1791.png\n1792.png\n1794.png\n1795.png\n1796.png\n1797.png\n1798.png\n1799.png\n1800.png\n1803.png\n1805.png\n1806.png\n1807.png\n1808.png\n1809.png\n1810.png\n1812.png\n1813.png\n1815.png\n1816.png\n1817.png\n1819.png\n1820.png\n1821.png\n1825.png\n1826.png\n1827.png\n1829.png\n1830.png\n1831.png\n1832.png\n1833.png\n1834.png\n1835.png\n1836.png\n1837.png\n1838.png\n1839.png\n1840.png\n1841.png\n1842.png\n1844.png\n1845.png\n1847.png\n1848.png\n1849.png\n1850.png\n1852.png\n1853.png\n1854.png\n1855.png\n1856.png\n1857.png\n1858.png\n1859.png\n1860.png\n1862.png\n1863.png\n1864.png\n1866.png\n1868.png\n1870.png\n1872.png\n1873.png\n1874.png\n1875.png\n1876.png\n1878.png\n1879.png\n1883.png\n1885.png\n1887.png\n1888.png\n1889.png\n1891.png\n1892.png\n1894.png\n1895.png\n1897.png\n1898.png\n1900.png\n1902.png\n1903.png\n1904.png\n1906.png\n1908.png\n1909.png\n1910.png\n1911.png\n1912.png\n1914.png\n1915.png\n1918.png\n1919.png\n1920.png\n1923.png\n1924.png\n1925.png\n1926.png\n1927.png\n1928.png\n1929.png\n1930.png\n1933.png\n1934.png\n1935.png\n1937.png\n1939.png\n1941.png\n1942.png\n1944.png\n1946.png\n1947.png\n1948.png\n1949.png\n1950.png\n1952.png\n1954.png\n1955.png\n1957.png\n1958.png\n1959.png\n1960.png\n1963.png\n1964.png\n1965.png\n1966.png\n1968.png\n1969.png\n1970.png\n1971.png\n1972.png\n1975.png\n1976.png\n1977.png\n1978.png\n1979.png\n1980.png\n1981.png\n1982.png\n1983.png\n1984.png\n1985.png\n1986.png\n1987.png\n1988.png\n1990.png\n1991.png\n1992.png\n1993.png\n1997.png\n1999.png\n2000.png\n2001.png\n2002.png\n2004.png\n2005.png\n2006.png\n2007.png\n2008.png\n2009.png\n2010.png\n2011.png\n2012.png\n2014.png\n2015.png\n2016.png\n2017.png\n2018.png\n2019.png\n2020.png\n2021.png\n2024.png\n2025.png\n2026.png\n2027.png\n2028.png\n2030.png\n2032.png\n2033.png\n2034.png\n2035.png\n2037.png\n2038.png\n2039.png\n2040.png\n2041.png\n2042.png\n2043.png\n2044.png\n2045.png\n2047.png\n2048.png\n2050.png\n2052.png\n2053.png\n2055.png\n2056.png\n2058.png\n2059.png\n2062.png\n2063.png\n2064.png\n2065.png\n2066.png\n2067.png\n2068.png\n2069.png\n2070.png\n2071.png\n2072.png\n2073.png\n2074.png\n2075.png\n2076.png\n2077.png\n2078.png\n2080.png\n2081.png\n2083.png\n2084.png\n2085.png\n2087.png\n2089.png\n2091.png\n2092.png\n2093.png\n2094.png\n2095.png\n2096.png\n2097.png\n2098.png\n2100.png\n2101.png\n2102.png\n2103.png\n2104.png\n2105.png\n2106.png\n2107.png\n2108.png\n2109.png\n2112.png\n2114.png\n2117.png\n2118.png\n2119.png\n2120.png\n2121.png\n2122.png\n2124.png\n2125.png\n2126.png\n2127.png\n2128.png\n2129.png\n2130.png\n2132.png\n2133.png\n2134.png\n2135.png\n2136.png\n2137.png\n2138.png\n2139.png\n2140.png\n2142.png\n2143.png\n2144.png\n2146.png\n2147.png\n2148.png\n2149.png\n2151.png\n2152.png\n2153.png\n2155.png\n2157.png\n2158.png\n2159.png\n2160.png\n2161.png\n2162.png\n2163.png\n2165.png\n2166.png\n2167.png\n2169.png\n2170.png\n2171.png\n2172.png\n2173.png\n2174.png\n2175.png\n2176.png\n2177.png\n2178.png\n2180.png\n2181.png\n2183.png\n2185.png\n2188.png\n2189.png\n2190.png\n2191.png\n2193.png\n2196.png\n2197.png\n2199.png\n2200.png\n2201.png\n2202.png\n2203.png\n2204.png\n2205.png\n2207.png\n2210.png\n2211.png\n2212.png\n2213.png\n2214.png\n2217.png\n2218.png\n2219.png\n2220.png\n2221.png\n2222.png\n2223.png\n2224.png\n2225.png\n2226.png\n2227.png\n2228.png\n2229.png\n2232.png\n2233.png\n2234.png\n2235.png\n2236.png\n2237.png\n2239.png\n2242.png\n2243.png\n2245.png\n2246.png\n2247.png\n2248.png\n2249.png\n2250.png\n2253.png\n2255.png\n2256.png\n2257.png\n2259.png\n2260.png\n2261.png\n2262.png\n2264.png\n2265.png\n2266.png\n2267.png\n2268.png\n2269.png\n2270.png\n2271.png\n2272.png\n2273.png\n2274.png\n2275.png\n2277.png\n2278.png\n2279.png\n2280.png\n2282.png\n2283.png\n2285.png\n2286.png\n2287.png\n2289.png\n2290.png\n2291.png\n2293.png\n2296.png\n2297.png\n2298.png\n2299.png\n2300.png\n2301.png\n2305.png\n2307.png\n2309.png\n2310.png\n2311.png\n2312.png\n2313.png\n2314.png\n2315.png\n2316.png\n2318.png\n2319.png\n2320.png\n2321.png\n2323.png\n2324.png\n2325.png\n2326.png\n2327.png\n2328.png\n2329.png\n2330.png\n2331.png\n2332.png\n2333.png\n2334.png\n2335.png\n2336.png\n2337.png\n2338.png\n2340.png\n2341.png\n2342.png\n2343.png\n2344.png\n2346.png\n2348.png\n2350.png\n2351.png\n2352.png\n2353.png\n2354.png\n2355.png\n2356.png\n2358.png\n2360.png\n2362.png\n2363.png\n2364.png\n2365.png\n2367.png\n2368.png\n2369.png\n2370.png\n2371.png\n2372.png\n2374.png\n2375.png\n2376.png\n2377.png\n2378.png\n2379.png\n2380.png\n2381.png\n2382.png\n2383.png\n2385.png\n2386.png\n2387.png\n2389.png\n2390.png\n2391.png\n2392.png\n2393.png\n2394.png\n2395.png\n2397.png\n2398.png\n2399.png\n2400.png\n2401.png\n2402.png\n2404.png\n2406.png\n2407.png\n2408.png\n2409.png\n2410.png\n2412.png\n2413.png\n2415.png\n2416.png\n2418.png\n2421.png\n2422.png\n2425.png\n2426.png\n2427.png\n2428.png\n2431.png\n2432.png\n2433.png\n2435.png\n2436.png\n2437.png\n2439.png\n2440.png\n2441.png\n2442.png\n2443.png\n2444.png\n2445.png\n2446.png\n2447.png\n2453.png\n2456.png\n2457.png\n2458.png\n2459.png\n2461.png\n2463.png\n2464.png\n2467.png\n2469.png\n2470.png\n2471.png\n2472.png\n2473.png\n2474.png\n2475.png\n2476.png\n2478.png\n2479.png\n2480.png\n2481.png\n2482.png\n2484.png\n2485.png\n2486.png\n2487.png\n2488.png\n2489.png\n2490.png\n2491.png\n2492.png\n2498.png\n2500.png\n2502.png\n2503.png\n2504.png\n2505.png\n2506.png\n2508.png\n2509.png\n2511.png\n2512.png\n2513.png\n2514.png\n2515.png\n2517.png\n2518.png\n2520.png\n2521.png\n2523.png\n2526.png\n2529.png\n2530.png\n2531.png\n2532.png\n2534.png\n2535.png\n2536.png\n2538.png\n2539.png\n2541.png\n2543.png\n2544.png\n2545.png\n2546.png\n2547.png\n2550.png\n2552.png\n2553.png\n2555.png\n2556.png\n2558.png\n2560.png\n2561.png\n2562.png\n2563.png\n2564.png\n2565.png\n2566.png\n2567.png\n2568.png\n2569.png\n2571.png\n2572.png\n2574.png\n2575.png\n2577.png\n2578.png\n2579.png\n2580.png\n2581.png\n2582.png\n2583.png\n2584.png\n2586.png\n2588.png\n2590.png\n2591.png\n2592.png\n2593.png\n2595.png\n2597.png\n2599.png\n2600.png\n2601.png\n2602.png\n2604.png\n2605.png\n2607.png\n2608.png\n2609.png\n2610.png\n2611.png\n2612.png\n2613.png\n2617.png\n2618.png\n2619.png\n2620.png\n2621.png\n2622.png\n2623.png\n2624.png\n2625.png\n2626.png\n2627.png\n2628.png\n2629.png\n2630.png\n2631.png\n2632.png\n2633.png\n2634.png\n2635.png\n2636.png\n2637.png\n2638.png\n2639.png\n2640.png\n2641.png\n2642.png\n2643.png\n2644.png\n2646.png\n2647.png\n2648.png\n2649.png\n2650.png\n2651.png\n2653.png\n2654.png\n2655.png\n2656.png\n2657.png\n2659.png\n2660.png\n2662.png\n2663.png\n2664.png\n2665.png\n2667.png\n2668.png\n2669.png\n2670.png\n2671.png\n2672.png\n2673.png\n2674.png\n2675.png\n2676.png\n2677.png\n2680.png\n2681.png\n2682.png\n2684.png\n2685.png\n2686.png\n2687.png\n2688.png\n2692.png\n2694.png\n2695.png\n2698.png\n2699.png\n2700.png\n2702.png\n2703.png\n2704.png\n2705.png\n2706.png\n2708.png\n2710.png\n2711.png\n2712.png\n2713.png\n2714.png\n2716.png\n2717.png\n2718.png\n2719.png\n2720.png\n2721.png\n2722.png\n2723.png\n2724.png\n2725.png\n2726.png\n2728.png\n2730.png\n2731.png\n2732.png\n2733.png\n2734.png\n2735.png\n2737.png\n2738.png\n2740.png\n2742.png\n2744.png\n2745.png\n2746.png\n2747.png\n2748.png\n2749.png\n2750.png\n2753.png\n2754.png\n2756.png\n2757.png\n2758.png\n2759.png\n2760.png\n2762.png\n2763.png\n2765.png\n2766.png\n2767.png\n2768.png\n2769.png\n2770.png\n2771.png\n2772.png\n2773.png\n2774.png\n2775.png\n2778.png\n2779.png\n2780.png\n2782.png\n2783.png\n2784.png\n2785.png\n2786.png\n2787.png\n2789.png\n2790.png\n2793.png\n2794.png\n2795.png\n2796.png\n2797.png\n2799.png\n2800.png\n2802.png\n2803.png\n2805.png\n2806.png\n2807.png\n2808.png\n2810.png\n2812.png\n2813.png\n2814.png\n2815.png\n2816.png\n2817.png\n2818.png\n2819.png\n2823.png\n2826.png\n2827.png\n2828.png\n2829.png\n2831.png\n2832.png\n2834.png\n2835.png\n2836.png\n2838.png\n2839.png\n2840.png\n2841.png\n2842.png\n2844.png\n2845.png\n2846.png\n2847.png\n2848.png\n2849.png\n2850.png\n2854.png\n2855.png\n2858.png\n2859.png\n2860.png\n2861.png\n2862.png\n2863.png\n2864.png\n2865.png\n2866.png\n2867.png\n2868.png\n2869.png\n2870.png\n2871.png\n2872.png\n2873.png\n2875.png\n2876.png\n2877.png\n2878.png\n2879.png\n2880.png\n2881.png\n2882.png\n2883.png\n2884.png\n2885.png\n2886.png\n2887.png\n2888.png\n2889.png\n2890.png\n2891.png\n2893.png\n2894.png\n2895.png\n2896.png\n2897.png\n2899.png\n2900.png\n2902.png\n2903.png\n2906.png\n2907.png\n2909.png\n2910.png\n2911.png\n2912.png\n2913.png\n2915.png\n2916.png\n2917.png\n2918.png\n2920.png\n2921.png\n2923.png\n2924.png\n2925.png\n2926.png\n2928.png\n2929.png\n2930.png\n2933.png\n2934.png\n2935.png\n2937.png\n2938.png\n2940.png\n2941.png\n2943.png\n2945.png\n2947.png\n2948.png\n2950.png\n2951.png\n2952.png\n2954.png\n2955.png\n2956.png\n2957.png\n2958.png\n2960.png\n2961.png\n2962.png\n2963.png\n2964.png\n2966.png\n2967.png\n2968.png\n2969.png\n2970.png\n2971.png\n2972.png\n2975.png\n2976.png\n2977.png\n2978.png\n2979.png\n2980.png\n2982.png\n2983.png\n2984.png\n2985.png\n2986.png\n2987.png\n2988.png\n2989.png\n2991.png\n2992.png\n2993.png\n2994.png\n2995.png\n2996.png\n2997.png\n2998.png\n2999.png\n3002.png\n3003.png\n3004.png\n3005.png\n3006.png\n3007.png\n3009.png\n3010.png\n3011.png\n3012.png\n3014.png\n3016.png\n3017.png\n3018.png\n3019.png\n3020.png\n3021.png\n3022.png\n3023.png\n3025.png\n3026.png\n3027.png\n3028.png\n3029.png\n3030.png\n3032.png\n3033.png\n3035.png\n3036.png\n3037.png\n3038.png\n3039.png\n3040.png\n3041.png\n3043.png\n3044.png\n3045.png\n3046.png\n3047.png\n3048.png\n3049.png\n3050.png\n3051.png\n3054.png\n3055.png\n3056.png\n3057.png\n3058.png\n3059.png\n3060.png\n3061.png\n3062.png\n3063.png\n3064.png\n3065.png\n3068.png\n3069.png\n3070.png\n3071.png\n3072.png\n3075.png\n3076.png\n3078.png\n3079.png\n3080.png\n3081.png\n3082.png\n3083.png\n3084.png\n3085.png\n3086.png\n3087.png\n3088.png\n3090.png\n3091.png\n3095.png\n3096.png\n3097.png\n3099.png\n3101.png\n3102.png\n3105.png\n3106.png\n3108.png\n3109.png\n3111.png\n3112.png\n3113.png\n3114.png\n3115.png\n3117.png\n3118.png\n3120.png\n3121.png\n3122.png\n3123.png\n3124.png\n3125.png\n3126.png\n3128.png\n3129.png\n3130.png\n3132.png\n3134.png\n3135.png\n3136.png\n3137.png\n3139.png\n3140.png\n3142.png\n3143.png\n3146.png\n3149.png\n3150.png\n3151.png\n3152.png\n3153.png\n3154.png\n3156.png\n3157.png\n3158.png\n3159.png\n3160.png\n3161.png\n3162.png\n3163.png\n3164.png\n3165.png\n3166.png\n3167.png\n3168.png\n3169.png\n3171.png\n3172.png\n3173.png\n3174.png\n3175.png\n3176.png\n3177.png\n3178.png\n3180.png\n3181.png\n3182.png\n3183.png\n3184.png\n3185.png\n3186.png\n3188.png\n3189.png\n3192.png\n3193.png\n3194.png\n3195.png\n3196.png\n3197.png\n3198.png\n3199.png\n3200.png\n3202.png\n3203.png\n3204.png\n3205.png\n3206.png\n3208.png\n3209.png\n3213.png\n3215.png\n3216.png\n3218.png\n3220.png\n3221.png\n3222.png\n3224.png\n3225.png\n3226.png\n3227.png\n3228.png\n3232.png\n3235.png\n3236.png\n3237.png\n3238.png\n3239.png\n3240.png\n3241.png\n3243.png\n3244.png\n3245.png\n3246.png\n3247.png\n3248.png\n3249.png\n3250.png\n3251.png\n3252.png\n3254.png\n3255.png\n3256.png\n3258.png\n3259.png\n3260.png\n3261.png\n3262.png\n3264.png\n3265.png\n3266.png\n3267.png\n3268.png\n3269.png\n3270.png\n3272.png\n3273.png\n3274.png\n3276.png\n3277.png\n3279.png\n3280.png\n3281.png\n3282.png\n3283.png\n3284.png\n3285.png\n3288.png\n3290.png\n3293.png\n3294.png\n3295.png\n3296.png\n3297.png\n3299.png\n3300.png\n3302.png\n3303.png\n3305.png\n3306.png\n3307.png\n3308.png\n3309.png\n3312.png\n3313.png\n3316.png\n3317.png\n3318.png\n3319.png\n3320.png\n3321.png\n3322.png\n3323.png\n3324.png\n3325.png\n3326.png\n3328.png\n3329.png\n3332.png\n3333.png\n3334.png\n3335.png\n3336.png\n3337.png\n3338.png\n3339.png\n3340.png\n3342.png\n3343.png\n3345.png\n3346.png\n3349.png\n3350.png\n3351.png\n3352.png\n3353.png\n3354.png\n3355.png\n3358.png\n3359.png\n3360.png\n3361.png\n3362.png\n3363.png\n3364.png\n3365.png\n3366.png\n3367.png\n3368.png\n3371.png\n3374.png\n3377.png\n3378.png\n3381.png\n3382.png\n3383.png\n3385.png\n3386.png\n3388.png\n3389.png\n3390.png\n3393.png\n3394.png\n3395.png\n3396.png\n3397.png\n3398.png\n3399.png\n3400.png\n3402.png\n3404.png\n3405.png\n3406.png\n3407.png\n3408.png\n3409.png\n3410.png\n3412.png\n3413.png\n3414.png\n3415.png\n3416.png\n3417.png\n3418.png\n3419.png\n3420.png\n3421.png\n3422.png\n3423.png\n3424.png\n3425.png\n3427.png\n3429.png\n3430.png\n3432.png\n3433.png\n3435.png\n3436.png\n3437.png\n3438.png\n3439.png\n3440.png\n3441.png\n3442.png\n3443.png\n3444.png\n3446.png\n3447.png\n3448.png\n3449.png\n3450.png\n3451.png\n3452.png\n3453.png\n3454.png\n3455.png\n3456.png\n3458.png\n3459.png\n3460.png\n3461.png\n3462.png\n3463.png\n3466.png\n3467.png\n3468.png\n3469.png\n3470.png\n3471.png\n3472.png\n3473.png\n3474.png\n3475.png\n3476.png\n3477.png\n3478.png\n3479.png\n3480.png\n3481.png\n3485.png\n3486.png\n3488.png\n3489.png\n3490.png\n3493.png\n3494.png\n3496.png\n3497.png\n3498.png\n3499.png\n3500.png\n3501.png\n3502.png\n3503.png\n3504.png\n3505.png\n3507.png\n3508.png\n3510.png\n3513.png\n3514.png\n3515.png\n3516.png\n3517.png\n3519.png\n3520.png\n3521.png\n3522.png\n3524.png\n3525.png\n3526.png\n3528.png\n3529.png\n3531.png\n3532.png\n3533.png\n3534.png\n3535.png\n3538.png\n3539.png\n3541.png\n3542.png\n3543.png\n3544.png\n3546.png\n3547.png\n3549.png\n3550.png\n3551.png\n3552.png\n3553.png\n3554.png\n3556.png\n3557.png\n3558.png\n3559.png\n3560.png\n3562.png\n3563.png\n3564.png\n3565.png\n3566.png\n3567.png\n3569.png\n3570.png\n3572.png\n3573.png\n3575.png\n3576.png\n3578.png\n3580.png\n3581.png\n3582.png\n3583.png\n3584.png\n3585.png\n3586.png\n3588.png\n3589.png\n3590.png\n3592.png\n3593.png\n3594.png\n3595.png\n3596.png\n3598.png\n3599.png\n3600.png\n3601.png\n3602.png\n3603.png\n3604.png\n3605.png\n3606.png\n3607.png\n3608.png\n3609.png\n3610.png\n3611.png\n3612.png\n3613.png\n3614.png\n3615.png\n3616.png\n3617.png\n3618.png\n3620.png\n3621.png\n3622.png\n3624.png\n3625.png\n3626.png\n3627.png\n3628.png\n3629.png\n3630.png\n3631.png\n3632.png\n3633.png\n3634.png\n3635.png\n3636.png\n3637.png\n3638.png\n3640.png\n3642.png\n3643.png\n3644.png\n3646.png\n3649.png\n3650.png\n3651.png\n3653.png\n3654.png\n3655.png\n3656.png\n3658.png\n3659.png\n3661.png\n3662.png\n3664.png\n3665.png\n3666.png\n3667.png\n3668.png\n3671.png\n3673.png\n3674.png\n3675.png\n3676.png\n3677.png\n3678.png\n3679.png\n3680.png\n3682.png\n3683.png\n3684.png\n3685.png\n3686.png\n3687.png\n3688.png\n3689.png\n3690.png\n3691.png\n3692.png\n3695.png\n3696.png\n3697.png\n3699.png\n3700.png\n3701.png\n3702.png\n3704.png\n3705.png\n3706.png\n3707.png\n3708.png\n3709.png\n3710.png\n3715.png\n3716.png\n3717.png\n3718.png\n3719.png\n3720.png\n3721.png\n3722.png\n3723.png\n3725.png\n3726.png\n3727.png\n3728.png\n3729.png\n3731.png\n3732.png\n3733.png\n3734.png\n3735.png\n3736.png\n3737.png\n3738.png\n3740.png\n3741.png\n3742.png\n3743.png\n3745.png\n3749.png\n3750.png\n3751.png\n3752.png\n3753.png\n3754.png\n3755.png\n3756.png\n3757.png\n3758.png\n3759.png\n3762.png\n3763.png\n3764.png\n3765.png\n3766.png\n3767.png\n3768.png\n3769.png\n3770.png\n3773.png\n3774.png\n3776.png\n3778.png\n3779.png\n3780.png\n3781.png\n3782.png\n3783.png\n3784.png\n3786.png\n3788.png\n3789.png\n3790.png\n3791.png\n3792.png\n3793.png\n3794.png\n3795.png\n3797.png\n3798.png\n3799.png\n3800.png\n3801.png\n3802.png\n3803.png\n3804.png\n3805.png\n3806.png\n3807.png\n3808.png\n3809.png\n3811.png\n3813.png\n3814.png\n3815.png\n3816.png\n3818.png\n3819.png\n3820.png\n3821.png\n3822.png\n3823.png\n3824.png\n3825.png\n3826.png\n3827.png\n3828.png\n3829.png\n3830.png\n3832.png\n3833.png\n3836.png\n3837.png\n3838.png\n3840.png\n3841.png\n3842.png\n3843.png\n3844.png\n3845.png\n3847.png\n3848.png\n3849.png\n3850.png\n3852.png\n3853.png\n3855.png\n3857.png\n3858.png\n3859.png\n3860.png\n3861.png\n3862.png\n3863.png\n3864.png\n3866.png\n3867.png\n3868.png\n3869.png\n3870.png\n3872.png\n3873.png\n3874.png\n3875.png\n3876.png\n3877.png\n3878.png\n3879.png\n3880.png\n3881.png\n3882.png\n3883.png\n3884.png\n3885.png\n3886.png\n3887.png\n3888.png\n3890.png\n3891.png\n3895.png\n3896.png\n3898.png\n3899.png\n3900.png\n3901.png\n3902.png\n3903.png\n3904.png\n3905.png\n3906.png\n3907.png\n3908.png\n3910.png\n3911.png\n3913.png\n3915.png\n3917.png\n3920.png\n3923.png\n3924.png\n3925.png\n3928.png\n3929.png\n3930.png\n3931.png\n3932.png\n3933.png\n3934.png\n3935.png\n3936.png\n3938.png\n3939.png\n3940.png\n3941.png\n3942.png\n3943.png\n3944.png\n3945.png\n3947.png\n3948.png\n3949.png\n3950.png\n3951.png\n3952.png\n3953.png\n3955.png\n3957.png\n3959.png\n3961.png\n3963.png\n3964.png\n3967.png\n3968.png\n3969.png\n3970.png\n3971.png\n3972.png\n3974.png\n3975.png\n3976.png\n3977.png\n3979.png\n3980.png\n3981.png\n3982.png\n3983.png\n3984.png\n3986.png\n3988.png\n3989.png\n3991.png\n3992.png\n3993.png\n3994.png\n3995.png\n3996.png\n3997.png\n3998.png\n3999.png\n4001.png\n4002.png\n4003.png\n4004.png\n4005.png\n4006.png\n4007.png\n4008.png\n4009.png\n4010.png\n4011.png\n4012.png\n4013.png\n4014.png\n4015.png\n4016.png\n4017.png\n4020.png\n4021.png\n4023.png\n4024.png\n4025.png\n4026.png\n4027.png\n4028.png\n4029.png\n4030.png\n4031.png\n4033.png\n4034.png\n4035.png\n4036.png\n4037.png\n4039.png\n4040.png\n4041.png\n4042.png\n4043.png\n4044.png\n4045.png\n4046.png\n4048.png\n4049.png\n4050.png\n4051.png\n4052.png\n4053.png\n4054.png\n4055.png\n4056.png\n4057.png\n4058.png\n4059.png\n4060.png\n4062.png\n4063.png\n4064.png\n4066.png\n4067.png\n4068.png\n4069.png\n4070.png\n4071.png\n4072.png\n4075.png\n4076.png\n4077.png\n4078.png\n4079.png\n4080.png\n4081.png\n4083.png\n4084.png\n4085.png\n4086.png\n4087.png\n4088.png\n4089.png\n4090.png\n4091.png\n4092.png\n4093.png\n4095.png\n4097.png\n4098.png\n4099.png\n4100.png\n4101.png\n4102.png\n4104.png\n4105.png\n4106.png\n4107.png\n4108.png\n4110.png\n4111.png\n4112.png\n4114.png\n4115.png\n4116.png\n4117.png\n4118.png\n4119.png\n4120.png\n4121.png\n4122.png\n4123.png\n4124.png\n4125.png\n4126.png\n4127.png\n4128.png\n4129.png\n4130.png\n4131.png\n4132.png\n4133.png\n4135.png\n4136.png\n4138.png\n4139.png\n4141.png\n4142.png\n4143.png\n4146.png\n4147.png\n4149.png\n4151.png\n4152.png\n4153.png\n4155.png\n4156.png\n4157.png\n4159.png\n4160.png\n4161.png\n4162.png\n4164.png\n4165.png\n4166.png\n4167.png\n4169.png\n4170.png\n4172.png\n4173.png\n4174.png\n4176.png\n4177.png\n4178.png\n4179.png\n4180.png\n4181.png\n4182.png\n4183.png\n4184.png\n4186.png\n4187.png\n4188.png\n4189.png\n4190.png\n4191.png\n4192.png\n4193.png\n4194.png\n4195.png\n4197.png\n4198.png\n4199.png\n4200.png\n4201.png\n4202.png\n4204.png\n4205.png\n4206.png\n4207.png\n4208.png\n4209.png\n4211.png\n4212.png\n4213.png\n4214.png\n4215.png\n4216.png\n4217.png\n4218.png\n4220.png\n4221.png\n4224.png\n4225.png\n4226.png\n4227.png\n4228.png\n4229.png\n4231.png\n4232.png\n4233.png\n4234.png\n4236.png\n4237.png\n4238.png\n4240.png\n4244.png\n4245.png\n4246.png\n4247.png\n4249.png\n4250.png\n4251.png\n4252.png\n4254.png\n4255.png\n4257.png\n4259.png\n4260.png\n4261.png\n4262.png\n4263.png\n4265.png\n4266.png\n4267.png\n4268.png\n4270.png\n4272.png\n4273.png\n4274.png\n4275.png\n4278.png\n4279.png\n4280.png\n4281.png\n4282.png\n4283.png\n4284.png\n4285.png\n4286.png\n4287.png\n4288.png\n4290.png\n4291.png\n4292.png\n4293.png\n4295.png\n4296.png\n4297.png\n4298.png\n4300.png\n4301.png\n4302.png\n4303.png\n4304.png\n4305.png\n4306.png\n4307.png\n4309.png\n4310.png\n4312.png\n4314.png\n4315.png\n4316.png\n4320.png\n4321.png\n4322.png\n4323.png\n4324.png\n4326.png\n4328.png\n4329.png\n4330.png\n4332.png\n4333.png\n4334.png\n4335.png\n4336.png\n4337.png\n4341.png\n4342.png\n4343.png\n4345.png\n4346.png\n4348.png\n4350.png\n4351.png\n4353.png\n4354.png\n4355.png\n4356.png\n4357.png\n4358.png\n4359.png\n4360.png\n4361.png\n4362.png\n4363.png\n4364.png\n4365.png\n4366.png\n4367.png\n4368.png\n4369.png\n4370.png\n4371.png\n4372.png\n4375.png\n4377.png\n4379.png\n4381.png\n4382.png\n4383.png\n4384.png\n4385.png\n4386.png\n4387.png\n4388.png\n4390.png\n4393.png\n4396.png\n4397.png\n4398.png\n4402.png\n4403.png\n4404.png\n4406.png\n4408.png\n4409.png\n4411.png\n4412.png\n4413.png\n4415.png\n4416.png\n4417.png\n4418.png\n4420.png\n4421.png\n4422.png\n4427.png\n4429.png\n4430.png\n4431.png\n4432.png\n4433.png\n4435.png\n4436.png\n4437.png\n4438.png\n4439.png\n4440.png\n4441.png\n4442.png\n4443.png\n4444.png\n4445.png\n4446.png\n4448.png\n4450.png\n4451.png\n4452.png\n4453.png\n4454.png\n4455.png\n4456.png\n4457.png\n4458.png\n4459.png\n4460.png\n4461.png\n4462.png\n4463.png\n4464.png\n4465.png\n4466.png\n4467.png\n4468.png\n4469.png\n4470.png\n4471.png\n4472.png\n4473.png\n4474.png\n4475.png\n4477.png\n4478.png\n4479.png\n4480.png\n4481.png\n4482.png\n4484.png\n4485.png\n4487.png\n4488.png\n4489.png\n4490.png\n4491.png\n4492.png\n4494.png\n4495.png\n4496.png\n4497.png\n4498.png\n4499.png\n4500.png\n4501.png\n4502.png\n4503.png\n4504.png\n4505.png\n4506.png\n4509.png\n4510.png\n4512.png\n4513.png\n4514.png\n4516.png\n4518.png\n4519.png\n4520.png\n4521.png\n4522.png\n4524.png\n4526.png\n4528.png\n4529.png\n4534.png\n4535.png\n4536.png\n4537.png\n4538.png\n4539.png\n4540.png\n4541.png\n4542.png\n4543.png\n4544.png\n4545.png\n4546.png\n4548.png\n4549.png\n4550.png\n4551.png\n4553.png\n4554.png\n4555.png\n4556.png\n4557.png\n4559.png\n4560.png\n4563.png\n4566.png\n4567.png\n4568.png\n4569.png\n4570.png\n4571.png\n4573.png\n4575.png\n4576.png\n4577.png\n4578.png\n4579.png\n4582.png\n4583.png\n4584.png\n4585.png\n4586.png\n4588.png\n4589.png\n4590.png\n4591.png\n4592.png\n4593.png\n4594.png\n4595.png\n4596.png\n4597.png\n4598.png\n4599.png\n4600.png\n4601.png\n4602.png\n4605.png\n4606.png\n4608.png\n4609.png\n4611.png\n4613.png\n4614.png\n4615.png\n4616.png\n4617.png\n4618.png\n4620.png\n4622.png\n4623.png\n4624.png\n4625.png\n4626.png\n4627.png\n4628.png\n4629.png\n4630.png\n4631.png\n4632.png\n4633.png\n4634.png\n4639.png\n4640.png\n4641.png\n4642.png\n4644.png\n4645.png\n4646.png\n4647.png\n4649.png\n4650.png\n4651.png\n4652.png\n4653.png\n4654.png\n4655.png\n4656.png\n4658.png\n4659.png\n4660.png\n4661.png\n4663.png\n4665.png\n4667.png\n4668.png\n4669.png\n4670.png\n4671.png\n4672.png\n4674.png\n4675.png\n4676.png\n4677.png\n4678.png\n4679.png\n4680.png\n4683.png\n4685.png\n4688.png\n4689.png\n4691.png\n4692.png\n4693.png\n4694.png\n4695.png\n4696.png\n4697.png\n4698.png\n4699.png\n4701.png\n4702.png\n4703.png\n4704.png\n4705.png\n4706.png\n4707.png\n4709.png\n4710.png\n4711.png\n4712.png\n4713.png\n4714.png\n4715.png\n4716.png\n4717.png\n4720.png\n4721.png\n4722.png\n4723.png\n4724.png\n4727.png\n4728.png\n4729.png\n4730.png\n4731.png\n4732.png\n4734.png\n4736.png\n4737.png\n4738.png\n4739.png\n4740.png\n4741.png\n4742.png\n4743.png\n4744.png\n4746.png\n4748.png\n4750.png\n4751.png\n4752.png\n4753.png\n4754.png\n4756.png\n4758.png\n4759.png\n4761.png\n4762.png\n4763.png\n4765.png\n4766.png\n4768.png\n4769.png\n4771.png\n4772.png\n4773.png\n4774.png\n4775.png\n4776.png\n4777.png\n4778.png\n4779.png\n4780.png\n4781.png\n4782.png\n4783.png\n4785.png\n4786.png\n4787.png\n4788.png\n4789.png\n4790.png\n4791.png\n4793.png\n4794.png\n4795.png\n4797.png\n4798.png\n4799.png\n4800.png\n4801.png\n4802.png\n4803.png\n4804.png\n4805.png\n4806.png\n4807.png\n4808.png\n4809.png\n4810.png\n4811.png\n4812.png\n4813.png\n4814.png\n4815.png\n4816.png\n4817.png\n4818.png\n4819.png\n4820.png\n4822.png\n4823.png\n4825.png\n4826.png\n4827.png\n4828.png\n4830.png\n4833.png\n4834.png\n4836.png\n4838.png\n4839.png\n4840.png\n4841.png\n4842.png\n4843.png\n4844.png\n4846.png\n4847.png\n4848.png\n4850.png\n4851.png\n4852.png\n4853.png\n4854.png\n4855.png\n4856.png\n4859.png\n4860.png\n4861.png\n4863.png\n4865.png\n4867.png\n4868.png\n4870.png\n4872.png\n4873.png\n4874.png\n4876.png\n4877.png\n4878.png\n4879.png\n4880.png\n4883.png\n4884.png\n4885.png\n4886.png\n4888.png\n4889.png\n4891.png\n4892.png\n4893.png\n4894.png\n4895.png\n4896.png\n4897.png\n4898.png\n4900.png\n4901.png\n4902.png\n4904.png\n4905.png\n4906.png\n4907.png\n4908.png\n4910.png\n4911.png\n4912.png\n4913.png\n4914.png\n4915.png\n4916.png\n4917.png\n4919.png\n4920.png\n4921.png\n4922.png\n4923.png\n4924.png\n4925.png\n4926.png\n4927.png\n4928.png\n4929.png\n4930.png\n4931.png\n4932.png\n4933.png\n4934.png\n4936.png\n4937.png\n4940.png\n4941.png\n4942.png\n4943.png\n4944.png\n4947.png\n4949.png\n4951.png\n4952.png\n4953.png\n4954.png\n4955.png\n4957.png\n4958.png\n4959.png\n4960.png\n4967.png\n4968.png\n4969.png\n4970.png\n4971.png\n4973.png\n4974.png\n4975.png\n4976.png\n4977.png\n4979.png\n4982.png\n4983.png\n4984.png\n4985.png\n4987.png\n4988.png\n4989.png\n4990.png\n4992.png\n4993.png\n4994.png\n4996.png\n4997.png\n4998.png\n4999.png\n5001.png\n5002.png\n5003.png\n5004.png\n5005.png\n5006.png\n5008.png\n5009.png\n5015.png\n5019.png\n5020.png\n5021.png\n5023.png\n5025.png\n5026.png\n5027.png\n5028.png\n5029.png\n5031.png\n5033.png\n5034.png\n5035.png\n5036.png\n5038.png\n5040.png\n5041.png\n5044.png\n5045.png\n5046.png\n5048.png\n5049.png\n5050.png\n5051.png\n5052.png\n5053.png\n5054.png\n5055.png\n5056.png\n5059.png\n5061.png\n5062.png\n5063.png\n5064.png\n5067.png\n5068.png\n5069.png\n5070.png\n5073.png\n5074.png\n5075.png\n5076.png\n5077.png\n5079.png\n5081.png\n5082.png\n5083.png\n5084.png\n5085.png\n5086.png\n5089.png\n5091.png\n5093.png\n5094.png\n5095.png\n5097.png\n5098.png\n5099.png\n5100.png\n5101.png\n5102.png\n5103.png\n5104.png\n5106.png\n5107.png\n5109.png\n5110.png\n5111.png\n5112.png\n5113.png\n5114.png\n5115.png\n5117.png\n5118.png\n5119.png\n5121.png\n5123.png\n5124.png\n5125.png\n5126.png\n5127.png\n5128.png\n5130.png\n5131.png\n5132.png\n5133.png\n5134.png\n5136.png\n5137.png\n5138.png\n5139.png\n5140.png\n5141.png\n5142.png\n5144.png\n5145.png\n5146.png\n5147.png\n5149.png\n5150.png\n5151.png\n5152.png\n5153.png\n5154.png\n5155.png\n5156.png\n5157.png\n5158.png\n5159.png\n5160.png\n5162.png\n5163.png\n5164.png\n5165.png\n5166.png\n5167.png\n5168.png\n5169.png\n5170.png\n5171.png\n5172.png\n5173.png\n5174.png\n5175.png\n5176.png\n5177.png\n5180.png\n5181.png\n5182.png\n5183.png\n5186.png\n5187.png\n5188.png\n5189.png\n5192.png\n5193.png\n5194.png\n5195.png\n5196.png\n5197.png\n5198.png\n5199.png\n5200.png\n5202.png\n5203.png\n5204.png\n5205.png\n5206.png\n5207.png\n5208.png\n5209.png\n5210.png\n5211.png\n5212.png\n5213.png\n5214.png\n5215.png\n5217.png\n5218.png\n5219.png\n5220.png\n5222.png\n5223.png\n5225.png\n5228.png\n5231.png\n5232.png\n5233.png\n5235.png\n5237.png\n5238.png\n5239.png\n5240.png\n5241.png\n5243.png\n5245.png\n5246.png\n5248.png\n5249.png\n5250.png\n5251.png\n5252.png\n5253.png\n5254.png\n5255.png\n5256.png\n5257.png\n5259.png\n5261.png\n5262.png\n5263.png\n5264.png\n5265.png\n5266.png\n5267.png\n5269.png\n5270.png\n5271.png\n5272.png\n5275.png\n5277.png\n5278.png\n5279.png\n5280.png\n5281.png\n5282.png\n5283.png\n5284.png\n5285.png\n5286.png\n5287.png\n5288.png\n5289.png\n5290.png\n5291.png\n5292.png\n5293.png\n5294.png\n5295.png\n5297.png\n5298.png\n5299.png\n5302.png\n5303.png\n5304.png\n5305.png\n5306.png\n5307.png\n5308.png\n5309.png\n5310.png\n5311.png\n5312.png\n5315.png\n5316.png\n5317.png\n5318.png\n5319.png\n5321.png\n5323.png\n5324.png\n5325.png\n5327.png\n5329.png\n5330.png\n5331.png\n5333.png\n5335.png\n5336.png\n5338.png\n5339.png\n5340.png\n5341.png\n5343.png\n5344.png\n5347.png\n5350.png\n5353.png\n5354.png\n5355.png\n5356.png\n5357.png\n5358.png\n5360.png\n5361.png\n5362.png\n5363.png\n5364.png\n5365.png\n5368.png\n5369.png\n5370.png\n5371.png\n5373.png\n5374.png\n5375.png\n5376.png\n5377.png\n5379.png\n5380.png\n5383.png\n5384.png\n5385.png\n5389.png\n5390.png\n5391.png\n5392.png\n5394.png\n5395.png\n5396.png\n5398.png\n5400.png\n5401.png\n5402.png\n5403.png\n5405.png\n5406.png\n5407.png\n5410.png\n5412.png\n5413.png\n5415.png\n5416.png\n5417.png\n5419.png\n5422.png\n5424.png\n5425.png\n5426.png\n5427.png\n5428.png\n5429.png\n5430.png\n5432.png\n5433.png\n5434.png\n5435.png\n5436.png\n5437.png\n5438.png\n5440.png\n5441.png\n5442.png\n5443.png\n5446.png\n5449.png\n5451.png\n5452.png\n5453.png\n5454.png\n5455.png\n5456.png\n5457.png\n5458.png\n5459.png\n5460.png\n5461.png\n5462.png\n5463.png\n5464.png\n5465.png\n5466.png\n5467.png\n5469.png\n5470.png\n5471.png\n5472.png\n5473.png\n5474.png\n5476.png\n5477.png\n5478.png\n5480.png\n5481.png\n5482.png\n5483.png\n5485.png\n5486.png\n5487.png\n5489.png\n5491.png\n5492.png\n5493.png\n5496.png\n5498.png\n5499.png\n5500.png\n5501.png\n5502.png\n5503.png\n5504.png\n5505.png\n5507.png\n5508.png\n5510.png\n5511.png\n5512.png\n5513.png\n5514.png\n5516.png\n5517.png\n5518.png\n5519.png\n5520.png\n5521.png\n5522.png\n5523.png\n5524.png\n5527.png\n5528.png\n5529.png\n5530.png\n5531.png\n5532.png\n5533.png\n5537.png\n5539.png\n5540.png\n5541.png\n5543.png\n5546.png\n5547.png\n5548.png\n5549.png\n5550.png\n5551.png\n5552.png\n5553.png\n5554.png\n5555.png\n5556.png\n5557.png\n5560.png\n5561.png\n5562.png\n5563.png\n5564.png\n5565.png\n5566.png\n5567.png\n5568.png\n5569.png\n5571.png\n5572.png\n5573.png\n5574.png\n5577.png\n5579.png\n5580.png\n5581.png\n5582.png\n5585.png\n5586.png\n5587.png\n5589.png\n5590.png\n5591.png\n5592.png\n5594.png\n5596.png\n5598.png\n5599.png\n5600.png\n5602.png\n5603.png\n5604.png\n5605.png\n5606.png\n5607.png\n5608.png\n5609.png\n5610.png\n5611.png\n5614.png\n5615.png\n5616.png\n5619.png\n5624.png\n5626.png\n5627.png\n5628.png\n5629.png\n5631.png\n5632.png\n5633.png\n5634.png\n5635.png\n5636.png\n5637.png\n5638.png\n5639.png\n5641.png\n5642.png\n5643.png\n5645.png\n5646.png\n5647.png\n5648.png\n5649.png\n5650.png\n5652.png\n5653.png\n5655.png\n5656.png\n5657.png\n5658.png\n5659.png\n5660.png\n5662.png\n5663.png\n5666.png\n5667.png\n5669.png\n5670.png\n5671.png\n5672.png\n5674.png\n5675.png\n5676.png\n5677.png\n5678.png\n5679.png\n5680.png\n5682.png\n5684.png\n5685.png\n5687.png\n5688.png\n5689.png\n5690.png\n5691.png\n5692.png\n5693.png\n5694.png\n5695.png\n5696.png\n5697.png\n5698.png\n5699.png\n5700.png\n5701.png\n5703.png\n5704.png\n5705.png\n5706.png\n5707.png\n5708.png\n5710.png\n5711.png\n5712.png\n5714.png\n5715.png\n5716.png\n5717.png\n5720.png\n5721.png\n5722.png\n5723.png\n5724.png\n5725.png\n5726.png\n5727.png\n5729.png\n5730.png\n5731.png\n5735.png\n5736.png\n5737.png\n5738.png\n5739.png\n5741.png\n5742.png\n5743.png\n5744.png\n5745.png\n5747.png\n5748.png\n5749.png\n5750.png\n5752.png\n5753.png\n5754.png\n5755.png\n5756.png\n5760.png\n5761.png\n5762.png\n5764.png\n5765.png\n5766.png\n5768.png\n5772.png\n5773.png\n5774.png\n5775.png\n5777.png\n5778.png\n5780.png\n5781.png\n5782.png\n5783.png\n5784.png\n5786.png\n5787.png\n5788.png\n5790.png\n5792.png\n5793.png\n5794.png\n5795.png\n5798.png\n5799.png\n5800.png\n5801.png\n5803.png\n5804.png\n5806.png\n5807.png\n5809.png\n5810.png\n5811.png\n5813.png\n5814.png\n5815.png\n5816.png\n5818.png\n5819.png\n5820.png\n5821.png\n5823.png\n5824.png\n5825.png\n5826.png\n5827.png\n5828.png\n5830.png\n5832.png\n5833.png\n5835.png\n5837.png\n5838.png\n5839.png\n5840.png\n5841.png\n5842.png\n5843.png\n5844.png\n5846.png\n5847.png\n5848.png\n5849.png\n5854.png\n5855.png\n5856.png\n5857.png\n5858.png\n5859.png\n5860.png\n5861.png\n5863.png\n5865.png\n5866.png\n5867.png\n5868.png\n5869.png\n5871.png\n5872.png\n5873.png\n5875.png\n5876.png\n5877.png\n5878.png\n5879.png\n5880.png\n5882.png\n5884.png\n5885.png\n5886.png\n5887.png\n5888.png\n5889.png\n5890.png\n5891.png\n5892.png\n5894.png\n5895.png\n5896.png\n5897.png\n5898.png\n5900.png\n5901.png\n5902.png\n5903.png\n5905.png\n5906.png\n5908.png\n5909.png\n5910.png\n5911.png\n5912.png\n5913.png\n5914.png\n5915.png\n5916.png\n5917.png\n5918.png\n5922.png\n5923.png\n5924.png\n5925.png\n5927.png\n5928.png\n5929.png\n5931.png\n5932.png\n5936.png\n5937.png\n5938.png\n5939.png\n5940.png\n5942.png\n5943.png\n5944.png\n5945.png\n5946.png\n5947.png\n5948.png\n5949.png\n5950.png\n5951.png\n5952.png\n5953.png\n5954.png\n5955.png\n5956.png\n5957.png\n5958.png\n5960.png\n5963.png\n5964.png\n5965.png\n5966.png\n5967.png\n5970.png\n5971.png\n5972.png\n5975.png\n5976.png\n5977.png\n5978.png\n5979.png\n5980.png\n5984.png\n5985.png\n5986.png\n5987.png\n5988.png\n5989.png\n5990.png\n5991.png\n5992.png\n5993.png\n5994.png\n5995.png\n5997.png\n5998.png\n6000.png\n6002.png\n6004.png\n6005.png\n6006.png\n6007.png\n6008.png\n6009.png\n6010.png\n6013.png\n6014.png\n6015.png\n6016.png\n6018.png\n6019.png\n6020.png\n6021.png\n6023.png\n6024.png\n6025.png\n6026.png\n6027.png\n6028.png\n6031.png\n6032.png\n6033.png\n6034.png\n6035.png\n6037.png\n6038.png\n6039.png\n6040.png\n6041.png\n6043.png\n6044.png\n6046.png\n6047.png\n6049.png\n6050.png\n6051.png\n6052.png\n6053.png\n6054.png\n6056.png\n6057.png\n6060.png\n6061.png\n6062.png\n6063.png\n6064.png\n6065.png\n6066.png\n6067.png\n6070.png\n6071.png\n6073.png\n6074.png\n6076.png\n6077.png\n6078.png\n6080.png\n6081.png\n6082.png\n6083.png\n6084.png\n6085.png\n6086.png\n6087.png\n6090.png\n6091.png\n6092.png\n6093.png\n6094.png\n6096.png\n6097.png\n6098.png\n6099.png\n6100.png\n6101.png\n6102.png\n6105.png\n6106.png\n6108.png\n6109.png\n6110.png\n6111.png\n6114.png\n6115.png\n6116.png\n6117.png\n6118.png\n6120.png\n6121.png\n6124.png\n6125.png\n6127.png\n6128.png\n6129.png\n6130.png\n6131.png\n6132.png\n6133.png\n6135.png\n6136.png\n6137.png\n6138.png\n6139.png\n6140.png\n6141.png\n6142.png\n6143.png\n6144.png\n6145.png\n6146.png\n6148.png\n6150.png\n6152.png\n6153.png\n6154.png\n6156.png\n6157.png\n6158.png\n6159.png\n6160.png\n6161.png\n6162.png\n6163.png\n6164.png\n6165.png\n6166.png\n6167.png\n6168.png\n6171.png\n6172.png\n6173.png\n6174.png\n6175.png\n6176.png\n6177.png\n6178.png\n6179.png\n6180.png\n6181.png\n6182.png\n6184.png\n6185.png\n6186.png\n6187.png\n6188.png\n6190.png\n6191.png\n6192.png\n6193.png\n6194.png\n6195.png\n6196.png\n6197.png\n6198.png\n6199.png\n6200.png\n6201.png\n6202.png\n6203.png\n6204.png\n6205.png\n6206.png\n6207.png\n6208.png\n6209.png\n6210.png\n6212.png\n6214.png\n6215.png\n6216.png\n6217.png\n6218.png\n6220.png\n6221.png\n6222.png\n6224.png\n6227.png\n6228.png\n6230.png\n6231.png\n6232.png\n6233.png\n6234.png\n6236.png\n6237.png\n6238.png\n6239.png\n6241.png\n6242.png\n6243.png\n6244.png\n6245.png\n6246.png\n6247.png\n6248.png\n6249.png\n6251.png\n6252.png\n6253.png\n6254.png\n6255.png\n6256.png\n6257.png\n6259.png\n6260.png\n6261.png\n6262.png\n6263.png\n6264.png\n6265.png\n6266.png\n6267.png\n6269.png\n6270.png\n6271.png\n6272.png\n6273.png\n6275.png\n6276.png\n6277.png\n6278.png\n6279.png\n6280.png\n6281.png\n6282.png\n6283.png\n6284.png\n6285.png\n6287.png\n6288.png\n6289.png\n6290.png\n6291.png\n6293.png\n6294.png\n6295.png\n6296.png\n6297.png\n6298.png\n6299.png\n6300.png\n6302.png\n6303.png\n6305.png\n6306.png\n6307.png\n6308.png\n6309.png\n6310.png\n6311.png\n6312.png\n6313.png\n6314.png\n6315.png\n6317.png\n6318.png\n6319.png\n6320.png\n6321.png\n6322.png\n6323.png\n6324.png\n6325.png\n6326.png\n6327.png\n6328.png\n6329.png\n6330.png\n6331.png\n6332.png\n6333.png\n6335.png\n6337.png\n6338.png\n6339.png\n6340.png\n6341.png\n6342.png\n6343.png\n6344.png\n6347.png\n6348.png\n6349.png\n6350.png\n6351.png\n6352.png\n6353.png\n6354.png\n6355.png\n6356.png\n6357.png\n6359.png\n6361.png\n6363.png\n6364.png\n6365.png\n6366.png\n6368.png\n6369.png\n6370.png\n6371.png\n6372.png\n6375.png\n6376.png\n6377.png\n6378.png\n6380.png\n6382.png\n6383.png\n6386.png\n6387.png\n6388.png\n6389.png\n6390.png\n6391.png\n6392.png\n6393.png\n6394.png\n6395.png\n6396.png\n6397.png\n6398.png\n6400.png\n6401.png\n6402.png\n6404.png\n6406.png\n6407.png\n6408.png\n6409.png\n6410.png\n6411.png\n6412.png\n6413.png\n6415.png\n6417.png\n6418.png\n6419.png\n6421.png\n6422.png\n6423.png\n6424.png\n6425.png\n6427.png\n6428.png\n6429.png\n6430.png\n6431.png\n6432.png\n6433.png\n6434.png\n6435.png\n6436.png\n6437.png\n6442.png\n6443.png\n6444.png\n6445.png\n6447.png\n6448.png\n6449.png\n6450.png\n6452.png\n6453.png\n6454.png\n6455.png\n6456.png\n6459.png\n6461.png\n6462.png\n6463.png\n6464.png\n6465.png\n6466.png\n6467.png\n6469.png\n6470.png\n6471.png\n6472.png\n6473.png\n6474.png\n6475.png\n6477.png\n6480.png\n6481.png\n6482.png\n6483.png\n6484.png\n6485.png\n6486.png\n6487.png\n6488.png\n6489.png\n6490.png\n6491.png\n6493.png\n6494.png\n6495.png\n6497.png\n6498.png\n6499.png\n6500.png\n6501.png\n6503.png\n6504.png\n6505.png\n6506.png\n6507.png\n6511.png\n6513.png\n6514.png\n6517.png\n6518.png\n6519.png\n6520.png\n6521.png\n6522.png\n6523.png\n6524.png\n6525.png\n6526.png\n6528.png\n6529.png\n6530.png\n6531.png\n6534.png\n6535.png\n6536.png\n6537.png\n6538.png\n6539.png\n6540.png\n6541.png\n6542.png\n6543.png\n6544.png\n6545.png\n6547.png\n6548.png\n6549.png\n6550.png\n6551.png\n6552.png\n6553.png\n6554.png\n6555.png\n6556.png\n6557.png\n6558.png\n6559.png\n6560.png\n6561.png\n6562.png\n6564.png\n6565.png\n6566.png\n6567.png\n6568.png\n6569.png\n6570.png\n6571.png\n6572.png\n6573.png\n6574.png\n6575.png\n6577.png\n6578.png\n6579.png\n6580.png\n6581.png\n6583.png\n6585.png\n6586.png\n6588.png\n6591.png\n6592.png\n6593.png\n6595.png\n6596.png\n6597.png\n6598.png\n6599.png\n6600.png\n6601.png\n6602.png\n6603.png\n6604.png\n6605.png\n6606.png\n6607.png\n6608.png\n6609.png\n6610.png\n6611.png\n6612.png\n6613.png\n6614.png\n6615.png\n6616.png\n6618.png\n6619.png\n6620.png\n6621.png\n6622.png\n6623.png\n6624.png\n6626.png\n6627.png\n6628.png\n6630.png\n6631.png\n6633.png\n6634.png\n6635.png\n6637.png\n6638.png\n6641.png\n6642.png\n6643.png\n6644.png\n6645.png\n6647.png\n6649.png\n6650.png\n6651.png\n6652.png\n6653.png\n6654.png\n6655.png\n6656.png\n6657.png\n6658.png\n6659.png\n6660.png\n6661.png\n6662.png\n6663.png\n6664.png\n6665.png\n6666.png\n6667.png\n6669.png\n6671.png\n6672.png\n6673.png\n6674.png\n6677.png\n6678.png\n6679.png\n6680.png\n6681.png\n6682.png\n6683.png\n6685.png\n6686.png\n6687.png\n6689.png\n6691.png\n6693.png\n6694.png\n6696.png\n6697.png\n6698.png\n6699.png\n6700.png\n6701.png\n6702.png\n6703.png\n6704.png\n6705.png\n6706.png\n6707.png\n6708.png\n6709.png\n6710.png\n6711.png\n6712.png\n6714.png\n6715.png\n6716.png\n6717.png\n6718.png\n6720.png\n6722.png\n6723.png\n6725.png\n6726.png\n6727.png\n6728.png\n6729.png\n6730.png\n6731.png\n6732.png\n6734.png\n6735.png\n6737.png\n6739.png\n6740.png\n6741.png\n6744.png\n6745.png\n6746.png\n6747.png\n6748.png\n6749.png\n6750.png\n6751.png\n6753.png\n6755.png\n6756.png\n6757.png\n6758.png\n6759.png\n6760.png\n6761.png\n6762.png\n6764.png\n6765.png\n6766.png\n6767.png\n6768.png\n6769.png\n6770.png\n6771.png\n6772.png\n6773.png\n6774.png\n6775.png\n6776.png\n6777.png\n6779.png\n6780.png\n6782.png\n6784.png\n6785.png\n6787.png\n6788.png\n6789.png\n6790.png\n6791.png\n6792.png\n6793.png\n6794.png\n6795.png\n6796.png\n6797.png\n6799.png\n6800.png\n6801.png\n6802.png\n6803.png\n6804.png\n6806.png\n6807.png\n6808.png\n6810.png\n6812.png\n6813.png\n6815.png\n6816.png\n6817.png\n6818.png\n6820.png\n6821.png\n6823.png\n6824.png\n6825.png\n6826.png\n6827.png\n6829.png\n6830.png\n6831.png\n6832.png\n6835.png\n6836.png\n6837.png\n6838.png\n6839.png\n6840.png\n6841.png\n6842.png\n6843.png\n6844.png\n6845.png\n6846.png\n6847.png\n6848.png\n6850.png\n6851.png\n6852.png\n6853.png\n6855.png\n6856.png\n6858.png\n6859.png\n6860.png\n6861.png\n6862.png\n6864.png\n6865.png\n6868.png\n6870.png\n6871.png\n6872.png\n6873.png\n6874.png\n6875.png\n6876.png\n6877.png\n6878.png\n6879.png\n6880.png\n6881.png\n6882.png\n6883.png\n6884.png\n6886.png\n6887.png\n6889.png\n6890.png\n6892.png\n6893.png\n6894.png\n6895.png\n6896.png\n6897.png\n6898.png\n6900.png\n6901.png\n6902.png\n6903.png\n6904.png\n6906.png\n6908.png\n6909.png\n6910.png\n6912.png\n6913.png\n6914.png\n6915.png\n6916.png\n6918.png\n6919.png\n6920.png\n6921.png\n6922.png\n6923.png\n6924.png\n6926.png\n6928.png\n6930.png\n6931.png\n6932.png\n6934.png\n6935.png\n6936.png\n6937.png\n6938.png\n6939.png\n6940.png\n6941.png\n6942.png\n6943.png\n6944.png\n6945.png\n6946.png\n6947.png\n6948.png\n6949.png\n6950.png\n6952.png\n6953.png\n6954.png\n6955.png\n6956.png\n6957.png\n6958.png\n6959.png\n6961.png\n6963.png\n6964.png\n6966.png\n6967.png\n6969.png\n6970.png\n6971.png\n6972.png\n6973.png\n6975.png\n6976.png\n6977.png\n6979.png\n6980.png\n6981.png\n6983.png\n6984.png\n6985.png\n6986.png\n6987.png\n6988.png\n6989.png\n6990.png\n6991.png\n6992.png\n6994.png\n6995.png\n', 'val_list': '0000.png\n0002.png\n0008.png\n0009.png\n0010.png\n0015.png\n0021.png\n0028.png\n0031.png\n0032.png\n0039.png\n0041.png\n0042.png\n0043.png\n0046.png\n0049.png\n0058.png\n0059.png\n0061.png\n0063.png\n0068.png\n0072.png\n0075.png\n0083.png\n0085.png\n0090.png\n0099.png\n0107.png\n0108.png\n0110.png\n0124.png\n0125.png\n0135.png\n0137.png\n0140.png\n0141.png\n0146.png\n0147.png\n0151.png\n0154.png\n0155.png\n0160.png\n0165.png\n0169.png\n0171.png\n0175.png\n0177.png\n0178.png\n0189.png\n0204.png\n0206.png\n0211.png\n0224.png\n0226.png\n0231.png\n0236.png\n0243.png\n0244.png\n0248.png\n0250.png\n0260.png\n0262.png\n0266.png\n0270.png\n0288.png\n0305.png\n0311.png\n0314.png\n0319.png\n0323.png\n0324.png\n0339.png\n0343.png\n0344.png\n0346.png\n0347.png\n0350.png\n0355.png\n0357.png\n0362.png\n0367.png\n0370.png\n0377.png\n0378.png\n0381.png\n0384.png\n0388.png\n0395.png\n0398.png\n0399.png\n0400.png\n0406.png\n0408.png\n0412.png\n0414.png\n0426.png\n0430.png\n0436.png\n0440.png\n0442.png\n0449.png\n0453.png\n0466.png\n0468.png\n0486.png\n0489.png\n0491.png\n0498.png\n0501.png\n0503.png\n0509.png\n0511.png\n0512.png\n0515.png\n0532.png\n0536.png\n0540.png\n0542.png\n0551.png\n0556.png\n0573.png\n0574.png\n0576.png\n0577.png\n0579.png\n0582.png\n0583.png\n0590.png\n0591.png\n0596.png\n0601.png\n0606.png\n0609.png\n0622.png\n0641.png\n0648.png\n0650.png\n0652.png\n0654.png\n0666.png\n0671.png\n0676.png\n0681.png\n0688.png\n0689.png\n0690.png\n0692.png\n0700.png\n0701.png\n0707.png\n0719.png\n0725.png\n0736.png\n0744.png\n0746.png\n0747.png\n0754.png\n0756.png\n0766.png\n0773.png\n0779.png\n0784.png\n0785.png\n0789.png\n0791.png\n0793.png\n0801.png\n0805.png\n0806.png\n0807.png\n0827.png\n0828.png\n0843.png\n0845.png\n0847.png\n0848.png\n0849.png\n0857.png\n0866.png\n0873.png\n0890.png\n0892.png\n0895.png\n0901.png\n0914.png\n0919.png\n0921.png\n0924.png\n0926.png\n0930.png\n0932.png\n0939.png\n0941.png\n0944.png\n0951.png\n0963.png\n0966.png\n0972.png\n0978.png\n0982.png\n0986.png\n0994.png\n1016.png\n1018.png\n1019.png\n1022.png\n1025.png\n1028.png\n1034.png\n1036.png\n1041.png\n1042.png\n1045.png\n1056.png\n1064.png\n1070.png\n1075.png\n1077.png\n1078.png\n1082.png\n1083.png\n1087.png\n1095.png\n1096.png\n1098.png\n1113.png\n1123.png\n1127.png\n1128.png\n1132.png\n1134.png\n1141.png\n1155.png\n1156.png\n1167.png\n1181.png\n1186.png\n1190.png\n1191.png\n1193.png\n1194.png\n1195.png\n1196.png\n1197.png\n1200.png\n1206.png\n1213.png\n1218.png\n1235.png\n1239.png\n1241.png\n1243.png\n1251.png\n1252.png\n1254.png\n1255.png\n1258.png\n1259.png\n1267.png\n1268.png\n1282.png\n1295.png\n1305.png\n1307.png\n1312.png\n1316.png\n1321.png\n1322.png\n1332.png\n1341.png\n1350.png\n1352.png\n1361.png\n1372.png\n1383.png\n1384.png\n1391.png\n1398.png\n1400.png\n1402.png\n1403.png\n1408.png\n1425.png\n1431.png\n1433.png\n1434.png\n1438.png\n1444.png\n1445.png\n1446.png\n1447.png\n1451.png\n1462.png\n1464.png\n1469.png\n1476.png\n1487.png\n1497.png\n1501.png\n1504.png\n1505.png\n1509.png\n1510.png\n1516.png\n1525.png\n1527.png\n1528.png\n1539.png\n1545.png\n1552.png\n1561.png\n1567.png\n1587.png\n1597.png\n1599.png\n1600.png\n1605.png\n1607.png\n1610.png\n1615.png\n1625.png\n1626.png\n1627.png\n1628.png\n1632.png\n1633.png\n1634.png\n1639.png\n1644.png\n1650.png\n1658.png\n1675.png\n1678.png\n1683.png\n1684.png\n1686.png\n1691.png\n1701.png\n1703.png\n1713.png\n1718.png\n1721.png\n1725.png\n1728.png\n1732.png\n1735.png\n1736.png\n1737.png\n1740.png\n1765.png\n1770.png\n1775.png\n1776.png\n1777.png\n1781.png\n1784.png\n1786.png\n1793.png\n1801.png\n1802.png\n1804.png\n1811.png\n1814.png\n1818.png\n1822.png\n1823.png\n1824.png\n1828.png\n1843.png\n1846.png\n1851.png\n1861.png\n1865.png\n1867.png\n1869.png\n1871.png\n1877.png\n1880.png\n1881.png\n1882.png\n1884.png\n1886.png\n1890.png\n1893.png\n1896.png\n1899.png\n1905.png\n1907.png\n1913.png\n1916.png\n1917.png\n1921.png\n1922.png\n1932.png\n1936.png\n1938.png\n1940.png\n1943.png\n1945.png\n1951.png\n1953.png\n1956.png\n1961.png\n1962.png\n1967.png\n1973.png\n1974.png\n1989.png\n1995.png\n1996.png\n1998.png\n2003.png\n2013.png\n2022.png\n2023.png\n2029.png\n2031.png\n2036.png\n2046.png\n2049.png\n2051.png\n2054.png\n2057.png\n2060.png\n2061.png\n2079.png\n2082.png\n2086.png\n2088.png\n2090.png\n2110.png\n2111.png\n2113.png\n2115.png\n2116.png\n2123.png\n2131.png\n2141.png\n2145.png\n2150.png\n2154.png\n2156.png\n2164.png\n2168.png\n2179.png\n2182.png\n2186.png\n2187.png\n2192.png\n2194.png\n2195.png\n2198.png\n2206.png\n2208.png\n2209.png\n2215.png\n2216.png\n2230.png\n2231.png\n2238.png\n2240.png\n2241.png\n2244.png\n2251.png\n2252.png\n2254.png\n2258.png\n2276.png\n2281.png\n2284.png\n2288.png\n2292.png\n2294.png\n2295.png\n2302.png\n2303.png\n2304.png\n2306.png\n2308.png\n2322.png\n2339.png\n2345.png\n2347.png\n2349.png\n2357.png\n2359.png\n2361.png\n2366.png\n2373.png\n2384.png\n2388.png\n2396.png\n2403.png\n2405.png\n2411.png\n2414.png\n2419.png\n2420.png\n2424.png\n2429.png\n2430.png\n2434.png\n2438.png\n2448.png\n2449.png\n2450.png\n2451.png\n2454.png\n2455.png\n2460.png\n2462.png\n2465.png\n2466.png\n2468.png\n2477.png\n2483.png\n2493.png\n2495.png\n2496.png\n2501.png\n2516.png\n2519.png\n2522.png\n2524.png\n2525.png\n2537.png\n2540.png\n2542.png\n2548.png\n2549.png\n2551.png\n2554.png\n2557.png\n2559.png\n2570.png\n2573.png\n2587.png\n2594.png\n2596.png\n2603.png\n2606.png\n2615.png\n2616.png\n2645.png\n2652.png\n2658.png\n2666.png\n2678.png\n2679.png\n2683.png\n2689.png\n2690.png\n2691.png\n2696.png\n2697.png\n2701.png\n2715.png\n2727.png\n2729.png\n2736.png\n2739.png\n2743.png\n2751.png\n2752.png\n2755.png\n2761.png\n2764.png\n2776.png\n2777.png\n2781.png\n2788.png\n2791.png\n2792.png\n2798.png\n2801.png\n2804.png\n2809.png\n2811.png\n2820.png\n2821.png\n2824.png\n2825.png\n2830.png\n2833.png\n2837.png\n2843.png\n2851.png\n2852.png\n2853.png\n2856.png\n2857.png\n2874.png\n2892.png\n2898.png\n2901.png\n2904.png\n2905.png\n2914.png\n2922.png\n2927.png\n2931.png\n2932.png\n2936.png\n2939.png\n2944.png\n2949.png\n2959.png\n2965.png\n2974.png\n2981.png\n2990.png\n3000.png\n3001.png\n3008.png\n3013.png\n3015.png\n3024.png\n3031.png\n3034.png\n3042.png\n3052.png\n3053.png\n3066.png\n3067.png\n3074.png\n3077.png\n3089.png\n3093.png\n3094.png\n3098.png\n3100.png\n3104.png\n3107.png\n3110.png\n3116.png\n3119.png\n3127.png\n3131.png\n3138.png\n3141.png\n3145.png\n3147.png\n3148.png\n3155.png\n3170.png\n3179.png\n3187.png\n3190.png\n3191.png\n3201.png\n3207.png\n3211.png\n3212.png\n3214.png\n3217.png\n3219.png\n3223.png\n3229.png\n3230.png\n3231.png\n3233.png\n3234.png\n3253.png\n3257.png\n3263.png\n3271.png\n3275.png\n3278.png\n3286.png\n3287.png\n3289.png\n3291.png\n3292.png\n3298.png\n3301.png\n3304.png\n3310.png\n3311.png\n3314.png\n3327.png\n3331.png\n3341.png\n3344.png\n3347.png\n3348.png\n3357.png\n3369.png\n3370.png\n3372.png\n3373.png\n3375.png\n3376.png\n3379.png\n3384.png\n3391.png\n3392.png\n3401.png\n3403.png\n3411.png\n3426.png\n3431.png\n3434.png\n3445.png\n3457.png\n3465.png\n3482.png\n3483.png\n3484.png\n3487.png\n3492.png\n3495.png\n3506.png\n3509.png\n3511.png\n3512.png\n3523.png\n3527.png\n3530.png\n3536.png\n3537.png\n3540.png\n3548.png\n3555.png\n3561.png\n3568.png\n3571.png\n3574.png\n3577.png\n3579.png\n3587.png\n3591.png\n3597.png\n3619.png\n3639.png\n3647.png\n3648.png\n3657.png\n3660.png\n3663.png\n3669.png\n3670.png\n3672.png\n3681.png\n3693.png\n3694.png\n3698.png\n3703.png\n3711.png\n3712.png\n3713.png\n3714.png\n3724.png\n3730.png\n3739.png\n3744.png\n3747.png\n3748.png\n3760.png\n3761.png\n3771.png\n3772.png\n3775.png\n3777.png\n3785.png\n3787.png\n3796.png\n3812.png\n3831.png\n3834.png\n3835.png\n3839.png\n3846.png\n3851.png\n3854.png\n3856.png\n3865.png\n3871.png\n3889.png\n3892.png\n3894.png\n3897.png\n3912.png\n3914.png\n3916.png\n3918.png\n3919.png\n3921.png\n3922.png\n3926.png\n3927.png\n3946.png\n3954.png\n3956.png\n3958.png\n3962.png\n3966.png\n3973.png\n3978.png\n3985.png\n3987.png\n3990.png\n4000.png\n4018.png\n4019.png\n4032.png\n4038.png\n4061.png\n4073.png\n4082.png\n4094.png\n4096.png\n4103.png\n4109.png\n4113.png\n4137.png\n4140.png\n4144.png\n4145.png\n4148.png\n4150.png\n4154.png\n4158.png\n4168.png\n4171.png\n4175.png\n4185.png\n4196.png\n4203.png\n4222.png\n4223.png\n4230.png\n4235.png\n4239.png\n4241.png\n4243.png\n4248.png\n4253.png\n4258.png\n4264.png\n4269.png\n4271.png\n4276.png\n4289.png\n4308.png\n4311.png\n4317.png\n4318.png\n4319.png\n4325.png\n4327.png\n4338.png\n4339.png\n4349.png\n4373.png\n4380.png\n4389.png\n4391.png\n4392.png\n4394.png\n4395.png\n4399.png\n4400.png\n4401.png\n4405.png\n4407.png\n4410.png\n4414.png\n4419.png\n4423.png\n4424.png\n4425.png\n4426.png\n4428.png\n4434.png\n4449.png\n4476.png\n4483.png\n4486.png\n4493.png\n4508.png\n4511.png\n4515.png\n4517.png\n4523.png\n4525.png\n4527.png\n4530.png\n4531.png\n4532.png\n4533.png\n4547.png\n4558.png\n4561.png\n4562.png\n4564.png\n4565.png\n4572.png\n4574.png\n4580.png\n4581.png\n4587.png\n4603.png\n4604.png\n4607.png\n4610.png\n4612.png\n4619.png\n4621.png\n4635.png\n4636.png\n4637.png\n4638.png\n4643.png\n4662.png\n4666.png\n4673.png\n4681.png\n4682.png\n4684.png\n4686.png\n4690.png\n4700.png\n4708.png\n4718.png\n4719.png\n4725.png\n4726.png\n4733.png\n4735.png\n4745.png\n4747.png\n4749.png\n4755.png\n4757.png\n4760.png\n4767.png\n4770.png\n4784.png\n4792.png\n4821.png\n4824.png\n4831.png\n4832.png\n4835.png\n4837.png\n4845.png\n4849.png\n4857.png\n4858.png\n4862.png\n4869.png\n4871.png\n4875.png\n4881.png\n4882.png\n4887.png\n4890.png\n4903.png\n4909.png\n4918.png\n4938.png\n4939.png\n4945.png\n4946.png\n4948.png\n4961.png\n4962.png\n4963.png\n4964.png\n4965.png\n4972.png\n4978.png\n4980.png\n4981.png\n4986.png\n4991.png\n4995.png\n5000.png\n5007.png\n5010.png\n5011.png\n5012.png\n5013.png\n5014.png\n5017.png\n5018.png\n5024.png\n5030.png\n5032.png\n5037.png\n5039.png\n5042.png\n5043.png\n5047.png\n5057.png\n5060.png\n5065.png\n5066.png\n5072.png\n5078.png\n5080.png\n5087.png\n5088.png\n5090.png\n5092.png\n5096.png\n5105.png\n5108.png\n5116.png\n5120.png\n5129.png\n5143.png\n5148.png\n5161.png\n5179.png\n5184.png\n5185.png\n5190.png\n5191.png\n5201.png\n5216.png\n5221.png\n5224.png\n5226.png\n5227.png\n5229.png\n5234.png\n5236.png\n5242.png\n5244.png\n5247.png\n5258.png\n5260.png\n5268.png\n5273.png\n5274.png\n5276.png\n5296.png\n5300.png\n5301.png\n5313.png\n5314.png\n5320.png\n5322.png\n5332.png\n5337.png\n5345.png\n5346.png\n5348.png\n5349.png\n5359.png\n5366.png\n5367.png\n5378.png\n5382.png\n5386.png\n5387.png\n5393.png\n5399.png\n5404.png\n5408.png\n5409.png\n5411.png\n5414.png\n5418.png\n5420.png\n5423.png\n5431.png\n5439.png\n5444.png\n5445.png\n5447.png\n5448.png\n5450.png\n5475.png\n5479.png\n5484.png\n5488.png\n5490.png\n5494.png\n5495.png\n5497.png\n5506.png\n5509.png\n5515.png\n5525.png\n5526.png\n5534.png\n5535.png\n5536.png\n5538.png\n5542.png\n5544.png\n5545.png\n5559.png\n5570.png\n5575.png\n5576.png\n5578.png\n5583.png\n5584.png\n5593.png\n5595.png\n5597.png\n5601.png\n5612.png\n5613.png\n5617.png\n5618.png\n5621.png\n5622.png\n5623.png\n5625.png\n5630.png\n5640.png\n5644.png\n5651.png\n5654.png\n5661.png\n5665.png\n5668.png\n5673.png\n5681.png\n5683.png\n5702.png\n5709.png\n5713.png\n5718.png\n5719.png\n5728.png\n5732.png\n5733.png\n5734.png\n5740.png\n5746.png\n5751.png\n5757.png\n5758.png\n5759.png\n5763.png\n5767.png\n5769.png\n5771.png\n5776.png\n5785.png\n5789.png\n5796.png\n5797.png\n5802.png\n5805.png\n5808.png\n5812.png\n5817.png\n5822.png\n5829.png\n5831.png\n5836.png\n5850.png\n5851.png\n5852.png\n5853.png\n5862.png\n5864.png\n5870.png\n5874.png\n5881.png\n5883.png\n5893.png\n5899.png\n5904.png\n5907.png\n5919.png\n5920.png\n5921.png\n5930.png\n5933.png\n5934.png\n5935.png\n5941.png\n5959.png\n5962.png\n5968.png\n5969.png\n5973.png\n5974.png\n5981.png\n5983.png\n5999.png\n6001.png\n6003.png\n6011.png\n6012.png\n6017.png\n6022.png\n6029.png\n6030.png\n6042.png\n6045.png\n6055.png\n6058.png\n6059.png\n6068.png\n6069.png\n6072.png\n6075.png\n6088.png\n6089.png\n6095.png\n6103.png\n6104.png\n6107.png\n6112.png\n6113.png\n6119.png\n6122.png\n6123.png\n6134.png\n6147.png\n6149.png\n6155.png\n6169.png\n6183.png\n6189.png\n6211.png\n6213.png\n6219.png\n6223.png\n6225.png\n6226.png\n6229.png\n6235.png\n6240.png\n6250.png\n6258.png\n6268.png\n6274.png\n6286.png\n6292.png\n6301.png\n6304.png\n6316.png\n6334.png\n6336.png\n6345.png\n6346.png\n6358.png\n6360.png\n6362.png\n6367.png\n6373.png\n6374.png\n6379.png\n6381.png\n6384.png\n6385.png\n6399.png\n6403.png\n6405.png\n6414.png\n6416.png\n6420.png\n6426.png\n6438.png\n6439.png\n6440.png\n6441.png\n6446.png\n6451.png\n6457.png\n6458.png\n6460.png\n6468.png\n6476.png\n6478.png\n6479.png\n6492.png\n6496.png\n6502.png\n6508.png\n6509.png\n6510.png\n6512.png\n6515.png\n6516.png\n6527.png\n6532.png\n6533.png\n6546.png\n6563.png\n6576.png\n6582.png\n6584.png\n6587.png\n6589.png\n6590.png\n6594.png\n6617.png\n6625.png\n6629.png\n6632.png\n6636.png\n6639.png\n6640.png\n6646.png\n6648.png\n6668.png\n6670.png\n6675.png\n6676.png\n6684.png\n6688.png\n6690.png\n6692.png\n6695.png\n6713.png\n6719.png\n6721.png\n6724.png\n6733.png\n6736.png\n6738.png\n6742.png\n6743.png\n6752.png\n6754.png\n6763.png\n6778.png\n6781.png\n6783.png\n6786.png\n6798.png\n6805.png\n6809.png\n6811.png\n6814.png\n6819.png\n6822.png\n6828.png\n6833.png\n6834.png\n6849.png\n6854.png\n6857.png\n6863.png\n6866.png\n6867.png\n6869.png\n6885.png\n6888.png\n6891.png\n6899.png\n6905.png\n6907.png\n6911.png\n6917.png\n6925.png\n6927.png\n6929.png\n6933.png\n6951.png\n6960.png\n6962.png\n6965.png\n6968.png\n6974.png\n6978.png\n6982.png\n6993.png\n', 'hard_list': '0001.png\n0003.png\n0004.png\n0006.png\n0007.png\n0013.png\n0017.png\n0023.png\n0027.png\n0033.png\n0037.png\n0040.png\n0053.png\n0057.png\n0069.png\n0070.png\n0074.png\n0076.png\n0077.png\n0081.png\n0082.png\n0084.png\n0098.png\n0117.png\n0121.png\n0127.png\n0129.png\n0150.png\n0156.png\n0157.png\n0170.png\n0174.png\n0180.png\n0181.png\n0188.png\n0193.png\n0194.png\n0200.png\n0202.png\n0203.png\n0208.png\n0212.png\n0214.png\n0220.png\n0242.png\n0245.png\n0247.png\n0253.png\n0254.png\n0256.png\n0259.png\n0261.png\n0271.png\n0280.png\n0281.png\n0285.png\n0300.png\n0302.png\n0304.png\n0307.png\n0310.png\n0316.png\n0328.png\n0329.png\n0332.png\n0335.png\n0338.png\n0340.png\n0342.png\n0352.png\n0363.png\n0368.png\n0371.png\n0376.png\n0379.png\n0393.png\n0402.png\n0409.png\n0417.png\n0422.png\n0428.png\n0437.png\n0441.png\n0445.png\n0504.png\n0505.png\n0506.png\n0516.png\n0520.png\n0524.png\n0553.png\n0555.png\n0557.png\n0558.png\n0570.png\n0584.png\n0588.png\n0600.png\n0605.png\n0613.png\n0623.png\n0625.png\n0626.png\n0628.png\n0653.png\n0655.png\n0657.png\n0668.png\n0686.png\n0698.png\n0705.png\n0710.png\n0711.png\n0716.png\n0734.png\n0737.png\n0751.png\n0764.png\n0770.png\n0781.png\n0794.png\n0812.png\n0820.png\n0822.png\n0824.png\n0826.png\n0832.png\n0841.png\n0856.png\n0863.png\n0878.png\n0884.png\n0885.png\n0896.png\n0897.png\n0899.png\n0900.png\n0905.png\n0908.png\n0918.png\n0937.png\n0943.png\n0947.png\n0955.png\n0958.png\n0961.png\n0970.png\n0975.png\n0980.png\n0989.png\n0996.png\n1002.png\n1003.png\n1005.png\n1011.png\n1012.png\n1020.png\n1023.png\n1043.png\n1048.png\n1051.png\n1053.png\n1060.png\n1062.png\n1063.png\n1066.png\n1085.png\n1089.png\n1102.png\n1103.png\n1112.png\n1117.png\n1119.png\n1124.png\n1125.png\n1126.png\n1135.png\n1136.png\n1148.png\n1159.png\n1164.png\n1170.png\n1173.png\n1178.png\n1182.png\n1183.png\n1189.png\n1207.png\n1212.png\n1216.png\n1217.png\n1242.png\n1274.png\n1276.png\n1278.png\n1279.png\n1301.png\n1308.png\n1315.png\n1317.png\n1329.png\n1333.png\n1334.png\n1335.png\n1339.png\n1342.png\n1354.png\n1378.png\n1386.png\n1387.png\n1397.png\n1407.png\n1414.png\n1420.png\n1423.png\n1441.png\n1449.png\n1468.png\n1471.png\n1480.png\n1483.png\n1484.png\n1489.png\n1503.png\n1520.png\n1532.png\n1555.png\n1559.png\n1564.png\n1572.png\n1576.png\n1579.png\n1584.png\n1595.png\n1609.png\n1612.png\n1616.png\n1621.png\n1623.png\n1624.png\n1641.png\n1642.png\n1648.png\n1657.png\n1659.png\n1665.png\n1666.png\n1670.png\n1672.png\n1679.png\n1680.png\n1687.png\n1697.png\n1698.png\n1700.png\n1709.png\n1719.png\n1724.png\n1757.png\n1760.png\n1762.png\n1773.png\n1783.png\n1794.png\n1800.png\n1803.png\n1806.png\n1807.png\n1812.png\n1829.png\n1832.png\n1834.png\n1842.png\n1844.png\n1845.png\n1847.png\n1856.png\n1858.png\n1859.png\n1862.png\n1885.png\n1888.png\n1891.png\n1906.png\n1923.png\n1927.png\n1939.png\n1963.png\n1980.png\n1986.png\n1991.png\n1999.png\n2004.png\n2005.png\n2012.png\n2019.png\n2020.png\n2021.png\n2025.png\n2028.png\n2030.png\n2032.png\n2041.png\n2067.png\n2069.png\n2072.png\n2080.png\n2096.png\n2120.png\n2121.png\n2122.png\n2129.png\n2130.png\n2144.png\n2147.png\n2162.png\n2174.png\n2181.png\n2183.png\n2203.png\n2207.png\n2220.png\n2227.png\n2229.png\n2256.png\n2259.png\n2260.png\n2261.png\n2266.png\n2267.png\n2272.png\n2273.png\n2285.png\n2286.png\n2289.png\n2299.png\n2300.png\n2311.png\n2313.png\n2319.png\n2323.png\n2324.png\n2330.png\n2335.png\n2337.png\n2342.png\n2351.png\n2355.png\n2364.png\n2367.png\n2375.png\n2383.png\n2391.png\n2394.png\n2400.png\n2401.png\n2408.png\n2416.png\n2417.png\n2439.png\n2442.png\n2443.png\n2447.png\n2458.png\n2469.png\n2474.png\n2478.png\n2480.png\n2502.png\n2511.png\n2515.png\n2517.png\n2529.png\n2530.png\n2539.png\n2556.png\n2558.png\n2572.png\n2578.png\n2579.png\n2580.png\n2584.png\n2621.png\n2633.png\n2638.png\n2642.png\n2648.png\n2657.png\n2681.png\n2682.png\n2717.png\n2720.png\n2724.png\n2730.png\n2733.png\n2746.png\n2747.png\n2749.png\n2750.png\n2753.png\n2767.png\n2775.png\n2787.png\n2797.png\n2808.png\n2815.png\n2835.png\n2836.png\n2838.png\n2854.png\n2858.png\n2866.png\n2867.png\n2879.png\n2880.png\n2888.png\n2893.png\n2895.png\n2909.png\n2910.png\n2915.png\n2917.png\n2920.png\n2921.png\n2928.png\n2934.png\n2938.png\n2955.png\n2977.png\n2991.png\n3002.png\n3005.png\n3010.png\n3021.png\n3022.png\n3027.png\n3028.png\n3040.png\n3065.png\n3072.png\n3075.png\n3082.png\n3101.png\n3109.png\n3121.png\n3122.png\n3123.png\n3130.png\n3132.png\n3139.png\n3151.png\n3158.png\n3159.png\n3162.png\n3166.png\n3184.png\n3193.png\n3195.png\n3203.png\n3205.png\n3206.png\n3209.png\n3221.png\n3222.png\n3224.png\n3228.png\n3240.png\n3243.png\n3247.png\n3248.png\n3255.png\n3258.png\n3261.png\n3273.png\n3280.png\n3305.png\n3308.png\n3309.png\n3312.png\n3316.png\n3326.png\n3334.png\n3339.png\n3342.png\n3351.png\n3361.png\n3362.png\n3367.png\n3382.png\n3389.png\n3393.png\n3396.png\n3413.png\n3416.png\n3418.png\n3423.png\n3425.png\n3433.png\n3436.png\n3437.png\n3439.png\n3442.png\n3451.png\n3455.png\n3458.png\n3459.png\n3460.png\n3461.png\n3466.png\n3467.png\n3470.png\n3475.png\n3476.png\n3479.png\n3486.png\n3489.png\n3499.png\n3519.png\n3545.png\n3546.png\n3556.png\n3589.png\n3594.png\n3614.png\n3621.png\n3632.png\n3651.png\n3653.png\n3654.png\n3659.png\n3674.png\n3678.png\n3685.png\n3686.png\n3687.png\n3688.png\n3695.png\n3697.png\n3704.png\n3716.png\n3722.png\n3723.png\n3728.png\n3732.png\n3733.png\n3734.png\n3749.png\n3756.png\n3759.png\n3765.png\n3774.png\n3788.png\n3792.png\n3803.png\n3807.png\n3822.png\n3825.png\n3826.png\n3829.png\n3843.png\n3844.png\n3845.png\n3852.png\n3853.png\n3862.png\n3869.png\n3878.png\n3881.png\n3882.png\n3883.png\n3891.png\n3895.png\n3901.png\n3931.png\n3935.png\n3945.png\n3952.png\n3961.png\n3969.png\n3972.png\n3979.png\n3981.png\n3986.png\n3993.png\n3996.png\n4003.png\n4004.png\n4005.png\n4009.png\n4017.png\n4023.png\n4030.png\n4031.png\n4040.png\n4047.png\n4048.png\n4053.png\n4056.png\n4060.png\n4083.png\n4088.png\n4090.png\n4093.png\n4097.png\n4112.png\n4123.png\n4126.png\n4127.png\n4130.png\n4135.png\n4149.png\n4155.png\n4167.png\n4169.png\n4173.png\n4174.png\n4180.png\n4182.png\n4186.png\n4191.png\n4192.png\n4194.png\n4195.png\n4198.png\n4199.png\n4201.png\n4207.png\n4208.png\n4211.png\n4212.png\n4216.png\n4217.png\n4220.png\n4224.png\n4231.png\n4244.png\n4247.png\n4255.png\n4259.png\n4260.png\n4265.png\n4270.png\n4278.png\n4288.png\n4292.png\n4298.png\n4304.png\n4305.png\n4307.png\n4312.png\n4315.png\n4316.png\n4321.png\n4324.png\n4326.png\n4337.png\n4342.png\n4367.png\n4370.png\n4371.png\n4377.png\n4384.png\n4385.png\n4388.png\n4403.png\n4408.png\n4418.png\n4420.png\n4422.png\n4439.png\n4440.png\n4441.png\n4442.png\n4443.png\n4448.png\n4459.png\n4463.png\n4464.png\n4472.png\n4473.png\n4474.png\n4482.png\n4492.png\n4500.png\n4501.png\n4502.png\n4503.png\n4506.png\n4514.png\n4516.png\n4534.png\n4543.png\n4546.png\n4559.png\n4560.png\n4566.png\n4571.png\n4573.png\n4578.png\n4579.png\n4588.png\n4617.png\n4618.png\n4622.png\n4624.png\n4625.png\n4640.png\n4644.png\n4647.png\n4655.png\n4658.png\n4663.png\n4671.png\n4699.png\n4705.png\n4707.png\n4711.png\n4716.png\n4717.png\n4721.png\n4724.png\n4728.png\n4758.png\n4774.png\n4776.png\n4786.png\n4787.png\n4798.png\n4802.png\n4806.png\n4807.png\n4808.png\n4811.png\n4838.png\n4846.png\n4847.png\n4854.png\n4860.png\n4877.png\n4883.png\n4886.png\n4894.png\n4897.png\n4907.png\n4910.png\n4913.png\n4930.png\n4936.png\n4951.png\n4959.png\n4982.png\n4985.png\n4989.png\n4990.png\n4994.png\n5001.png\n5009.png\n5015.png\n5028.png\n5029.png\n5038.png\n5041.png\n5056.png\n5062.png\n5069.png\n5076.png\n5079.png\n5085.png\n5098.png\n5106.png\n5126.png\n5128.png\n5154.png\n5157.png\n5158.png\n5169.png\n5182.png\n5183.png\n5194.png\n5211.png\n5213.png\n5232.png\n5233.png\n5248.png\n5253.png\n5257.png\n5282.png\n5283.png\n5286.png\n5288.png\n5302.png\n5304.png\n5305.png\n5317.png\n5333.png\n5336.png\n5354.png\n5358.png\n5361.png\n5365.png\n5391.png\n5400.png\n5401.png\n5405.png\n5406.png\n5417.png\n5419.png\n5424.png\n5428.png\n5438.png\n5446.png\n5449.png\n5455.png\n5457.png\n5464.png\n5471.png\n5472.png\n5473.png\n5483.png\n5496.png\n5516.png\n5519.png\n5520.png\n5528.png\n5551.png\n5553.png\n5574.png\n5580.png\n5587.png\n5589.png\n5590.png\n5603.png\n5609.png\n5619.png\n5629.png\n5631.png\n5634.png\n5647.png\n5648.png\n5656.png\n5657.png\n5671.png\n5679.png\n5689.png\n5697.png\n5704.png\n5707.png\n5711.png\n5721.png\n5730.png\n5739.png\n5742.png\n5761.png\n5762.png\n5775.png\n5787.png\n5790.png\n5804.png\n5843.png\n5844.png\n5846.png\n5848.png\n5849.png\n5856.png\n5859.png\n5863.png\n5872.png\n5875.png\n5880.png\n5886.png\n5900.png\n5911.png\n5914.png\n5923.png\n5931.png\n5971.png\n5972.png\n5978.png\n5979.png\n5984.png\n5987.png\n5988.png\n5989.png\n5993.png\n6000.png\n6005.png\n6009.png\n6019.png\n6023.png\n6026.png\n6049.png\n6056.png\n6077.png\n6078.png\n6082.png\n6093.png\n6097.png\n6115.png\n6118.png\n6120.png\n6128.png\n6130.png\n6131.png\n6132.png\n6140.png\n6142.png\n6143.png\n6148.png\n6158.png\n6162.png\n6168.png\n6175.png\n6177.png\n6185.png\n6196.png\n6197.png\n6202.png\n6205.png\n6207.png\n6214.png\n6241.png\n6244.png\n6248.png\n6255.png\n6256.png\n6261.png\n6280.png\n6284.png\n6328.png\n6329.png\n6331.png\n6344.png\n6389.png\n6390.png\n6395.png\n6409.png\n6424.png\n6430.png\n6444.png\n6452.png\n6455.png\n6461.png\n6469.png\n6475.png\n6480.png\n6491.png\n6494.png\n6498.png\n6499.png\n6503.png\n6504.png\n6507.png\n6520.png\n6524.png\n6537.png\n6538.png\n6542.png\n6544.png\n6545.png\n6549.png\n6551.png\n6560.png\n6569.png\n6574.png\n6580.png\n6581.png\n6603.png\n6607.png\n6611.png\n6613.png\n6614.png\n6619.png\n6621.png\n6630.png\n6649.png\n6655.png\n6658.png\n6659.png\n6672.png\n6673.png\n6681.png\n6693.png\n6700.png\n6709.png\n6710.png\n6717.png\n6725.png\n6726.png\n6732.png\n6737.png\n6744.png\n6747.png\n6749.png\n6757.png\n6762.png\n6770.png\n6779.png\n6784.png\n6789.png\n6791.png\n6794.png\n6825.png\n6832.png\n6839.png\n6848.png\n6876.png\n6895.png\n6896.png\n6897.png\n6902.png\n6908.png\n6920.png\n6921.png\n6928.png\n6937.png\n6942.png\n6945.png\n6947.png\n6948.png\n6957.png\n6959.png\n6970.png\n6972.png\n6976.png\n6977.png\n6979.png\n6994.png\n'}

# ============================================================================
# SOURCE: aic_dual_m2f
# ============================================================================
_SOURCES['aic_dual_m2f'] = r''''''
_PACKAGES.add('aic_dual_m2f')

# ============================================================================
# SOURCE: aic_dual_m2f.config
# ============================================================================
_SOURCES['aic_dual_m2f.config'] = r'''from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]

def _merge(base, overrides):
    result = deepcopy(base)
    for key, value in overrides.items():
        result[key] = _merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else value
    return result

def load_config(path, _visited=None):
    path = Path(path).resolve(strict=True)
    visited = set() if _visited is None else _visited
    if path in visited: raise ValueError('Cyclic config inheritance')
    visited.add(path)
    config = yaml.safe_load(path.read_text(encoding='utf-8'))
    parent = config.pop('extends', None)
    if parent: config = _merge(load_config(path.parent / parent, visited), config)
    encoder = config['model'].get('encoder', 'dual')
    if encoder not in ('dual', 'dino'):
        raise ValueError('Unknown encoder selection')
    for key in (('dino_weights', 'yolo_weights') if encoder == 'dual' else ('dino_weights',)):
        p = Path(config['model'][key])
        config['model'][key] = str(p if p.is_absolute() else PROJECT_ROOT / p)
    p = Path(config['training']['output_dir'])
    config['training']['output_dir'] = str(p if p.is_absolute() else PROJECT_ROOT / p)
    t = config['training']
    if t.get('initial_checkpoint'):
        p = Path(t['initial_checkpoint'])
        t['initial_checkpoint'] = str(p if p.is_absolute() else PROJECT_ROOT / p)
    if t['physical_batch_size'] < 1 or t['target_effective_batch'] % t['physical_batch_size']:
        raise ValueError('Effective batch must be divisible by physical batch')
    if not 0 <= t['warmup_epochs'] < t['max_epochs']:
        raise ValueError('Warmup must finish before the final epoch')
    if config['model']['num_classes'] != 8: raise ValueError('This project uses eight classes')
    if config['data'].get('split_mode', 'holdout') not in ('holdout', 'full'):
        raise ValueError('Unknown data split mode')
    groups = config['model'].get('block_fusion_groups')
    if groups is not None:
        anchors = config['model']['interaction_indexes']
        if len(anchors)!=4 or any(len(group)!=3 or anchor not in group for anchor,group in zip(anchors,groups)):
            raise ValueError('Adjacent block groups must cover the four adapter anchors')
    return config
'''

# ============================================================================
# SOURCE: aic_dual_m2f.data
# ============================================================================
_SOURCES['aic_dual_m2f.data'] = r''''''
_PACKAGES.add('aic_dual_m2f.data')

# ============================================================================
# SOURCE: aic_dual_m2f.data.constants
# ============================================================================
_SOURCES['aic_dual_m2f.data.constants'] = r'''from __future__ import annotations

import numpy as np


CLASS_NAMES = (
    "Background",
    "Building",
    "Road",
    "Water",
    "Barren",
    "Vegetation",
    "Agricultural",
    "Vehicle",
)
NUM_CLASSES = len(CLASS_NAMES)
IGNORE_OFFICIAL_ID = 0
IGNORE_INTERNAL_ID = 255

_OFFICIAL_TO_INTERNAL = np.array([255, 0, 1, 2, 3, 4, 5, 6, 7], dtype=np.uint8)
_INTERNAL_TO_OFFICIAL = np.arange(1, 9, dtype=np.uint8)


def map_official_to_internal(mask: np.ndarray) -> np.ndarray:
    array = np.asarray(mask)
    if array.ndim != 2:
        raise ValueError(f"Expected a two-dimensional label mask, got {array.shape}")
    values = np.unique(array)
    invalid = values[(values < 0) | (values > 8)]
    if invalid.size:
        raise ValueError(f"Official mask contains invalid IDs: {invalid.tolist()}")
    return _OFFICIAL_TO_INTERNAL[array.astype(np.int64, copy=False)]


def map_internal_to_official(mask: np.ndarray) -> np.ndarray:
    array = np.asarray(mask)
    if array.ndim != 2:
        raise ValueError(f"Expected a two-dimensional label mask, got {array.shape}")
    valid = (array >= 0) & (array < NUM_CLASSES)
    ignored = array == IGNORE_INTERNAL_ID
    if not np.all(valid | ignored):
        invalid = np.unique(array[~(valid | ignored)])
        raise ValueError(f"Internal mask contains invalid IDs: {invalid.tolist()}")
    result = np.zeros(array.shape, dtype=np.uint8)
    result[valid] = _INTERNAL_TO_OFFICIAL[array[valid].astype(np.int64, copy=False)]
    return result
'''

# ============================================================================
# SOURCE: aic_dual_m2f.data.dataset
# ============================================================================
_SOURCES['aic_dual_m2f.data.dataset'] = r'''from __future__ import annotations
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import ColorJitter,InterpolationMode
from torchvision.transforms import functional as TF
from .constants import map_official_to_internal

def read_names(path):
    names=[s.strip() for s in Path(path).read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    if not names or len(set(names))!=len(names) or any(Path(n).name!=n or not n.endswith('.png') for n in names):
        raise ValueError(f'Invalid data list: {path}')
    return names

def build_records(data):
    train,val,hard_list=[read_names(data[k]) for k in ['train_list','val_list','hard_list']]
    if set(train)&set(val) or set(hard_list)&set(val): raise ValueError('Train/validation overlap')
    hard=[n for n in hard_list if n in set(train)]
    actual=(len(train),len(hard),len(val))
    expected=tuple(data[k] for k in ['original_count','hard_count','val_count'])
    if actual!=expected: raise ValueError(f'Data counts changed: {actual}, expected {expected}')
    mode=data.get('split_mode','holdout')
    if mode=='full':
        train=sorted(set(train)|set(val))
        val=[]
    elif mode!='holdout':raise ValueError('Unknown split mode')
    images,masks,extra=[Path(data[k]) for k in ['images_dir','masks_dir','hard_images_dir']]
    tr=[(str(images/n),str(masks/n),'original') for n in train]+[(str(extra/n),str(masks/n),'trainadd') for n in hard]
    va=[(str(images/n),str(masks/n),'original') for n in val]
    for image,mask,_ in tr+va:
        if not Path(image).is_file() or not Path(mask).is_file(): raise FileNotFoundError(f'Missing pair: {image}, {mask}')
    return tr,va

def diagnostic_subset(records,limit,seed):
    """Select diagnostic records inside an existing split; never repartition data."""
    if limit is None: return records
    limit=int(limit)
    if not 1<=limit<=len(records): raise ValueError('Diagnostic subset must be nonempty and bounded')
    rng=random.Random(seed)
    groups={s:[r for r in records if r[2]==s] for s in sorted({r[2] for r in records})}
    selected=[]; remaining=limit
    for i,(source,group) in enumerate(groups.items()):
        count=remaining if i==len(groups)-1 else round(limit*len(group)/len(records))
        selected.extend(rng.sample(group,count));remaining-=count
    return selected

class LightAugmentation:
    def __init__(self,config,size):
        self.c=config;self.size=size
        self.color=ColorJitter(**config['color_jitter'])

    def __call__(self,image,labels):
        c,s=self.c,self.size
        if random.random()<c['horizontal_flip_probability']: image,labels=TF.hflip(image),labels.flip(-1)
        if random.random()<c['vertical_flip_probability']: image,labels=TF.vflip(image),labels.flip(-2)
        if random.random()<c['rotation_probability']:
            k=random.randrange(4);image,labels=torch.rot90(image,k,(-2,-1)),torch.rot90(labels,k,(-2,-1))
        image=self.color(image)
        if random.random()<c['rare_crop_probability']:
            present=[class_id for class_id in c['rare_crop_classes_official'] if (labels==class_id).any()]
            if present:
                side=min(int(c['rare_crop_side']),s)
                pixels=(labels==random.choice(present)).nonzero()
                y,x=pixels[random.randrange(len(pixels))].tolist()
                top=min(max(y-random.randint(side//4,3*side//4),0),s-side)
                left=min(max(x-random.randint(side//4,3*side//4),0),s-side)
                image=TF.resize(image[:,top:top+side,left:left+side],[s,s],InterpolationMode.BILINEAR,antialias=True)
                labels=F.interpolate(labels[None,None,top:top+side,left:left+side].float(),size=(s,s),mode='nearest')[0,0].long()
        side=max(1,round(s*random.uniform(*c['scale_range'])))
        image=TF.resize(image,[side,side],InterpolationMode.BILINEAR,antialias=True)
        labels=F.interpolate(labels[None,None].float(),size=(side,side),mode='nearest')[0,0].long()
        if side>=s:
            top,left=random.randint(0,side-s),random.randint(0,side-s)
            image,labels=image[:,top:top+s,left:left+s],labels[top:top+s,left:left+s]
        else:
            top,left=random.randint(0,s-side),random.randint(0,s-side)
            bottom,right=s-side-top,s-side-left
            image=TF.pad(image,[left,top,right,bottom],fill=.5)
            labels=F.pad(labels,[left,right,top,bottom],value=0)
        return image,labels

class AICDataset(Dataset):
    def __init__(self,records,*,image_size=1024,augmentation=None):
        self.records=records;self.size=image_size
        self.augment=LightAugmentation(augmentation,image_size) if augmentation and augmentation['enabled'] else None
    def __len__(self): return len(self.records)
    def __getitem__(self,index):
        image_path,mask_path,source=self.records[index]
        with Image.open(image_path) as f: rgb=np.asarray(f.convert('RGB'),dtype=np.uint8).copy()
        with Image.open(mask_path) as f: mask=np.asarray(f).copy()
        if rgb.shape!=(self.size,self.size,3) or mask.shape!=(self.size,self.size):
            raise ValueError(f'Unexpected image/mask dimensions: {image_path}')
        if np.any((mask<0)|(mask>8)): raise ValueError(f'Invalid official mask IDs: {mask_path}')
        image=torch.from_numpy(rgb).permute(2,0,1).float().div_(255.)
        labels=torch.from_numpy(mask.astype(np.int64))
        if self.augment: image,labels=self.augment(image,labels)
        semantic=torch.from_numpy(map_official_to_internal(labels.numpy()).copy()).long()
        return {'image':image.contiguous(),'semantic':semantic,'source':source,'filename':Path(image_path).name}

def targets_from_semantic(semantic):
    targets=[]
    for mask in semantic:
        valid=mask!=255
        labels=torch.unique(mask[valid])
        if ((labels<0)|(labels>=8)).any(): raise ValueError('Invalid internal class IDs')
        targets.append({'labels':labels,'masks':(mask[None]==labels[:,None,None])&valid[None],
                        'valid_mask':valid,'skip_supervision':not bool(valid.any())})
    return targets
'''

# ============================================================================
# SOURCE: aic_dual_m2f.engine
# ============================================================================
_SOURCES['aic_dual_m2f.engine'] = r''''''
_PACKAGES.add('aic_dual_m2f.engine')

# ============================================================================
# SOURCE: aic_dual_m2f.engine.checkpoint
# ============================================================================
_SOURCES['aic_dual_m2f.engine.checkpoint'] = r'''from __future__ import annotations
from pathlib import Path
import hashlib,json,os,random
import numpy as np
import torch

FROZEN_PREFIXES=('dino_adapter.backbone.','yolo_backbone.')

def frozen_weight_keys(config):
    return ('dino_weights',) if config['model'].get('encoder')=='dino' else ('dino_weights','yolo_weights')

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

def run_signature(config):
    semantic=json.loads(json.dumps(config))
    for key in ['output_dir','num_workers','log_every_steps']:semantic['training'].pop(key,None)
    files={key:sha256(config['data'][key]) for key in ['train_list','val_list','hard_list']}
    files.update({key:sha256(config['model'][key]) for key in frozen_weight_keys(config)})
    return {'config':semantic,'file_sha256':files}

def downstream_state(model):
    return {k:v.detach().cpu() for k,v in model.state_dict().items() if not k.startswith(FROZEN_PREFIXES)}

def load_downstream(model,state):
    expected={k for k in model.state_dict() if not k.startswith(FROZEN_PREFIXES)}
    if expected!=set(state):raise ValueError(f'Checkpoint structure mismatch: missing={sorted(expected-set(state))[:8]}, extra={sorted(set(state)-expected)[:8]}')
    result=model.load_state_dict(state,strict=False)
    if result.unexpected_keys or any(not k.startswith(FROZEN_PREFIXES) for k in result.missing_keys):
        raise RuntimeError('Downstream checkpoint load failed')

def warm_start_from_checkpoint(path,model,*,target_signature):
    """Reuse every existing downstream tensor while introducing only depth-mixer weights.

    A changed architecture cannot safely inherit optimizer, scheduler, or RNG state.
    This intentionally creates a new run from a validated source checkpoint.
    """
    path=Path(path).resolve(strict=True)
    payload=torch.load(path,map_location='cpu',weights_only=False)
    if payload.get('format')!='aic_dual_m2f_v1':raise ValueError('Unsupported warm-start checkpoint')
    if payload['signature']['file_sha256']!=target_signature['file_sha256']:
        raise ValueError('Data lists or frozen backbone weights differ from source run')
    source_config=payload['config'];target_config=target_signature['config']
    for key in ['data','loss','augmentation','validation','diagnostics']:
        if source_config[key]!=target_config[key]:raise ValueError(f'Warm-start {key} configuration changed')
    original_model=dict(source_config['model']);target_model=dict(target_config['model'])
    for model_config in (original_model,target_model):
        model_config.pop('interaction_indexes',None)
        model_config.pop('block_fusion_groups',None)
    if original_model!=target_model:
        raise ValueError('Warm-start permits only DINO block depth selection/fusion changes')
    source=payload['downstream'];target=downstream_state(model)
    new_keys=set(target)-set(source)
    if new_keys!={'dino_adapter.block_fusion.logits'} or set(source)-set(target):
        raise ValueError(f'Unexpected architecture difference: new={sorted(new_keys)}')
    if any(value.shape!=target[key].shape or value.dtype!=target[key].dtype for key,value in source.items()):
        raise ValueError('Existing downstream tensor shape or dtype changed')
    result=model.load_state_dict(source,strict=False)
    expected_missing={*new_keys,*[key for key in model.state_dict() if key.startswith(FROZEN_PREFIXES)]}
    actual_missing=set(result.missing_keys)
    # PyTorch does not report some missing BatchNorm tracking buffers when loading
    # an older compatible state, even though they appear in model.state_dict().
    if result.unexpected_keys or actual_missing-expected_missing or not new_keys<=actual_missing:
        raise RuntimeError(f'Warm-start load mismatch: extra_missing={sorted(actual_missing-expected_missing)[:12]}, '
                           f'unreported_missing={sorted(expected_missing-actual_missing)[:12]}, '
                           f'unexpected={result.unexpected_keys[:12]}')
    return {'source_checkpoint':str(path),'source_checkpoint_sha256':sha256(path),
            'source_epoch':int(payload['epoch']),'source_best_miou':float(payload['best_miou']),
            'copied_tensors':len(source),'new_tensors':sorted(new_keys),
            'optimizer_state':'reinitialized','scheduler_state':'reinitialized'}

def capture_rng():
    return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),
            'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}

def restore_rng(state):
    random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch'])
    if state['cuda'] is not None:torch.cuda.set_rng_state_all(state['cuda'])

def atomic_save(payload,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    torch.save(payload,temporary)
    with temporary.open('rb') as handle:os.fsync(handle.fileno())
    os.replace(temporary,path)

def save_checkpoint(path,model,*,config,signature,epoch,global_step,best_miou,best_epoch,bad_epochs,
                    optimizer=None,scheduler=None,metrics_row=None):
    payload={'format':'aic_dual_m2f_v1','downstream':downstream_state(model),'config':config,'signature':signature,
             'epoch':epoch,'global_step':global_step,'best_miou':best_miou,'best_epoch':best_epoch,'bad_epochs':bad_epochs,
             'metrics_row':metrics_row}
    if optimizer is not None:
        payload.update(optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),rng=capture_rng())
    atomic_save(payload,path)

def restore_checkpoint(path,model,*,signature,optimizer=None,scheduler=None):
    payload=torch.load(path,map_location='cpu',weights_only=False)
    if payload.get('format')!='aic_dual_m2f_v1':raise ValueError('Unsupported checkpoint format')
    if payload['signature']!=signature:raise ValueError('Config, split lists or pretrained weights changed; start a new experiment')
    load_downstream(model,payload['downstream'])
    if optimizer is not None:
        if 'optimizer' not in payload:raise ValueError('Use last.pth to resume training; best.pth is evaluation-only')
        optimizer.load_state_dict(payload['optimizer']);scheduler.load_state_dict(payload['scheduler'])
        if payload['global_step']!=scheduler.step_count:raise ValueError('Scheduler step mismatch')
        restore_rng(payload['rng'])
    return payload
'''

# ============================================================================
# SOURCE: aic_dual_m2f.engine.loop
# ============================================================================
_SOURCES['aic_dual_m2f.engine.loop'] = r'''from __future__ import annotations
from collections import Counter
import math,time,json
import torch
from torch.utils.data import DataLoader
from ..data.dataset import targets_from_semantic
from ..metrics.confusion import ConfusionMatrix8
from ..models.postprocess import semantic_scores
from ..runtime import seed_worker

def make_loader(dataset,*,batch_size,workers,seed,shuffle):
    return DataLoader(dataset,batch_size=batch_size,shuffle=shuffle,drop_last=False,num_workers=workers,
        pin_memory=torch.cuda.is_available(),persistent_workers=False,worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(seed))

def accumulation_window_samples(index,batch_size,accumulation_steps,total_samples):
    start=(index//accumulation_steps)*accumulation_steps*batch_size
    return min(start+accumulation_steps*batch_size,total_samples)-start

def run_epoch(model,loader,criterion,device,*,config,epoch,optimizer=None,scheduler=None,global_step=0):
    training=optimizer is not None
    model.train(training);model.assert_frozen()
    t=config['training'];v=config['validation']
    accumulation=t['target_effective_batch']//t['physical_batch_size'] if training else 1
    bf16=bool(t['bf16'] and device.type=='cuda')
    if bf16 and not torch.cuda.is_bf16_supported():raise RuntimeError('BF16 unsupported on this GPU')
    if training:optimizer.zero_grad(set_to_none=True)
    totals=Counter();source_counts=Counter();source_totals=Counter();count=0;gradient_norm=None
    cm=ConfusionMatrix8() if not training else None
    started=time.perf_counter()
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
    for index,batch in enumerate(loader):
        images=batch['image'].to(device,non_blocking=True)
        semantic=batch['semantic'].to(device,non_blocking=True)
        targets=targets_from_semantic(semantic)
        sources=list(batch['source']);n=len(sources)
        generator=None if training else torch.Generator(device=device).manual_seed(int(v['loss_seed'])+index)
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=bf16):outputs=model(images)
            # Hungarian costs and sampled losses are evaluated in float32.
            with torch.autocast(device_type=device.type,enabled=False):
                losses=criterion(outputs,targets,sources,training=training,generator=generator)
            loss=losses['loss_total']
            if not torch.isfinite(loss):raise FloatingPointError(f'Non-finite loss at epoch {epoch}, batch {index}')
            if training:
                window=accumulation_window_samples(index,loader.batch_size,accumulation,len(loader.dataset))
                (loss*n/window).backward()
                if (index+1)%accumulation==0 or index+1==len(loader):
                    gradient_norm=float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                        t['gradient_clip_norm'],error_if_nonfinite=True))
                    optimizer.step();scheduler.step();optimizer.zero_grad(set_to_none=True);global_step+=1
            else:
                scores=semantic_scores(outputs['pred_logits'],outputs['pred_masks'],output_size=tuple(semantic.shape[-2:]),query_chunk=v['query_chunk'])
                predictions=scores.argmax(1).cpu().numpy()
                truths=semantic.cpu().numpy()
                for truth,prediction in zip(truths,predictions):cm.update(truth,prediction)
                del scores
        for key in ['loss_total','loss_ce','loss_mask','loss_dice','loss_aux']:totals[key]+=float(losses[key].detach())*n
        for source,raw_loss in zip(sources,losses['per_image_total'].cpu().tolist()):
            source_counts[source]+=1;source_totals[source]+=raw_loss
        count+=n
        if training and ((index+1)%accumulation==0 or index+1==len(loader)) and global_step%t['log_every_steps']==0:
            print(json.dumps({'event':'train_step','epoch':epoch,'step':global_step,'samples':count,
                'loss':totals['loss_total']/count,'lr':scheduler.get_last_lr()[0],
                'gradient_norm':gradient_norm,'seconds':round(time.perf_counter()-started,2)}),flush=True)
        del outputs,losses,loss,targets,images,semantic
    model.assert_frozen()
    if count!=len(loader.dataset):raise RuntimeError('Epoch did not visit each configured record exactly once')
    result={k:value/count for k,value in totals.items()}
    result.update(samples=count,seconds=time.perf_counter()-started,global_step=global_step,
        source_counts=dict(source_counts),source_raw_loss={s:source_totals[s]/n for s,n in source_counts.items()},
        peak_memory_gib=torch.cuda.max_memory_allocated(device)/2**30 if device.type=='cuda' else 0.)
    if cm is not None:
        partial=config.get('diagnostics',{}).get('val_limit') is not None
        result.update(cm.compute(require_all_classes=not partial));result['confusion']=cm.matrix.tolist()
    return result
'''

# ============================================================================
# SOURCE: aic_dual_m2f.engine.optim
# ============================================================================
_SOURCES['aic_dual_m2f.engine.optim'] = r'''from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn


_NORM_TYPES = (
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
    nn.SyncBatchNorm,
    nn.GroupNorm,
    nn.LayerNorm,
    nn.InstanceNorm1d,
    nn.InstanceNorm2d,
    nn.InstanceNorm3d,
)


def formal_optimizer_steps_per_epoch(
    *, sample_count: int, physical_batch_size: int, accumulation_steps: int
) -> int:
    """Compute the formal schedule length independently of diagnostic subsets."""
    if sample_count <= 0 or physical_batch_size <= 0 or accumulation_steps <= 0:
        raise ValueError("Sample, batch, and accumulation counts must be positive")
    microbatches = math.ceil(sample_count / physical_batch_size)
    return math.ceil(microbatches / accumulation_steps)


def build_adamw(
    model: nn.Module,
    *,
    learning_rate: float,
    weight_decay: float,
    betas: tuple[float, float] = (0.9, 0.999),
) -> torch.optim.AdamW:
    """Build exhaustive, disjoint decay/no-decay groups for trainable parameters."""
    owners = dict(model.named_modules())
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    seen: set[int] = set()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if id(parameter) in seen:
            raise ValueError(f"Trainable parameter is shared or duplicated: {name}")
        seen.add(id(parameter))
        module_name, _, local_name = name.rpartition(".")
        owner = owners[module_name] if module_name else model
        lowered = name.lower()
        zero_decay = (
            local_name == "bias"
            or parameter.ndim <= 1
            or isinstance(owner, _NORM_TYPES)
            or isinstance(owner, nn.Embedding)
            or any(token in lowered for token in ("embedding", "embed", "query", "level_encoding"))
        )
        (no_decay if zero_decay else decay).append(parameter)
    expected = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    if seen != expected:
        raise RuntimeError("Optimizer grouping did not cover every trainable parameter exactly once")
    if not seen:
        raise ValueError("Model has no trainable parameters")
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": float(weight_decay), "group_name": "decay"})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0, "group_name": "no_decay"})
    return torch.optim.AdamW(groups, lr=float(learning_rate), betas=betas)


class PolynomialWarmupScheduler:
    """Optimizer-step scheduler with linear warmup and polynomial decay."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        total_steps: int,
        warmup_steps: int,
        warmup_start_factor: float,
        power: float,
        min_learning_rate: float,
    ) -> None:
        if total_steps <= 0 or not 0 <= warmup_steps < total_steps:
            raise ValueError("Require total_steps > warmup_steps >= 0")
        if not 0.0 < warmup_start_factor <= 1.0:
            raise ValueError("warmup_start_factor must be in (0, 1]")
        self.optimizer = optimizer
        self.total_steps = int(total_steps)
        self.warmup_steps = int(warmup_steps)
        self.warmup_start_factor = float(warmup_start_factor)
        self.power = float(power)
        self.min_learning_rate = float(min_learning_rate)
        self.base_lrs = [float(group["lr"]) for group in optimizer.param_groups]
        self.step_count = 0
        self._apply()

    def _lr(self, base_lr: float) -> float:
        if self.warmup_steps and self.step_count < self.warmup_steps:
            fraction = self.step_count / self.warmup_steps
            factor = self.warmup_start_factor + (1.0 - self.warmup_start_factor) * fraction
            return base_lr * factor
        if self.step_count == self.warmup_steps:
            return max(self.min_learning_rate, base_lr)
        progress = min(
            1.0,
            (self.step_count - self.warmup_steps) / (self.total_steps - self.warmup_steps),
        )
        return max(self.min_learning_rate, base_lr * math.pow(1.0 - progress, self.power))

    def _apply(self) -> None:
        for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs, strict=True):
            group["lr"] = self._lr(base_lr)

    def step(self) -> None:
        self.step_count += 1
        self._apply()

    def get_last_lr(self) -> list[float]:
        return [float(group["lr"]) for group in self.optimizer.param_groups]

    def set_step_count(self, step_count: int) -> None:
        requested = int(step_count)
        if not 0 <= requested <= self.total_steps:
            raise ValueError(
                f"Scheduler step_count must be in [0, {self.total_steps}], got {requested}"
            )
        self.step_count = requested
        self._apply()

    def state_dict(self) -> dict[str, object]:
        return {
            "total_steps": self.total_steps,
            "warmup_steps": self.warmup_steps,
            "warmup_start_factor": self.warmup_start_factor,
            "power": self.power,
            "min_learning_rate": self.min_learning_rate,
            "base_lrs": self.base_lrs,
            "step_count": self.step_count,
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        structural = ("total_steps", "warmup_steps", "warmup_start_factor", "power", "min_learning_rate")
        for key in structural:
            if state[key] != getattr(self, key):
                raise ValueError(f"Scheduler mismatch for {key}")
        loaded_base_lrs = [float(value) for value in state["base_lrs"]]
        if loaded_base_lrs != self.base_lrs:
            raise ValueError("Scheduler base learning rates do not match")
        self.step_count = int(state["step_count"])
        self._apply()


@dataclass(frozen=True)
class AccumulationController:
    accumulation_steps: int
    total_microbatches: int

    def __post_init__(self) -> None:
        if self.accumulation_steps <= 0 or self.total_microbatches <= 0:
            raise ValueError("Accumulation and microbatch counts must be positive")

    def _window_bounds(self, microbatch_index: int) -> tuple[int, int]:
        if not 0 <= microbatch_index < self.total_microbatches:
            raise IndexError("microbatch_index is outside the epoch")
        start = (microbatch_index // self.accumulation_steps) * self.accumulation_steps
        end = min(start + self.accumulation_steps, self.total_microbatches)
        return start, end

    def window_size(self, microbatch_index: int) -> int:
        start, end = self._window_bounds(microbatch_index)
        return end - start

    def should_step(self, microbatch_index: int) -> bool:
        _, end = self._window_bounds(microbatch_index)
        return microbatch_index + 1 == end

    def scale_loss(self, loss: Tensor, microbatch_index: int) -> Tensor:
        return loss / self.window_size(microbatch_index)
'''

# ============================================================================
# SOURCE: aic_dual_m2f.losses
# ============================================================================
_SOURCES['aic_dual_m2f.losses'] = r''''''
_PACKAGES.add('aic_dual_m2f.losses')

# ============================================================================
# SOURCE: aic_dual_m2f.losses.criterion
# ============================================================================
_SOURCES['aic_dual_m2f.losses.criterion'] = r'''from __future__ import annotations
import torch
import torch.nn.functional as F
from torch import nn
from .point_sampling import point_sample,sample_valid_point_coords

class SourceWeightedSetCriterion(nn.Module):
    """Per-image Mask2Former loss with a fixed expected source normalizer.

    All main and auxiliary components are weighted before batch reduction.
    This preserves trainadd's 0.5 factor even for homogeneous or B=1 batches.
    """
    def __init__(self,*,num_classes,matcher,class_weight,mask_weight,dice_weight,no_object_weight,
                 num_points,oversample_ratio,importance_sample_ratio,semantic_class_weights,
                 hard_source_weight=.5,expected_source_weight=1.):
        super().__init__()
        self.num_classes=num_classes;self.matcher=matcher
        self.coefficients={'loss_ce':class_weight,'loss_mask':mask_weight,'loss_dice':dice_weight}
        self.num_points=num_points;self.oversample_ratio=oversample_ratio
        self.importance_sample_ratio=importance_sample_ratio
        self.hard_source_weight=float(hard_source_weight);self.expected_source_weight=float(expected_source_weight)
        weights=torch.tensor([*semantic_class_weights,no_object_weight],dtype=torch.float32)
        if len(weights)!=num_classes+1 or not torch.isfinite(weights).all() or (weights<=0).any():
            raise ValueError('Invalid class weights')
        if not 0<self.hard_source_weight or not 0<self.expected_source_weight: raise ValueError('Invalid source weights')
        self.register_buffer('empty_weight',weights)

    def _single_layer(self,outputs,targets,*,generator=None):
        logits,masks=outputs['pred_logits'],outputs['pred_masks']
        assignments=self.matcher(outputs,targets,generator=generator)
        parts={k:[] for k in self.coefficients}
        for b,(source_idx,target_idx) in enumerate(assignments):
            zero=logits[b].sum()*0.+masks[b].sum()*0.
            ce,mask_loss,dice=zero,zero,zero
            target=targets[b]
            if not target['skip_supervision']:
                query_targets=torch.full((logits.shape[1],),self.num_classes,dtype=torch.long,device=logits.device)
                query_targets[source_idx]=target['labels'][target_idx]
                ce=F.cross_entropy(logits[b].float(),query_targets,weight=self.empty_weight.float())
                if source_idx.numel():
                    selected=masks[b,source_idx].float()
                    sample=sample_valid_point_coords(selected,target['valid_mask'],num_points=self.num_points,
                        oversample_ratio=self.oversample_ratio,importance_sample_ratio=self.importance_sample_ratio,generator=generator)
                    if sample.flat_indices.numel():
                        pred=point_sample(selected,sample.coords).float()
                        truth=target['masks'].float().flatten(1)[target_idx][:,sample.flat_indices]
                        mask_loss=F.binary_cross_entropy_with_logits(pred,truth)
                        prob=pred.sigmoid()
                        dice=(1.-(2.*(prob*truth).sum(-1)+1.)/(prob.sum(-1)+truth.sum(-1)+1.)).mean()
            for name,value in zip(parts,(ce,mask_loss,dice)):parts[name].append(value)
        return {k:torch.stack(v) for k,v in parts.items()}

    def forward(self,outputs,targets,sources=None,*,training=True,generator=None):
        if len(targets)!=outputs['pred_logits'].shape[0] or not targets: raise ValueError('Invalid target batch')
        main=self._single_layer(outputs,targets,generator=generator)
        per_image=sum(self.coefficients[k]*v for k,v in main.items())
        aux=torch.zeros_like(per_image)
        for output in outputs.get('aux_outputs',[]):
            values=self._single_layer(output,targets,generator=generator)
            aux=aux+sum(self.coefficients[k]*v for k,v in values.items())
        per_image=per_image+aux
        if sources is None:sources=['original']*len(targets)
        if len(sources)!=len(targets) or any(s not in ('original','trainadd') for s in sources):
            raise ValueError('Invalid source tags')
        if training:
            weights=per_image.new_tensor([self.hard_source_weight if s=='trainadd' else 1. for s in sources])
            total=(per_image*weights).mean()/self.expected_source_weight
        else: total=per_image.mean()
        return {'loss_total':total,**{k:v.mean() for k,v in main.items()},'loss_aux':aux.mean(),
                'per_image_total':per_image.detach()}
'''

# ============================================================================
# SOURCE: aic_dual_m2f.losses.matcher
# ============================================================================
_SOURCES['aic_dual_m2f.losses.matcher'] = r'''from __future__ import annotations

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import Tensor, nn

from .point_sampling import point_sample, sample_valid_point_coords


def _pairwise_sigmoid_bce_cost(inputs: Tensor, targets: Tensor) -> Tensor:
    point_count = max(inputs.shape[1], 1)
    positive = F.binary_cross_entropy_with_logits(inputs, torch.ones_like(inputs), reduction="none")
    negative = F.binary_cross_entropy_with_logits(inputs, torch.zeros_like(inputs), reduction="none")
    return (positive @ targets.t() + negative @ (1.0 - targets).t()) / point_count


def _pairwise_dice_cost(inputs: Tensor, targets: Tensor) -> Tensor:
    probabilities = inputs.sigmoid()
    numerator = 2.0 * (probabilities @ targets.t())
    denominator = probabilities.sum(-1, keepdim=True) + targets.sum(-1).unsqueeze(0)
    return 1.0 - (numerator + 1.0) / (denominator + 1.0)


class HungarianMatcher(nn.Module):
    def __init__(
        self,
        *,
        class_cost: float,
        mask_cost: float,
        dice_cost: float,
        num_points: int,
        oversample_ratio: float,
        importance_sample_ratio: float,
    ) -> None:
        super().__init__()
        if class_cost == mask_cost == dice_cost == 0:
            raise ValueError("At least one matcher cost must be non-zero")
        self.class_cost = float(class_cost)
        self.mask_cost = float(mask_cost)
        self.dice_cost = float(dice_cost)
        self.num_points = int(num_points)
        self.oversample_ratio = float(oversample_ratio)
        self.importance_sample_ratio = float(importance_sample_ratio)

    @torch.no_grad()
    def forward(
        self,
        outputs: dict[str, object],
        targets: list[dict[str, object]],
        *,
        generator: torch.Generator | None = None,
    ) -> list[tuple[Tensor, Tensor]]:
        logits = outputs["pred_logits"]
        masks = outputs["pred_masks"]
        if not isinstance(logits, Tensor) or not isinstance(masks, Tensor):
            raise TypeError("Matcher outputs must contain tensor pred_logits and pred_masks")
        if logits.shape[0] != len(targets):
            raise ValueError("Target batch length does not match outputs")
        probabilities = logits.float().softmax(-1)
        assignments: list[tuple[Tensor, Tensor]] = []
        for batch_index, target in enumerate(targets):
            labels = target["labels"]
            target_masks = target["masks"]
            valid_mask = target["valid_mask"]
            if not isinstance(labels, Tensor) or not isinstance(target_masks, Tensor) or not isinstance(valid_mask, Tensor):
                raise TypeError("Target labels, masks, and valid_mask must be tensors")
            if bool(target.get("skip_supervision", False)) or labels.numel() == 0:
                empty = torch.empty(0, dtype=torch.int64, device=logits.device)
                assignments.append((empty, empty.clone()))
                continue

            sample = sample_valid_point_coords(
                masks[batch_index],
                valid_mask,
                num_points=self.num_points,
                oversample_ratio=self.oversample_ratio,
                importance_sample_ratio=self.importance_sample_ratio,
                generator=generator,
            )
            pred_points = point_sample(masks[batch_index].float(), sample.coords).float()
            target_points = target_masks.to(device=masks.device, dtype=torch.float32).flatten(1)[:, sample.flat_indices]
            class_cost = -probabilities[batch_index][:, labels.to(logits.device)]
            mask_cost = _pairwise_sigmoid_bce_cost(pred_points, target_points)
            dice_cost = _pairwise_dice_cost(pred_points, target_points)
            total_cost = (
                self.class_cost * class_cost
                + self.mask_cost * mask_cost
                + self.dice_cost * dice_cost
            )
            source, destination = linear_sum_assignment(total_cost.cpu().numpy())
            assignments.append(
                (
                    torch.as_tensor(source, dtype=torch.int64, device=logits.device),
                    torch.as_tensor(destination, dtype=torch.int64, device=logits.device),
                )
            )
        return assignments
'''

# ============================================================================
# SOURCE: aic_dual_m2f.losses.point_sampling
# ============================================================================
_SOURCES['aic_dual_m2f.losses.point_sampling'] = r'''from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor


@dataclass(frozen=True)
class ValidPointSample:
    coords: Tensor
    flat_indices: Tensor


def _indices_to_coords(indices: Tensor, height: int, width: int) -> Tensor:
    y = torch.div(indices, width, rounding_mode="floor")
    x = indices.remainder(width)
    return torch.stack(((x.float() + 0.5) / width, (y.float() + 0.5) / height), dim=-1)


def point_sample(mask_logits: Tensor, coords: Tensor) -> Tensor:
    """Bilinearly sample `[N,H,W]` logits at shared normalized `[P,2]` coordinates."""
    if mask_logits.ndim != 3:
        raise ValueError(f"Expected [N,H,W] logits, got {tuple(mask_logits.shape)}")
    if coords.ndim != 2 or coords.shape[-1] != 2:
        raise ValueError(f"Expected [P,2] coordinates, got {tuple(coords.shape)}")
    if coords.shape[0] == 0:
        return mask_logits.new_empty((mask_logits.shape[0], 0))
    grid = coords.to(device=mask_logits.device, dtype=mask_logits.dtype)
    grid = grid.mul(2.0).sub(1.0).view(1, 1, -1, 2).expand(mask_logits.shape[0], -1, -1, -1)
    sampled = F.grid_sample(
        mask_logits.unsqueeze(1),
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )
    return sampled[:, 0, 0, :]


def sample_valid_point_coords(
    prediction_logits: Tensor,
    valid_mask: Tensor,
    *,
    num_points: int,
    oversample_ratio: float,
    importance_sample_ratio: float,
    generator: torch.Generator | None = None,
) -> ValidPointSample:
    """Choose shared uncertainty-biased points strictly from valid original pixels."""
    if prediction_logits.ndim != 3:
        raise ValueError(f"Expected prediction logits [Q,H,W], got {tuple(prediction_logits.shape)}")
    if valid_mask.ndim != 2:
        raise ValueError(f"Expected valid mask [H,W], got {tuple(valid_mask.shape)}")
    if num_points <= 0 or oversample_ratio < 1.0:
        raise ValueError("num_points must be positive and oversample_ratio must be at least one")
    if not 0.0 <= importance_sample_ratio <= 1.0:
        raise ValueError("importance_sample_ratio must be in [0,1]")

    valid = valid_mask.to(device=prediction_logits.device, dtype=torch.bool)
    valid_indices = valid.flatten().nonzero(as_tuple=False).flatten()
    if valid_indices.numel() == 0:
        return ValidPointSample(
            coords=prediction_logits.new_empty((0, 2), dtype=torch.float32),
            flat_indices=valid_indices,
        )

    candidate_count = max(num_points, int(math.ceil(num_points * oversample_ratio)))
    candidate_choices = torch.randint(
        valid_indices.numel(),
        (candidate_count,),
        device=valid_indices.device,
        generator=generator,
    )
    candidate_indices = valid_indices[candidate_choices]
    height, width = valid.shape
    candidate_coords = _indices_to_coords(candidate_indices, height, width)
    with torch.no_grad():
        candidate_logits = point_sample(prediction_logits.detach().float(), candidate_coords)
        uncertainty = -candidate_logits.abs().mean(dim=0)

    importance_count = min(num_points, int(num_points * importance_sample_ratio))
    if importance_count:
        important_positions = uncertainty.topk(importance_count, sorted=False).indices
        selected_indices = candidate_indices[important_positions]
    else:
        selected_indices = valid_indices.new_empty((0,))
    random_count = num_points - importance_count
    if random_count:
        random_choices = torch.randint(
            valid_indices.numel(),
            (random_count,),
            device=valid_indices.device,
            generator=generator,
        )
        selected_indices = torch.cat((selected_indices, valid_indices[random_choices]))
    return ValidPointSample(
        coords=_indices_to_coords(selected_indices, height, width),
        flat_indices=selected_indices,
    )
'''

# ============================================================================
# SOURCE: aic_dual_m2f.metrics
# ============================================================================
_SOURCES['aic_dual_m2f.metrics'] = r''''''
_PACKAGES.add('aic_dual_m2f.metrics')

# ============================================================================
# SOURCE: aic_dual_m2f.metrics.confusion
# ============================================================================
_SOURCES['aic_dual_m2f.metrics.confusion'] = r'''from __future__ import annotations

import numpy as np

from aic_dual_m2f.data.constants import CLASS_NAMES, IGNORE_INTERNAL_ID, NUM_CLASSES


class ConfusionMatrix8:
    def __init__(self) -> None:
        self.matrix = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)

    def update(self, ground_truth: np.ndarray, prediction: np.ndarray) -> None:
        gt = np.asarray(ground_truth)
        pred = np.asarray(prediction)
        if gt.shape != pred.shape:
            raise ValueError(f"GT/prediction shape mismatch: {gt.shape} versus {pred.shape}")
        valid = gt != IGNORE_INTERNAL_ID
        valid_gt = gt[valid].astype(np.int64, copy=False)
        valid_pred = pred[valid].astype(np.int64, copy=False)
        if np.any((valid_gt < 0) | (valid_gt >= NUM_CLASSES)):
            raise ValueError("Ground truth contains an invalid scored class")
        if np.any((valid_pred < 0) | (valid_pred >= NUM_CLASSES)):
            raise ValueError("Prediction contains an invalid scored class")
        counts = np.bincount(
            valid_gt * NUM_CLASSES + valid_pred,
            minlength=NUM_CLASSES * NUM_CLASSES,
        ).reshape(NUM_CLASSES, NUM_CLASSES)
        self.matrix += counts.astype(np.int64, copy=False)

    def compute(self, *, require_all_classes: bool = True) -> dict[str, object]:
        matrix = self.matrix.astype(np.float64)
        true_positive = np.diag(matrix)
        predicted = matrix.sum(axis=0)
        ground_truth = matrix.sum(axis=1)
        union = matrix.sum(axis=1) + matrix.sum(axis=0) - true_positive
        if require_all_classes and np.any(union == 0):
            missing = [CLASS_NAMES[index] for index in np.flatnonzero(union == 0)]
            raise RuntimeError(f"Global validation has zero union for classes: {missing}")
        iou = np.divide(
            true_positive,
            union,
            out=np.full(NUM_CLASSES, np.nan, dtype=np.float64),
            where=union > 0,
        )
        precision = np.divide(
            true_positive,
            predicted,
            out=np.full(NUM_CLASSES, np.nan, dtype=np.float64),
            where=predicted > 0,
        )
        recall = np.divide(
            true_positive,
            ground_truth,
            out=np.full(NUM_CLASSES, np.nan, dtype=np.float64),
            where=ground_truth > 0,
        )
        total = matrix.sum()
        pixel_accuracy = float(true_positive.sum() / total) if total else float("nan")
        return {
            "per_class_iou": iou,
            "per_class_iou_by_name": {
                name: float(iou[index]) for index, name in enumerate(CLASS_NAMES)
            },
            "per_class_precision": precision,
            "per_class_precision_by_name": {
                name: float(precision[index]) for index, name in enumerate(CLASS_NAMES)
            },
            "per_class_recall": recall,
            "per_class_recall_by_name": {
                name: float(recall[index]) for index, name in enumerate(CLASS_NAMES)
            },
            "miou": float(iou.mean()) if require_all_classes else float(np.nanmean(iou)),
            "pixel_accuracy": pixel_accuracy,
            "scored_pixels": int(total),
        }
'''

# ============================================================================
# SOURCE: aic_dual_m2f.models
# ============================================================================
_SOURCES['aic_dual_m2f.models'] = r''''''
_PACKAGES.add('aic_dual_m2f.models')

# ============================================================================
# SOURCE: aic_dual_m2f.models.adapter
# ============================================================================
_SOURCES['aic_dual_m2f.models.adapter'] = r'''from __future__ import annotations

from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from dinov3.eval.segmentation.models.backbone.dinov3_adapter import (
    DINOv3_Adapter,
)

from .deformable_attention import patch_ms_deform_attn_modules
from .block_fusion import AdjacentBlockFusion


def _reference_points(spatial_shapes: list[tuple[int, int]], device: torch.device) -> Tensor:
    levels = []
    for height, width in spatial_shapes:
        ref_y, ref_x = torch.meshgrid(
            torch.linspace(0.5, height - 0.5, height, dtype=torch.float32, device=device),
            torch.linspace(0.5, width - 0.5, width, dtype=torch.float32, device=device),
            indexing="ij",
        )
        levels.append(
            torch.stack((ref_x.reshape(-1)[None] / width, ref_y.reshape(-1)[None] / height), dim=-1)
        )
    return torch.cat(levels, dim=1)[:, :, None]


def _deform_inputs(images: Tensor, patch_size: int):
    height, width = images.shape[-2:]
    spatial_shapes = torch.as_tensor(
        [(height // 8, width // 8), (height // 16, width // 16), (height // 32, width // 32)],
        dtype=torch.long,
        device=images.device,
    )
    starts = torch.cat((spatial_shapes.new_zeros((1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))
    first = [
        _reference_points([(height // patch_size, width // patch_size)], images.device),
        spatial_shapes,
        starts,
    ]
    patch_shapes = torch.as_tensor(
        [(height // patch_size, width // patch_size)], dtype=torch.long, device=images.device
    )
    patch_starts = torch.cat((patch_shapes.new_zeros((1,)), patch_shapes.prod(1).cumsum(0)[:-1]))
    second = [
        _reference_points(
            [(height // 8, width // 8), (height // 16, width // 16), (height // 32, width // 32)],
            images.device,
        ),
        patch_shapes,
        patch_starts,
    ]
    return first, second


def _sync_batchnorm_to_batchnorm(module: nn.Module) -> nn.Module:
    for name, child in list(module.named_children()):
        if isinstance(child, nn.SyncBatchNorm):
            replacement = nn.BatchNorm2d(
                child.num_features,
                eps=child.eps,
                momentum=child.momentum,
                affine=child.affine,
                track_running_stats=child.track_running_stats,
            )
            if child.affine:
                replacement.weight.data.copy_(child.weight.data)
                replacement.bias.data.copy_(child.bias.data)
            if child.track_running_stats:
                replacement.running_mean.data.copy_(child.running_mean.data)
                replacement.running_var.data.copy_(child.running_var.data)
                replacement.num_batches_tracked.data.copy_(child.num_batches_tracked.data)
            setattr(module, name, replacement)
        else:
            _sync_batchnorm_to_batchnorm(child)
    return module


class TrainableDINOv3Adapter(DINOv3_Adapter):
    """Hash-pinned official adapter with safe mode and differentiable attention."""

    def __init__(self, backbone: nn.Module, *, convert_sync_batchnorm: bool = True,
                 block_fusion_groups: list[list[int]] | None = None, **kwargs) -> None:
        super().__init__(backbone, **kwargs)
        self.block_fusion = (
            AdjacentBlockFusion(block_fusion_groups, list(self.interaction_indexes), depth=len(backbone.blocks))
            if block_fusion_groups is not None else None
        )
        self.deformable_modules_patched = patch_ms_deform_attn_modules(self)
        if convert_sync_batchnorm:
            _sync_batchnorm_to_batchnorm(self)
        self.backbone.requires_grad_(False)
        self.backbone.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, images: Tensor) -> dict[str, Tensor]:
        deform_inputs1, deform_inputs2 = _deform_inputs(images, self.patch_size)
        c1, c2, c3, c4 = self.spm(images)
        c2, c3, c4 = self._add_level_embed(c2, c3, c4)
        combined = torch.cat((c2, c3, c4), dim=1)

        patch_height = images.shape[2] // self.patch_size
        patch_width = images.shape[3] // self.patch_size
        batch = images.shape[0]
        autocast_context = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if images.is_cuda
            else nullcontext()
        )
        with autocast_context:
            with torch.no_grad():
                all_layers = self.backbone.get_intermediate_layers(
                    images,
                    n=self.block_fusion.indices if self.block_fusion is not None else self.interaction_indexes,
                    return_class_token=True,
                )
        if self.block_fusion is not None:
            all_layers = self.block_fusion(all_layers)
        if len(all_layers) != len(self.interactions):
            raise RuntimeError("Backbone intermediate layer count does not match adapter interactions")
        embed_dim = all_layers[0][0].shape[-1]

        outputs = []
        for index, interaction in enumerate(self.interactions):
            tokens, class_token = all_layers[index]
            _, combined, _ = interaction(
                tokens,
                combined,
                class_token,
                deform_inputs1,
                deform_inputs2,
                patch_height,
                patch_width,
                patch_height,
                patch_width,
            )
            outputs.append(
                tokens.transpose(1, 2)
                .reshape(batch, embed_dim, patch_height, patch_width)
                .contiguous()
            )

        c2_length, c3_length = c2.shape[1], c3.shape[1]
        c2 = combined[:, :c2_length]
        c3 = combined[:, c2_length : c2_length + c3_length]
        c4 = combined[:, c2_length + c3_length :]
        c2 = c2.transpose(1, 2).reshape(batch, embed_dim, patch_height * 2, patch_width * 2)
        c3 = c3.transpose(1, 2).reshape(batch, embed_dim, patch_height, patch_width)
        c4 = c4.transpose(1, 2).reshape(batch, embed_dim, patch_height // 2, patch_width // 2)
        c1 = self.up(c2) + c1

        if self.add_vit_feature:
            sizes = (
                (patch_height * 4, patch_width * 4),
                (patch_height * 2, patch_width * 2),
                (patch_height, patch_width),
                (patch_height // 2, patch_width // 2),
            )
            resized = [
                F.interpolate(feature, size=size, mode="bilinear", align_corners=False)
                for feature, size in zip(outputs, sizes, strict=True)
            ]
            c1, c2, c3, c4 = (
                c1 + resized[0],
                c2 + resized[1],
                c3 + resized[2],
                c4 + resized[3],
            )
        return {
            "1": self.norm1(c1),
            "2": self.norm2(c2),
            "3": self.norm3(c3),
            "4": self.norm4(c4),
        }
'''

# ============================================================================
# SOURCE: aic_dual_m2f.models.backbone
# ============================================================================
_SOURCES['aic_dual_m2f.models.backbone'] = r'''from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor, nn


class FrozenBackboneGuard(nn.Module):
    """Minimal composition that proves and enforces frozen-backbone semantics."""

    def __init__(self, backbone: nn.Module, head: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.backbone.requires_grad_(False)
        self.backbone.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, inputs: Tensor) -> Tensor:
        with torch.no_grad():
            features = self.backbone(inputs)
        return self.head(features)


def load_frozen_dinov3_vitl16(weights: Path) -> nn.Module:
    from dinov3.hub.backbones import dinov3_vitl16

    resolved = Path(weights).resolve(strict=True)
    backbone = dinov3_vitl16(pretrained=True, weights=str(resolved), check_hash=True)
    backbone.requires_grad_(False)
    backbone.eval()
    return backbone
'''

# ============================================================================
# SOURCE: aic_dual_m2f.models.block_fusion
# ============================================================================
_SOURCES['aic_dual_m2f.models.block_fusion'] = r'''from __future__ import annotations

import math
import torch
from torch import Tensor, nn


class AdjacentBlockFusion(nn.Module):
    """Reduce neighbouring frozen ViT outputs to four trainable depth mixtures."""

    def __init__(self, groups: list[list[int]], centers: list[int], depth: int = 24) -> None:
        super().__init__()
        if len(groups) != 4 or len(centers) != 4:
            raise ValueError('Four block groups and four anchor indices are required')
        if any(len(group) != 3 or sorted(set(group)) != group or center not in group
               for group, center in zip(groups, centers, strict=True)):
            raise ValueError('Each group must contain three ordered distinct blocks including its anchor')
        indices = sorted({i for group in groups for i in group})
        if any(i < 0 or i >= depth for i in indices):
            raise ValueError('Block index is outside the ViT depth')
        self.groups = tuple(tuple(group) for group in groups)
        self.indices = tuple(indices)
        self.positions = tuple(tuple(indices.index(i) for i in group) for group in groups)
        # Preserve most of each selected anchor at initialization while letting both neighbours learn.
        probabilities = [[.9 if i == center else .05 for i in group]
                         for group, center in zip(groups, centers, strict=True)]
        self.logits = nn.Parameter(torch.tensor([[math.log(p) for p in row] for row in probabilities]))

    def forward(self, features: tuple[tuple[Tensor, Tensor], ...]) -> tuple[tuple[Tensor, Tensor], ...]:
        if len(features) != len(self.indices):
            raise ValueError('Expected one output for every requested DINO block')
        results = []
        weights = self.logits.softmax(dim=-1)
        for stage, positions in enumerate(self.positions):
            patch = torch.stack([features[i][0] for i in positions], dim=0)
            cls = torch.stack([features[i][1] for i in positions], dim=0)
            weight = weights[stage]
            fused_patch = (patch * weight.to(patch.dtype).view(3, 1, 1, 1)).sum(dim=0)
            fused_cls = (cls * weight.to(cls.dtype).view(3, 1, 1)).sum(dim=0)
            results.append((fused_patch, fused_cls))
        return tuple(results)
'''

# ============================================================================
# SOURCE: aic_dual_m2f.models.deformable_attention
# ============================================================================
_SOURCES['aic_dual_m2f.models.deformable_attention'] = r'''from __future__ import annotations

import types

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def differentiable_ms_deform_attn_core(
    value: Tensor,
    value_spatial_shapes: Tensor,
    sampling_locations: Tensor,
    attention_weights: Tensor,
) -> Tensor:
    """Official PyTorch MSDeformAttn math without a custom backward barrier."""
    batch, _, num_heads, channels_per_head = value.shape
    _, query_length, _, num_levels, num_points, _ = sampling_locations.shape
    split_sizes = [int(height * width) for height, width in value_spatial_shapes.tolist()]
    value_list = value.split(split_sizes, dim=1)
    sampling_grids = sampling_locations.mul(2.0).sub(1.0)
    sampled_per_level = []
    for level, (height_tensor, width_tensor) in enumerate(value_spatial_shapes):
        height = int(height_tensor.item())
        width = int(width_tensor.item())
        level_value = (
            value_list[level]
            .flatten(2)
            .transpose(1, 2)
            .reshape(batch * num_heads, channels_per_head, height, width)
        )
        level_grid = sampling_grids[:, :, :, level].transpose(1, 2).flatten(0, 1)
        sampled_per_level.append(
            F.grid_sample(
                level_value,
                level_grid,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            )
        )
    weights = attention_weights.transpose(1, 2).reshape(
        batch * num_heads, 1, query_length, num_levels * num_points
    )
    output = (
        torch.stack(sampled_per_level, dim=-2).flatten(-2) * weights
    ).sum(-1).view(batch, num_heads * channels_per_head, query_length)
    return output.transpose(1, 2).contiguous()


def differentiable_ms_deform_forward(
    self: nn.Module,
    query: Tensor,
    reference_points: Tensor,
    input_flatten: Tensor,
    input_spatial_shapes: Tensor,
    input_level_start_index: Tensor,
    input_padding_mask: Tensor | None = None,
) -> Tensor:
    del input_level_start_index
    batch, input_length, _ = input_flatten.shape
    if int((input_spatial_shapes[:, 0] * input_spatial_shapes[:, 1]).sum()) != input_length:
        raise ValueError("Flattened input length does not match spatial shapes")
    value = self.value_proj(input_flatten)
    if input_padding_mask is not None:
        value = value.masked_fill(input_padding_mask[..., None], 0.0)
    value = value.view(
        batch,
        input_length,
        self.n_heads,
        int(self.ratio * self.d_model) // self.n_heads,
    )
    sampling_offsets = self.sampling_offsets(query).view(
        batch, query.shape[1], self.n_heads, self.n_levels, self.n_points, 2
    )
    attention_weights = self.attention_weights(query).view(
        batch, query.shape[1], self.n_heads, self.n_levels * self.n_points
    )
    attention_weights = attention_weights.softmax(-1).view(
        batch, query.shape[1], self.n_heads, self.n_levels, self.n_points
    )
    if reference_points.shape[-1] == 2:
        normalizer = torch.stack(
            (input_spatial_shapes[..., 1], input_spatial_shapes[..., 0]), dim=-1
        )
        sampling_locations = (
            reference_points[:, :, None, :, None, :]
            + sampling_offsets / normalizer[None, None, None, :, None, :]
        )
    elif reference_points.shape[-1] == 4:
        sampling_locations = (
            reference_points[:, :, None, :, None, :2]
            + sampling_offsets
            / self.n_points
            * reference_points[:, :, None, :, None, 2:]
            * 0.5
        )
    else:
        raise ValueError("reference_points must end in two coordinates or four box values")
    output = differentiable_ms_deform_attn_core(
        value,
        input_spatial_shapes,
        sampling_locations,
        attention_weights,
    )
    return self.output_proj(output)


def patch_ms_deform_attn_modules(root: nn.Module) -> int:
    from dinov3.eval.segmentation.models.utils.ms_deform_attn import MSDeformAttn

    patched = 0
    for module in root.modules():
        if isinstance(module, MSDeformAttn):
            module.forward = types.MethodType(differentiable_ms_deform_forward, module)
            patched += 1
    if patched == 0:
        raise RuntimeError("No MSDeformAttn modules were found to patch")
    return patched
'''

# ============================================================================
# SOURCE: aic_dual_m2f.models.fusion
# ============================================================================
_SOURCES['aic_dual_m2f.models.fusion'] = r'''from __future__ import annotations
import torch
from torch import nn

def projection(in_channels, out_channels, kernel=1):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel, padding=kernel//2, bias=False),
                         nn.GroupNorm(32, out_channels), nn.GELU())

class MultiScaleFusion(nn.Module):
    """DINO-only stride 4; independently fuse strides 8, 16 and 32."""
    def __init__(self, dino_channels=1024, yolo_channels=(512,512,512), channels=256):
        super().__init__()
        self.dino_projection = nn.ModuleDict({str(i):projection(dino_channels,channels) for i in range(1,5)})
        self.yolo_projection = nn.ModuleDict({str(i):projection(c,channels) for i,c in zip(range(2,5),yolo_channels)})
        self.mix = nn.ModuleDict({str(i):projection(2*channels,channels,3) for i in range(2,5)})

    def forward(self, dino, yolo):
        if set(dino) != {'1','2','3','4'} or set(yolo) != {'2','3','4'}:
            raise ValueError('Feature keys do not match the four-scale fusion contract')
        result = {'1':self.dino_projection['1'](dino['1'])}
        for key in ('2','3','4'):
            a,b=dino[key],yolo[key]
            if a.shape[0] != b.shape[0] or a.shape[-2:] != b.shape[-2:]:
                raise ValueError(f'Misaligned features at scale {key}: {a.shape} vs {b.shape}')
            result[key]=self.mix[key](torch.cat((self.dino_projection[key](a),self.yolo_projection[key](b)),dim=1))
        return result
'''

# ============================================================================
# SOURCE: aic_dual_m2f.models.mask2former
# ============================================================================
_SOURCES['aic_dual_m2f.models.mask2former'] = r'''from __future__ import annotations

from typing import Mapping

from torch import Tensor, nn

from dinov3.eval.segmentation.models.heads.mask2former_transformer_decoder import (
    MultiScaleMaskedTransformerDecoder,
)

from .pixel_decoder import CorrectedMSDeformAttnPixelDecoder


class TrainableMask2FormerHead(nn.Module):
    def __init__(
        self,
        *,
        input_channels: int,
        num_classes: int,
        hidden_dim: int,
        mask_dim: int,
        conv_dim: int,
        pixel_decoder_encoder_layers: int,
        pixel_decoder_attention_heads: int,
        pixel_decoder_ffn_dim: int,
        transformer_decoder_layers: int,
        transformer_decoder_attention_heads: int,
        transformer_decoder_ffn_dim: int,
        num_queries: int,
        dropout: float,
        common_stride: int,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.pixel_decoder = CorrectedMSDeformAttnPixelDecoder(
            input_channels=input_channels,
            conv_dim=conv_dim,
            mask_dim=mask_dim,
            encoder_layers=pixel_decoder_encoder_layers,
            attention_heads=pixel_decoder_attention_heads,
            ffn_dim=pixel_decoder_ffn_dim,
            dropout=dropout,
            common_stride=common_stride,
        )
        self.predictor = MultiScaleMaskedTransformerDecoder(
            in_channels=conv_dim,
            mask_classification=True,
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            num_queries=num_queries,
            nheads=transformer_decoder_attention_heads,
            dim_feedforward=transformer_decoder_ffn_dim,
            dec_layers=transformer_decoder_layers,
            pre_norm=False,
            mask_dim=mask_dim,
            enforce_input_project=conv_dim != hidden_dim,
        )

    def forward(self, features: Mapping[str, Tensor]) -> dict[str, object]:
        mask_features, _, multi_scale = self.pixel_decoder.forward_features(features)
        return self.predictor(multi_scale, mask_features, None)
'''

# ============================================================================
# SOURCE: aic_dual_m2f.models.model
# ============================================================================
_SOURCES['aic_dual_m2f.models.model'] = r'''from __future__ import annotations
import torch
from torch import nn
from .fusion import projection


class SingleEncoderMask2Former(nn.Module):
    """Frozen DINO, trainable spatial adapter, projections and full decoder."""

    def __init__(self, dino_adapter, decoder, channels=256):
        super().__init__()
        self.dino_adapter=dino_adapter
        self.projection=nn.ModuleDict({str(i):projection(dino_adapter.backbone.embed_dim,channels)
                                      for i in range(1,5)})
        self.decoder=decoder
        self.register_buffer('rgb_mean',torch.tensor([.485,.456,.406]).view(1,3,1,1))
        self.register_buffer('rgb_std',torch.tensor([.229,.224,.225]).view(1,3,1,1))
        self.feature_shapes={}

    def train(self,mode=True):
        super().train(mode)
        self.dino_adapter.backbone.eval()
        return self

    def forward(self,rgb):
        if rgb.ndim!=4 or rgb.shape[1]!=3 or any(s%32 for s in rgb.shape[-2:]):
            raise ValueError('Expected RGB [B,3,H,W] with H,W divisible by 32')
        features=self.dino_adapter((rgb-self.rgb_mean)/self.rgb_std)
        projected={key:self.projection[key](value) for key,value in features.items()}
        self.feature_shapes={name:{key:list(value.shape) for key,value in group.items()}
                             for name,group in [('dino',features),('projected',projected)]}
        return self.decoder(projected)

    def assert_frozen(self):
        backbone=self.dino_adapter.backbone
        if any(p.requires_grad or p.grad is not None for p in backbone.parameters()):
            raise RuntimeError('DINO backbone is not frozen')
        if any(m.training for m in backbone.modules()):
            raise RuntimeError('DINO backbone is in training mode')

class DualEncoderMask2Former(nn.Module):
    def __init__(self,dino_adapter,yolo_backbone,fusion,decoder):
        super().__init__()
        self.dino_adapter=dino_adapter
        self.yolo_backbone=yolo_backbone
        self.fusion=fusion
        self.decoder=decoder
        self.register_buffer('rgb_mean',torch.tensor([.485,.456,.406]).view(1,3,1,1))
        self.register_buffer('rgb_std',torch.tensor([.229,.224,.225]).view(1,3,1,1))
        self.feature_shapes={}

    def train(self,mode=True):
        super().train(mode)
        self.dino_adapter.backbone.eval()
        self.yolo_backbone.eval()
        return self

    def forward(self,rgb):
        if rgb.ndim!=4 or rgb.shape[1]!=3 or any(s%32 for s in rgb.shape[-2:]):
            raise ValueError('Expected RGB [B,3,H,W] with H,W divisible by 32')
        dino=self.dino_adapter((rgb-self.rgb_mean)/self.rgb_std)
        yolo=self.yolo_backbone(rgb)
        fused=self.fusion(dino,yolo)
        self.feature_shapes={name:{key:list(value.shape) for key,value in group.items()}
                             for name,group in [('dino',dino),('yolo',yolo),('fused',fused)]}
        return self.decoder(fused)

    def assert_frozen(self):
        for name,module in [('dino',self.dino_adapter.backbone),('yolo',self.yolo_backbone)]:
            if any(p.requires_grad or p.grad is not None for p in module.parameters()):
                raise RuntimeError(f'{name} backbone is not frozen')
            if any(m.training for m in module.modules()): raise RuntimeError(f'{name} backbone is in training mode')
'''

# ============================================================================
# SOURCE: aic_dual_m2f.models.pixel_decoder
# ============================================================================
_SOURCES['aic_dual_m2f.models.pixel_decoder'] = r'''from __future__ import annotations

from typing import Mapping

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from dinov3.eval.segmentation.models.heads.pixel_decoder import (
    MSDeformAttnTransformerEncoderOnly,
)
from dinov3.eval.segmentation.models.utils.position_encoding import PositionEmbeddingSine

from .deformable_attention import patch_ms_deform_attn_modules


class CorrectedMSDeformAttnPixelDecoder(nn.Module):
    """Three-level deformable encoder plus one stride-4 FPN fusion branch."""

    def __init__(
        self,
        *,
        input_channels: int,
        conv_dim: int,
        mask_dim: int,
        encoder_layers: int,
        attention_heads: int,
        ffn_dim: int,
        dropout: float,
        common_stride: int,
    ) -> None:
        super().__init__()
        if common_stride != 4:
            raise ValueError("Baseline v1 requires common_stride=4")
        self.in_features = ["1", "2", "3", "4"]
        self.feature_strides = [4, 8, 16, 32]
        self.transformer_in_features = ["2", "3", "4"]
        self.transformer_feature_strides = [8, 16, 32]
        self.transformer_num_feature_levels = 3
        self.maskformer_num_feature_levels = 3
        self.common_stride = common_stride

        self.input_convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(input_channels, conv_dim, kernel_size=1),
                    nn.GroupNorm(32, conv_dim),
                )
                for _ in range(self.transformer_num_feature_levels)
            ]
        )
        self.encoder = MSDeformAttnTransformerEncoderOnly(
            d_model=conv_dim,
            dropout=dropout,
            nhead=attention_heads,
            dim_feedforward=ffn_dim,
            num_encoder_layers=encoder_layers,
            num_feature_levels=self.transformer_num_feature_levels,
        )
        self.pe_layer = PositionEmbeddingSine(conv_dim // 2, normalize=True)
        self.lateral_stride4 = nn.Sequential(
            nn.Conv2d(input_channels, conv_dim, kernel_size=1),
            nn.GroupNorm(32, conv_dim),
        )
        self.output_stride4 = nn.Sequential(
            nn.Conv2d(conv_dim, conv_dim, kernel_size=3, padding=1),
            nn.GroupNorm(32, conv_dim),
            nn.ReLU(inplace=True),
        )
        self.mask_feature = nn.Conv2d(conv_dim, mask_dim, kernel_size=1)
        self._reset_parameters()
        self.deformable_modules_patched = patch_ms_deform_attn_modules(self.encoder)

    def _reset_parameters(self) -> None:
        for module in (*self.input_convs, self.lateral_stride4, self.output_stride4):
            for child in module.modules():
                if isinstance(child, nn.Conv2d):
                    nn.init.xavier_uniform_(child.weight)
                    if child.bias is not None:
                        nn.init.zeros_(child.bias)
        nn.init.xavier_uniform_(self.mask_feature.weight)
        if self.mask_feature.bias is not None:
            nn.init.zeros_(self.mask_feature.bias)

    def forward_features(
        self, features: Mapping[str, Tensor]
    ) -> tuple[Tensor, Tensor, list[Tensor]]:
        missing = [name for name in self.in_features if name not in features]
        if missing:
            raise KeyError(f"Missing adapter feature levels: {missing}")
        sources = []
        positions = []
        for index, name in enumerate(reversed(self.transformer_in_features)):
            feature = features[name].float()
            sources.append(self.input_convs[index](feature))
            positions.append(self.pe_layer(feature))
        encoded, spatial_shapes, level_start_index = self.encoder(sources, positions)
        split_sizes = []
        for level in range(self.transformer_num_feature_levels):
            if level + 1 < self.transformer_num_feature_levels:
                split_sizes.append(int((level_start_index[level + 1] - level_start_index[level]).item()))
            else:
                split_sizes.append(int(encoded.shape[1] - level_start_index[level].item()))
        chunks = torch.split(encoded, split_sizes, dim=1)
        batch = encoded.shape[0]
        multi_scale = [
            chunk.transpose(1, 2)
            .reshape(batch, -1, int(spatial_shapes[index, 0]), int(spatial_shapes[index, 1]))
            .contiguous()
            for index, chunk in enumerate(chunks)
        ]
        stride4 = self.lateral_stride4(features["1"].float())
        stride4 = stride4 + F.interpolate(
            multi_scale[-1], size=stride4.shape[-2:], mode="bilinear", align_corners=False
        )
        stride4 = self.output_stride4(stride4)
        return self.mask_feature(stride4), multi_scale[0], multi_scale
'''

# ============================================================================
# SOURCE: aic_dual_m2f.models.postprocess
# ============================================================================
_SOURCES['aic_dual_m2f.models.postprocess'] = r'''from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from aic_dual_m2f.data.constants import NUM_CLASSES


def semantic_scores(
    pred_logits: Tensor,
    pred_masks: Tensor,
    *,
    output_size: tuple[int, int],
    query_chunk: int | None = None,
) -> Tensor:
    if pred_logits.ndim != 3 or pred_logits.shape[-1] != NUM_CLASSES + 1:
        raise ValueError(f"Expected pred_logits [B,Q,9], got {tuple(pred_logits.shape)}")
    if pred_masks.ndim != 4 or pred_masks.shape[:2] != pred_logits.shape[:2]:
        raise ValueError(
            f"Expected pred_masks [B,Q,H,W] aligned with logits, got {tuple(pred_masks.shape)}"
        )
    query_count = pred_logits.shape[1]
    chunk_size = query_count if query_chunk is None else int(query_chunk)
    if chunk_size <= 0:
        raise ValueError("query_chunk must be positive")

    class_prob = pred_logits.float().softmax(dim=-1)[..., :NUM_CLASSES]
    scores = torch.zeros(
        (pred_logits.shape[0], NUM_CLASSES, *output_size),
        dtype=torch.float32,
        device=pred_masks.device,
    )
    for start in range(0, query_count, chunk_size):
        stop = min(start + chunk_size, query_count)
        resized_logits = F.interpolate(
            pred_masks[:, start:stop].float(),
            size=output_size,
            mode="bilinear",
            align_corners=False,
        )
        mask_prob = resized_logits.sigmoid()
        scores += torch.einsum("bqc,bqhw->bchw", class_prob[:, start:stop], mask_prob)
    return scores
'''

# ============================================================================
# SOURCE: aic_dual_m2f.predict
# ============================================================================
_SOURCES['aic_dual_m2f.predict'] = r'''from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from .config import load_config
from .runtime import build_model
from .engine.checkpoint import load_downstream,sha256,frozen_weight_keys
from .models.postprocess import semantic_scores
from .prediction_output import MaskOutput

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--images',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--require-epoch',type=int,help='Reject a checkpoint from any other epoch')
    args=parser.parse_args();config=load_config(args.config)
    if args.output.exists():raise FileExistsError(args.output)
    files=sorted(args.images.glob('*.png'))
    if not files:raise ValueError('Input folder has no PNG images')
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    if checkpoint.get('format')!='aic_dual_m2f_v1':raise ValueError('Unsupported checkpoint')
    if args.require_epoch is not None and checkpoint['epoch']!=args.require_epoch:
        raise ValueError(f"Expected epoch {args.require_epoch}; checkpoint is epoch {checkpoint['epoch']}")
    if checkpoint['config']['model']!=config['model']:raise ValueError('Model config differs from checkpoint')
    for key in frozen_weight_keys(config):
        if sha256(config['model'][key])!=checkpoint['signature']['file_sha256'][key]:raise ValueError('Pretrained weight checksum changed')
    torch.set_num_threads(4);model=build_model(config).cuda().eval();load_downstream(model,checkpoint['downstream'])
    print(f"Using checkpoint epoch {checkpoint['epoch']} for {len(files)} images",flush=True)
    with MaskOutput(args.output,[path.name for path in files]) as destination, torch.inference_mode():
        for index,path in enumerate(files):
            with Image.open(path) as f:rgb=np.array(f.convert('RGB'))
            if rgb.shape!=(1024,1024,3):raise ValueError(f'Expected 1024x1024: {path}')
            image=torch.from_numpy(rgb).permute(2,0,1).unsqueeze(0).float().cuda()/255.
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=config['training']['bf16']):outputs=model(image)
            scores=semantic_scores(outputs['pred_logits'],outputs['pred_masks'],output_size=(1024,1024),query_chunk=config['validation']['query_chunk'])
            official=(scores.argmax(1)[0]+1).byte().cpu().numpy()
            destination.write(path.name,official)
            if (index+1)%50==0:print(f'{index+1}/{len(files)}',flush=True)
    print(f'Saved {len(files)} official-ID masks to {args.output}')

if __name__=='__main__':main()
'''

# ============================================================================
# SOURCE: aic_dual_m2f.prediction_output
# ============================================================================
_SOURCES['aic_dual_m2f.prediction_output'] = r'''from __future__ import annotations

from io import BytesIO
import os
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image


class MaskOutput:
    """Write official-ID masks to a directory or an atomically completed ZIP."""

    def __init__(self,path,expected_names):
        self.path=Path(path)
        self.expected=set(expected_names)
        if not self.expected or len(self.expected)!=len(expected_names):
            raise ValueError('Expected unique image names')
        self.written=set()
        self.archive=None
        self.partial=self.path.with_name(self.path.name+'.part')

    def __enter__(self):
        if self.path.exists():raise FileExistsError(self.path)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        if self.path.suffix.lower()=='.zip':
            self.archive=zipfile.ZipFile(self.partial,'x',compression=zipfile.ZIP_DEFLATED)
        else:self.path.mkdir()
        return self

    def write(self,name,mask):
        if Path(name).name!=name or name not in self.expected or name in self.written:
            raise ValueError('Unexpected or duplicate mask name')
        if mask.dtype!=np.uint8 or mask.shape!=(1024,1024) or mask.min()<1 or mask.max()>8:
            raise ValueError('Masks must be 1024x1024 uint8 with official IDs 1..8')
        image=Image.fromarray(mask)
        if self.archive is not None:
            buffer=BytesIO();image.save(buffer,format='PNG')
            self.archive.writestr(name,buffer.getvalue())
        else:image.save(self.path/name)
        self.written.add(name)

    def __exit__(self,exc_type,exc_value,traceback):
        if self.archive is not None:self.archive.close()
        if exc_type is not None:return False
        if self.written!=self.expected:raise RuntimeError('Incomplete prediction output')
        if self.archive is not None:
            with zipfile.ZipFile(self.partial) as archive:
                if set(archive.namelist())!=self.expected or archive.testzip() is not None:
                    raise RuntimeError('ZIP integrity verification failed')
            if self.path.exists():raise FileExistsError(self.path)
            os.replace(self.partial,self.path)
        return False
'''

# ============================================================================
# SOURCE: aic_dual_m2f.runtime
# ============================================================================
_SOURCES['aic_dual_m2f.runtime'] = r'''from __future__ import annotations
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
        return SingleEncoderMask2Former(adapter,decoder,channels=c['fusion_channels'])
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
'''

# ============================================================================
# SOURCE: aic_dual_m2f.train
# ============================================================================
_SOURCES['aic_dual_m2f.train'] = r'''from __future__ import annotations
import argparse,csv,json,math,os,platform,subprocess,time
from collections import Counter
from pathlib import Path
import numpy as np
import torch
import yaml
from .config import load_config,PROJECT_ROOT
from .data.constants import CLASS_NAMES
from .data.dataset import AICDataset,build_records,diagnostic_subset
from .runtime import build_model,build_criterion,seed_all
from .engine.optim import build_adamw,PolynomialWarmupScheduler
from .engine.loop import make_loader,run_epoch
from .engine.checkpoint import run_signature,save_checkpoint,restore_checkpoint,warm_start_from_checkpoint,sha256

def json_safe(value):
    if isinstance(value,np.ndarray):return json_safe(value.tolist())
    if isinstance(value,np.generic):return json_safe(value.item())
    if isinstance(value,dict):return {k:json_safe(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [json_safe(v) for v in value]
    if isinstance(value,float) and not math.isfinite(value):return None
    return value

def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(json_safe(value),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    os.replace(temporary,path)

def append_metrics_atomic(path,row):
    path=Path(path)
    old=list(csv.DictReader(path.open(encoding='utf-8'))) if path.exists() else []
    if len(old)!=int(row['epoch'])-1:raise ValueError('Metric row does not follow existing epochs')
    temporary=path.with_name(path.name+'.tmp')
    with temporary.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader()
        writer.writerows(old);writer.writerow(row);f.flush();os.fsync(f.fileno())
    os.replace(temporary,path)

def prepare_records(config):
    train,val=build_records(config['data'])
    diag=config['diagnostics']
    return diagnostic_subset(train,diag['train_limit'],config['seed']),diagnostic_subset(val,diag['val_limit'],config['seed']+1)

def parameter_report(model):
    groups={}
    for name,p in model.named_parameters():
        prefix='dino_backbone' if name.startswith('dino_adapter.backbone.') else name.split('.')[0]
        row=groups.setdefault(prefix,{'trainable':0,'frozen':0})
        row['trainable' if p.requires_grad else 'frozen']+=p.numel()
    return groups

def source_snapshot(output):
    files={}
    for p in sorted((PROJECT_ROOT/'aic_dual_m2f').rglob('*.py')):files[str(p.relative_to(PROJECT_ROOT))]=sha256(p)
    write_json(output/'source_hashes.json',files)

'''

# ============================================================================
# SOURCE: aic_dual_m2f.train_full
# ============================================================================
_SOURCES['aic_dual_m2f.train_full'] = r'''from __future__ import annotations

import argparse
from collections import Counter
import csv
import fcntl
import json
import math
from pathlib import Path

import torch
import yaml

from .config import load_config
from .data.dataset import AICDataset
from .engine.checkpoint import run_signature,save_checkpoint,restore_checkpoint
from .engine.loop import make_loader,run_epoch
from .engine.optim import build_adamw,PolynomialWarmupScheduler
from .runtime import build_model,build_criterion,seed_all
from .train import prepare_records,parameter_report,source_snapshot,write_json,append_metrics_atomic


def validate_full_config(config):
    if config['model'].get('encoder')!='dino' or config['data'].get('split_mode')!='full':
        raise ValueError('This entry point requires a single DINO and the full labelled split')
    if config['validation'].get('enabled') is not False or config['training'].get('patience') is not None:
        raise ValueError('Full training must disable validation and early stopping')
    if config['training'].get('initial_checkpoint'):
        raise ValueError('Fresh downstream initialization is required; use --resume only for interruption recovery')


def main():
    parser=argparse.ArgumentParser(description='Single frozen DINO; full labelled data; fixed epochs; last checkpoint')
    parser.add_argument('--config',required=True)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--check-only',action='store_true')
    parser.add_argument('--stop-after-epoch',type=int,help='Pause after a complete epoch without changing the learning-rate plan')
    parser.add_argument('--device',default='cuda')
    args=parser.parse_args()
    config=load_config(args.config);validate_full_config(config)
    t=config['training'];output=Path(t['output_dir'])
    stop=t['max_epochs'] if args.stop_after_epoch is None else args.stop_after_epoch
    if not 1<=stop<=t['max_epochs']:raise ValueError('Invalid stopping epoch')
    if args.resume:
        if args.resume.resolve()!=output.joinpath('last.pth').resolve() or not args.resume.is_file():
            raise ValueError('Resume requires this run\'s last.pth')
    elif output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Run directory is not empty: {output}')
    torch.set_num_threads(4);seed_all(config['seed']);device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    records,val_records=prepare_records(config)
    if val_records:raise ValueError('Full-data training must not have a validation set')
    signature=run_signature(config)
    model=build_model(config).to(device);model.train();model.assert_frozen()
    if any(name.startswith(('yolo_backbone.','fusion.')) for name,_ in model.named_parameters()):
        raise RuntimeError('Unexpected YOLO or dual-encoder fusion parameters')
    steps=math.ceil(len(records)/t['target_effective_batch'])
    report={'event':'full_training_ready','training_record_counts':dict(Counter(r[2] for r in records)),
            'train_records':len(records),'validation_count':0,'max_epochs':t['max_epochs'],
            'steps_per_epoch':steps,'total_optimizer_steps':steps*t['max_epochs'],
            'parameter_counts':parameter_report(model),'initialization':'pretrained DINO; fresh downstream',
            'selected_checkpoint':'last.pth','output':str(output)}
    if args.check_only:
        if args.resume:restore_checkpoint(args.resume,model,signature=signature)
        print(json.dumps(report),flush=True)
        return
    output.mkdir(parents=True,exist_ok=True)
    lock_handle=(output/'.training.lock').open('a')
    fcntl.flock(lock_handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not args.resume and any(p.name!='.training.lock' for p in output.iterdir()):
        raise FileExistsError(f'Run directory became nonempty: {output}')
    criterion=build_criterion(config,records).to(device)
    optimizer=build_adamw(model,learning_rate=t['learning_rate'],weight_decay=t['weight_decay'])
    scheduler=PolynomialWarmupScheduler(optimizer,total_steps=steps*t['max_epochs'],
        warmup_steps=steps*t['warmup_epochs'],warmup_start_factor=t['warmup_start_factor'],
        power=t['poly_power'],min_learning_rate=t['min_learning_rate'])
    start=1;global_step=0
    if args.resume:
        checkpoint=restore_checkpoint(args.resume,model,signature=signature,optimizer=optimizer,scheduler=scheduler)
        start=checkpoint['epoch']+1;global_step=checkpoint['global_step']
        metrics=output/'epoch_metrics.csv'
        with metrics.open(newline='',encoding='utf-8') if metrics.exists() else open('/dev/null') as stream:
            rows=list(csv.DictReader(stream))
        if len(rows)==checkpoint['epoch']-1 and checkpoint.get('metrics_row'):
            append_metrics_atomic(metrics,checkpoint['metrics_row']);rows.append(checkpoint['metrics_row'])
        if len(rows)!=checkpoint['epoch'] or int(rows[-1]['epoch'])!=checkpoint['epoch']:
            raise ValueError('Checkpoint and metrics are inconsistent')
    else:
        (output/'resolved_config.yaml').write_text(yaml.safe_dump(config,sort_keys=False),encoding='utf-8')
        source_snapshot(output)
        write_json(output/'run_manifest.json',{**report,'signature':signature,'training_records':records,
                   'validation_records':[],'diagnostic_run':config['diagnostics']['train_limit'] is not None,
                   'expected_source_weight':criterion.expected_source_weight})
    if start>stop+1:raise ValueError('Requested stop is before the last completed epoch')
    print(json.dumps({**report,'event':'full_training_start','next_epoch':start}),flush=True)
    dataset=AICDataset(records,image_size=config['data']['image_size'],augmentation=config['augmentation'])
    last_completed=start-1
    try:
        for epoch in range(start,stop+1):
            write_json(output/'status.json',{'state':'running','last_epoch':last_completed,'active_epoch':epoch,
                                             'global_step':global_step,'validation_enabled':False})
            loader=make_loader(dataset,batch_size=t['physical_batch_size'],workers=t['num_workers'],
                               seed=config['seed']+epoch,shuffle=True)
            result=run_epoch(model,loader,criterion,device,config=config,epoch=epoch,
                             optimizer=optimizer,scheduler=scheduler,global_step=global_step)
            global_step=result['global_step']
            row={'epoch':epoch,'global_step':global_step,'trainloss':result['loss_total'],
                 'lr':scheduler.get_last_lr()[0],'train_seconds':result['seconds'],
                 'peak_memory_gib':result['peak_memory_gib']}
            for key in ('loss_ce','loss_mask','loss_dice','loss_aux'):row['train_'+key]=result[key]
            for source in ('original','trainadd'):
                row[source+'_count']=result['source_counts'].get(source,0)
                row[source+'_raw_loss']=result['source_raw_loss'].get(source,0.)
            save_checkpoint(output/'last.pth',model,config=config,signature=signature,epoch=epoch,
                            global_step=global_step,best_miou=None,best_epoch=None,bad_epochs=0,
                            optimizer=optimizer,scheduler=scheduler,metrics_row=row)
            append_metrics_atomic(output/'epoch_metrics.csv',row)
            last_completed=epoch
            print(json.dumps({'event':'epoch_complete',**row}),flush=True)
    except KeyboardInterrupt:
        write_json(output/'status.json',{'state':'paused','last_epoch':last_completed,
                    'validation_enabled':False,'resume_from':'last complete epoch'})
        print('Interrupted: use last.pth to repeat the incomplete epoch.',flush=True)
        return
    state='complete' if last_completed==t['max_epochs'] else 'paused'
    write_json(output/'status.json',{'state':state,'last_epoch':last_completed,'global_step':global_step,
                                    'validation_enabled':False,'selected_checkpoint':'last.pth'})
    print(json.dumps({'event':'full_training_'+state,'last_epoch':last_completed,'output':str(output)}),flush=True)


if __name__=='__main__':main()
'''

# ============================================================================
# SOURCE: dinov3
# ============================================================================
_SOURCES['dinov3'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

__version__ = "0.0.1"
'''
_PACKAGES.add('dinov3')

# ============================================================================
# SOURCE: dinov3.data
# ============================================================================
_SOURCES['dinov3.data'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

from .adapters import DatasetWithEnumeratedTargets
from .augmentations import DataAugmentationDINO
from .collate import collate_data_and_cast
from .loaders import SamplerType, make_data_loader, make_dataset
from .meta_loaders import CombinedDataLoader
from .masking import MaskingGenerator
from .transforms import make_classification_eval_transform, make_classification_train_transform
'''
_PACKAGES.add('dinov3.data')

# ============================================================================
# SOURCE: dinov3.data.adapters
# ============================================================================
_SOURCES['dinov3.data.adapters'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

from typing import Any, Optional, Tuple

from torch.utils.data import Dataset


def extend_samples_with_index(dataset_class):
    class DatasetWithIndex(dataset_class):
        def __init__(self, **kwargs) -> None:
            root = dataset_class.get_root()
            super().__init__(root=root, **kwargs)

        def __getitem__(self, index: int):
            image, target = super().__getitem__(index)
            return image, target, index

    return DatasetWithIndex


class DatasetWithEnumeratedTargets(Dataset):
    """
    If pad_dataset is set, pads based on torch's DistributedSampler implementation, which
    with drop_last=False pads the last batch to be a multiple of the world size.
    https://github.com/pytorch/pytorch/blob/main/torch/utils/data/distributed.py#L91
    """

    def __init__(self, dataset: Dataset, pad_dataset: bool = False, num_replicas: Optional[int] = None):
        self._dataset = dataset
        self._size = len(self._dataset)
        self._padded_size = self._size
        self._pad_dataset = pad_dataset
        if self._pad_dataset:
            assert num_replicas is not None, "num_replicas should be set if pad_dataset is True"
            self._padded_size = num_replicas * ((len(dataset) + num_replicas - 1) // num_replicas)

    def get_image_relpath(self, index: int) -> str:
        assert self._pad_dataset or index < self._size
        return self._dataset.get_image_relpath(index % self._size)

    def get_image_data(self, index: int) -> bytes:
        assert self._pad_dataset or index < self._size
        return self._dataset.get_image_data(index % self._size)

    def get_target(self, index: int) -> Tuple[Any, int]:
        target = self._dataset.get_target(index % self._size)
        if index >= self._size:
            assert self._pad_dataset
            return (-1, target)
        return (index, target)

    def get_sample_decoder(self, index: int) -> Any:
        assert self._pad_dataset or index < self._size
        return self._dataset.get_sample_decoder(index % self._size)

    def __getitem__(self, index: int) -> Tuple[Any, Tuple[Any, int]]:
        image, target = self._dataset[index % self._size]
        if index >= self._size:
            assert self._pad_dataset
            return image, (-1, target)
        target = index if target is None else target
        return image, (index, target)

    def __len__(self) -> int:
        return self._padded_size
'''

# ============================================================================
# SOURCE: dinov3.data.augmentations
# ============================================================================
_SOURCES['dinov3.data.augmentations'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import logging

import numpy as np
import torch
from torch import nn
from torchvision.transforms import v2

from dinov3.data.transforms import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD, GaussianBlur, make_normalize_transform

logger = logging.getLogger("dinov3")


class DataAugmentationDINO(object):
    def __init__(
        self,
        global_crops_scale,
        local_crops_scale,
        local_crops_number,
        global_crops_size=224,
        local_crops_size=96,
        gram_teacher_crops_size=None,
        gram_teacher_no_distortions=False,
        teacher_no_color_jitter=False,
        local_crops_subset_of_global_crops=False,
        patch_size=16,
        share_color_jitter=False,
        horizontal_flips=True,
        mean=IMAGENET_DEFAULT_MEAN,
        std=IMAGENET_DEFAULT_STD,
    ):
        self.global_crops_scale = global_crops_scale
        self.local_crops_scale = local_crops_scale
        self.local_crops_number = local_crops_number
        self.global_crops_size = global_crops_size
        self.local_crops_size = local_crops_size
        self.gram_teacher_crops_size = gram_teacher_crops_size
        self.gram_teacher_no_distortions = gram_teacher_no_distortions
        self.teacher_no_color_jitter = teacher_no_color_jitter
        self.local_crops_subset_of_global_crops = local_crops_subset_of_global_crops
        self.patch_size = patch_size
        self.share_color_jitter = share_color_jitter
        self.mean = mean
        self.std = std

        logger.info("###################################")
        logger.info("Using data augmentation parameters:")
        logger.info(f"global_crops_scale: {global_crops_scale}")
        logger.info(f"local_crops_scale: {local_crops_scale}")
        logger.info(f"local_crops_number: {local_crops_number}")
        logger.info(f"global_crops_size: {global_crops_size}")
        logger.info(f"local_crops_size: {local_crops_size}")
        logger.info(f"gram_crops_size: {gram_teacher_crops_size}")
        logger.info(f"gram_teacher_no_distortions: {gram_teacher_no_distortions}")
        logger.info(f"teacher_no_color_jitter: {teacher_no_color_jitter}")
        logger.info(f"local_crops_subset_of_global_crops: {local_crops_subset_of_global_crops}")
        logger.info(f"patch_size if local_crops_subset_of_global_crops: {patch_size}")
        logger.info(f"share_color_jitter: {share_color_jitter}")
        logger.info(f"horizontal flips: {horizontal_flips}")
        logger.info("###################################")

        # Global crops and gram teacher crops can have different sizes. We first take a crop of the maximum size
        # and then resize it to the desired size for global and gram teacher crops.
        global_crop_max_size = max(global_crops_size, gram_teacher_crops_size if gram_teacher_crops_size else 0)

        # random resized crop and flip
        self.geometric_augmentation_global = v2.Compose(
            [
                v2.RandomResizedCrop(
                    global_crop_max_size,
                    scale=global_crops_scale,
                    interpolation=v2.InterpolationMode.BICUBIC,
                ),
                v2.RandomHorizontalFlip(p=0.5 if horizontal_flips else 0.0),
            ]
        )

        resize_global = nn.Identity()  # Resize transform applied to global crops after random crop
        self.resize_global_post_transf = (
            nn.Identity()
        )  # Resize transform applied to global crops after all other transforms
        self.resize_gram_teacher = None  # Resize transform applied to crops for gram teacher
        if gram_teacher_crops_size is not None:
            # All resize transforms will do nothing if the crop size is already the desired size.
            if gram_teacher_no_distortions:
                # When there a no distortions for the gram teacher crop, we can resize before the distortions.
                # This is the preferred order, because it keeps the image size for the augmentations consistent,
                # which matters e.g. for GaussianBlur.
                resize_global = v2.Resize(
                    global_crops_size,
                    interpolation=v2.InterpolationMode.BICUBIC,
                )
            else:
                # When there a no distortions for the gram teacher crop, we need to resize after the distortions,
                # because the distortions are shared between global and gram teacher crops.
                self.resize_global_post_transf = v2.Resize(
                    global_crops_size,
                    interpolation=v2.InterpolationMode.BICUBIC,
                )

            self.resize_gram_teacher = v2.Resize(
                gram_teacher_crops_size,
                interpolation=v2.InterpolationMode.BICUBIC,
            )

        self.geometric_augmentation_local = v2.Compose(
            [
                v2.RandomResizedCrop(
                    local_crops_size,
                    scale=local_crops_scale,
                    interpolation=v2.InterpolationMode.BICUBIC,
                ),
                v2.RandomHorizontalFlip(p=0.5 if horizontal_flips else 0.0),
            ]
        )

        # color distortions / blurring
        color_jittering = v2.Compose(
            [
                v2.RandomApply(
                    [v2.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1)],
                    p=0.8,
                ),
                v2.RandomGrayscale(p=0.2),
            ]
        )

        global_transfo1_extra = GaussianBlur(p=1.0)

        global_transfo2_extra = v2.Compose(
            [
                GaussianBlur(p=0.1),
                v2.RandomSolarize(threshold=128, p=0.2),
            ]
        )

        local_transfo_extra = GaussianBlur(p=0.5)

        # normalization
        self.normalize = v2.Compose(
            [
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
                make_normalize_transform(mean=mean, std=std),
            ]
        )

        if self.share_color_jitter:
            self.color_jittering = color_jittering
            self.global_transfo1 = v2.Compose([resize_global, global_transfo1_extra, self.normalize])
            self.global_transfo2 = v2.Compose([resize_global, global_transfo2_extra, self.normalize])
            self.local_transfo = v2.Compose([local_transfo_extra, self.normalize])
        else:
            self.global_transfo1 = v2.Compose(
                [resize_global, color_jittering, global_transfo1_extra, self.normalize]
            )
            self.global_transfo2 = v2.Compose(
                [resize_global, color_jittering, global_transfo2_extra, self.normalize]
            )
            self.local_transfo = v2.Compose([color_jittering, local_transfo_extra, self.normalize])

    def __call__(self, image):
        output = {}
        output["weak_flag"] = True  # some residual from mugs

        if self.share_color_jitter:
            image = self.color_jittering(image)

        # global crops:
        im1_base = self.geometric_augmentation_global(image)
        global_crop_1_transf = self.global_transfo1(im1_base)
        global_crop_1 = self.resize_global_post_transf(global_crop_1_transf)

        im2_base = self.geometric_augmentation_global(image)
        global_crop_2_transf = self.global_transfo2(im2_base)
        global_crop_2 = self.resize_global_post_transf(global_crop_2_transf)

        output["global_crops"] = [global_crop_1, global_crop_2]

        # global crops for teacher:
        if self.teacher_no_color_jitter:
            output["global_crops_teacher"] = [
                self.normalize(im1_base),
                self.normalize(im2_base),
            ]
        else:
            output["global_crops_teacher"] = [global_crop_1, global_crop_2]

        if self.gram_teacher_crops_size is not None:
            # crops for gram teacher:
            if self.gram_teacher_no_distortions:
                gram_crop_1 = self.normalize(self.resize_gram_teacher(im1_base))
                gram_crop_2 = self.normalize(self.resize_gram_teacher(im2_base))
            else:
                gram_crop_1 = self.resize_gram_teacher(global_crop_1_transf)
                gram_crop_2 = self.resize_gram_teacher(global_crop_2_transf)
            output["gram_teacher_crops"] = [gram_crop_1, gram_crop_2]

        # local crops:
        if self.local_crops_subset_of_global_crops:
            _local_crops = [self.local_transfo(im1_base) for _ in range(self.local_crops_number // 2)] + [
                self.local_transfo(im2_base) for _ in range(self.local_crops_number // 2)
            ]

            local_crops = []
            offsets = []
            gs = self.global_crops_size
            ls = self.local_crops_size
            for img in _local_crops:
                rx, ry = np.random.randint(0, (gs - ls) // self.patch_size, 2) * self.patch_size
                local_crops.append(img[:, rx : rx + ls, ry : ry + ls])
                offsets.append((rx, ry))

            output["local_crops"] = local_crops
            output["offsets"] = offsets
        else:
            local_crops = [
                self.local_transfo(self.geometric_augmentation_local(image)) for _ in range(self.local_crops_number)
            ]
            output["local_crops"] = local_crops
            output["offsets"] = ()

        return output
'''

# ============================================================================
# SOURCE: dinov3.data.collate
# ============================================================================
_SOURCES['dinov3.data.collate'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import random

import torch


def collate_data_and_cast(
    samples_list,
    mask_ratio_tuple,
    mask_probability,
    dtype,
    n_tokens=None,
    mask_generator=None,
    random_circular_shift=False,
    local_batch_size=None,
):
    n_global_crops = len(samples_list[0][0]["global_crops"])
    n_local_crops = len(samples_list[0][0]["local_crops"])

    collated_global_crops = torch.stack(
        [s[0]["global_crops"][i] for i in range(n_global_crops) for s in samples_list]
    )  # [n_global_crops, B, ...]
    collated_local_crops = torch.stack([s[0]["local_crops"][i] for i in range(n_local_crops) for s in samples_list])
    if "gram_teacher_crops" in samples_list[0][0]:
        collated_gram_teacher_crops = torch.stack(
            [s[0]["gram_teacher_crops"][i] for i in range(n_global_crops) for s in samples_list]
        )  # [n_global_crops, B, ...]
    else:
        collated_gram_teacher_crops = None

    if local_batch_size is not None:
        # multi-distillation case, number of masks is different because the number of samples masked
        # is different of the number of samples passed into the teacher initially
        B = n_global_crops * local_batch_size
    else:
        B = len(collated_global_crops)
    N = n_tokens
    n_samples_masked = int(B * mask_probability)
    probs = torch.linspace(*mask_ratio_tuple, n_samples_masked + 1)
    upperbound = 0
    masks_list = []
    for i in range(0, n_samples_masked):
        prob_max = probs[i + 1]
        mask = torch.BoolTensor(mask_generator(int(N * prob_max)))
        if random_circular_shift:  # apply le random circular shift to
            shift_x, shift_y = (
                random.randint(0, mask.shape[0] - 1),
                random.randint(0, mask.shape[1] - 1),
            )
            mask = torch.roll(mask, (shift_x, shift_y), (0, 1))
        masks_list.append(mask)
        upperbound += int(N * prob_max)
    for _ in range(n_samples_masked, B):
        masks_list.append(torch.BoolTensor(mask_generator(0)))

    random.shuffle(masks_list)

    collated_masks = torch.stack(masks_list).flatten(1)
    mask_indices_list = collated_masks.flatten().nonzero().flatten()

    masks_weight = (1 / collated_masks.sum(-1).clamp(min=1.0)).unsqueeze(-1).expand_as(collated_masks)[collated_masks]

    out = {
        "collated_global_crops": collated_global_crops.to(dtype),
        "collated_local_crops": collated_local_crops.to(dtype),
        "collated_masks": collated_masks,
        "mask_indices_list": mask_indices_list,
        "masks_weight": masks_weight,
        "upperbound": upperbound,
        "n_masked_patches": torch.full((1,), fill_value=mask_indices_list.shape[0], dtype=torch.long),
    }
    if collated_gram_teacher_crops is not None:
        out["collated_gram_teacher_crops"] = collated_gram_teacher_crops.to(dtype)
    return out


# def get_batch_subset(collated_data_batch, target_bs):
def get_batch_subset(collated_data_batch, divide_by):
    old_bs = collated_data_batch["collated_global_crops"].shape[0] // 2
    target_bs = (old_bs + divide_by - 1) // divide_by
    collated_global_crops = (
        collated_data_batch["collated_global_crops"].unflatten(0, (2, old_bs)).narrow(1, 0, target_bs).flatten(0, 1)
    )
    collated_local_crops = (
        collated_data_batch["collated_local_crops"].unflatten(0, (-1, old_bs)).narrow(1, 0, target_bs).flatten(0, 1)
    )

    masks_old_bs = collated_data_batch["collated_masks"].shape[0] // 2
    masks_target_bs = masks_old_bs // divide_by
    collated_masks = (
        collated_data_batch["collated_masks"]
        .unflatten(0, (2, masks_old_bs))
        .narrow(1, 0, masks_target_bs)
        .flatten(0, 1)
    )
    mask_indices_list = collated_masks.flatten().nonzero().flatten()

    while mask_indices_list.shape[0] == 0:
        _unbind = list(collated_data_batch["collated_masks"].unbind(0))
        random.shuffle(_unbind)
        _bind = torch.stack(_unbind, dim=0)
        collated_masks = _bind.unflatten(0, (2, masks_old_bs)).narrow(1, 0, masks_target_bs).flatten(0, 1)
        mask_indices_list = collated_masks.flatten().nonzero().flatten()

    masks_weight = (1 / collated_masks.sum(-1).clamp(min=1.0)).unsqueeze(-1).expand_as(collated_masks)[collated_masks]
    upperbound = collated_data_batch["upperbound"]

    new_batch = {
        "collated_global_crops": collated_global_crops,
        "collated_local_crops": collated_local_crops,
        "collated_masks": collated_masks,
        "mask_indices_list": mask_indices_list,
        "masks_weight": masks_weight,
        "upperbound": upperbound,
        "n_masked_patches": torch.full((1,), fill_value=mask_indices_list.shape[0], dtype=torch.long),
    }

    if "global_batch_size" in collated_data_batch.keys():
        new_batch["global_batch_size"] = collated_data_batch["global_batch_size"] // divide_by

    return new_batch
'''

# ============================================================================
# SOURCE: dinov3.data.datasets
# ============================================================================
_SOURCES['dinov3.data.datasets'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

from .ade20k import ADE20K
from .coco_captions import CocoCaptions
from .image_net import ImageNet
from .image_net_22k import ImageNet22k
from .nyu import NYU
'''
_PACKAGES.add('dinov3.data.datasets')

# ============================================================================
# SOURCE: dinov3.data.datasets.ade20k
# ============================================================================
_SOURCES['dinov3.data.datasets.ade20k'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import os
from enum import Enum
from typing import Any, Callable, List, Optional, Tuple, Union

from PIL import Image

from .decoders import Decoder, DenseTargetDecoder, ImageDataDecoder
from .extended import ExtendedVisionDataset


class _Split(Enum):
    TRAIN = "train"
    VAL = "val"

    @property
    def dirname(self) -> str:
        return {
            _Split.TRAIN: "training",
            _Split.VAL: "validation",
        }[self]


def _file_to_segmentation_path(file_name: str, segm_base_path: str) -> str:
    file_name_noext = os.path.splitext(file_name)[0]
    return os.path.join(segm_base_path, file_name_noext + ".png")


def _load_segmentation(root: str, split_file_names: List[str]):
    segm_base_path = "annotations"
    segmentation_paths = [_file_to_segmentation_path(file_name, segm_base_path) for file_name in split_file_names]
    return segmentation_paths


def _load_file_paths(root: str, split: _Split) -> Tuple[List[str], List[str]]:
    with open(os.path.join(root, f"ADE20K_object150_{split.value}.txt")) as f:
        split_file_names = sorted(f.read().strip().split("\n"))

    all_segmentation_paths = _load_segmentation(root, split_file_names)
    file_names = [os.path.join("images", el) for el in split_file_names]
    return file_names, all_segmentation_paths


class ADE20K(ExtendedVisionDataset):
    Split = Union[_Split]
    Labels = Union[Image.Image]

    def __init__(
        self,
        split: "ADE20K.Split",
        root: Optional[str] = None,
        transforms: Optional[Callable] = None,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        image_decoder: Decoder = ImageDataDecoder,
        target_decoder: Decoder = DenseTargetDecoder,
    ) -> None:
        super().__init__(
            root=root,
            transforms=transforms,
            transform=transform,
            target_transform=target_transform,
            image_decoder=image_decoder,
            target_decoder=target_decoder,
        )

        self.image_paths, self.target_paths = _load_file_paths(root, split)

    def get_image_data(self, index: int) -> bytes:
        image_relpath = self.image_paths[index]
        image_full_path = os.path.join(self.root, image_relpath)
        with open(image_full_path, mode="rb") as f:
            image_data = f.read()
        return image_data

    def get_target(self, index: int) -> Any:
        target_relpath = self.target_paths[index]
        target_full_path = os.path.join(self.root, target_relpath)
        with open(target_full_path, mode="rb") as f:
            target_data = f.read()
        return target_data

    def __len__(self) -> int:
        return len(self.image_paths)
'''

# ============================================================================
# SOURCE: dinov3.data.datasets.coco_captions
# ============================================================================
_SOURCES['dinov3.data.datasets.coco_captions'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import json
import os
import random
from enum import Enum
from typing import Callable, Dict, List, Optional, Union

from .decoders import ImageDataDecoder, TargetDecoder
from .extended import ExtendedVisionDataset

# Dataset: https://www.kaggle.com/datasets/nikhil7280/coco-image-caption


class _Split(Enum):
    TRAIN = "train"
    VAL = "val"


def read_images_and_captions(root: str, split: _Split) -> List[Dict]:
    image_dir = None
    if _Split(split) == _Split.TRAIN:
        annotations_full_path = os.path.join(
            root, "annotations_trainval2014/annotations/captions_train2014.json"
        )
        image_dir = os.path.join(root, "train2014/train2014")
    else:
        annotations_full_path = os.path.join(
            root, "annotations_trainval2017/annotations/captions_train2017.json"
        )
        image_dir = os.path.join(root, "val2017/val2017")
    with open(annotations_full_path) as f:
        all_annotations = json.load(f)
    data = {}
    for item in all_annotations["images"]:
        id = item["id"]
        data[id] = {
            "id": None,
            "image": os.path.join(image_dir, item["file_name"]),
            "captions": [],
        }
    for item in all_annotations["annotations"]:
        data[item["image_id"]]["id"] = item["image_id"]
        data[item["image_id"]]["captions"].append(item["caption"])
    return list(data.values())


class CocoCaptions(ExtendedVisionDataset):
    Split = Union[_Split]

    def __init__(
        self,
        *,
        split: "CocoCaptions.Split",
        root: Optional[str] = None,
        transforms: Optional[Callable] = None,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
    ) -> None:
        super().__init__(
            root=root,
            transforms=transforms,
            transform=transform,
            target_transform=target_transform,
            image_decoder=ImageDataDecoder,
            target_decoder=TargetDecoder,
        )

        self.image_captions = read_images_and_captions(root, split)

    def get_image_relpath(self, index: int) -> str:
        image_path = self.image_captions[index]["image"]
        return image_path

    def get_image_data(self, index: int) -> bytes:
        image_path = self.get_image_relpath(index)
        with open(image_path, mode="rb") as f:
            image_data = f.read()
        return image_data

    def get_target(self, index: int) -> str:
        return random.choice(self.image_captions[index]["captions"])

    def __len__(self) -> int:
        return len(self.image_captions)
'''

# ============================================================================
# SOURCE: dinov3.data.datasets.decoders
# ============================================================================
_SOURCES['dinov3.data.datasets.decoders'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

from io import BytesIO
from typing import Any

from PIL import Image


class Decoder:
    def decode(self) -> Any:
        raise NotImplementedError


class ImageDataDecoder(Decoder):
    def __init__(self, image_data: bytes) -> None:
        self._image_data = image_data

    def decode(self) -> Image:
        f = BytesIO(self._image_data)
        return Image.open(f).convert(mode="RGB")


class TargetDecoder(Decoder):
    def __init__(self, target: Any):
        self._target = target

    def decode(self) -> Any:
        return self._target


class DenseTargetDecoder(Decoder):
    def __init__(self, image_data: bytes) -> None:
        self._image_data = image_data

    def decode(self) -> Image:
        f = BytesIO(self._image_data)
        return Image.open(f)
'''

# ============================================================================
# SOURCE: dinov3.data.datasets.extended
# ============================================================================
_SOURCES['dinov3.data.datasets.extended'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

from typing import Any, Tuple

from torchvision.datasets import VisionDataset

from .decoders import Decoder, ImageDataDecoder, TargetDecoder


class ExtendedVisionDataset(VisionDataset):
    def __init__(
        self,
        image_decoder: Decoder = ImageDataDecoder,
        target_decoder: Decoder = TargetDecoder,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)  # type: ignore
        self.image_decoder = image_decoder
        self.target_decoder = target_decoder

    def get_image_data(self, index: int) -> bytes:
        raise NotImplementedError

    def get_target(self, index: int) -> Any:
        raise NotImplementedError

    def __getitem__(self, index: int) -> Tuple[Any, Any]:
        try:
            image_data = self.get_image_data(index)
            image = self.image_decoder(image_data).decode()
        except Exception as e:
            raise RuntimeError(f"can not read image for sample {index}") from e
        target = self.get_target(index)
        target = self.target_decoder(target).decode()

        if self.transforms is not None:
            image, target = self.transforms(image, target)

        return image, target

    def __len__(self) -> int:
        raise NotImplementedError
'''

# ============================================================================
# SOURCE: dinov3.data.datasets.image_net
# ============================================================================
_SOURCES['dinov3.data.datasets.image_net'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import csv
import logging
import os
from enum import Enum
from typing import Callable, List, Optional, Tuple, Union

import numpy as np

from .decoders import ImageDataDecoder, TargetDecoder
from .extended import ExtendedVisionDataset

logger = logging.getLogger("dinov3")
_Target = int


class _Split(Enum):
    TRAIN = "train"
    VAL = "val"
    TEST = "test"  # NOTE: torchvision does not support the test split

    @property
    def length(self) -> int:
        split_lengths = {
            _Split.TRAIN: 1_281_167,
            _Split.VAL: 50_000,
            _Split.TEST: 100_000,
        }
        return split_lengths[self]

    def get_dirname(self, class_id: Optional[str] = None) -> str:
        return self.value if class_id is None else os.path.join(self.value, class_id)

    def get_image_relpath(self, actual_index: int, class_id: Optional[str] = None) -> str:
        dirname = self.get_dirname(class_id)
        if self == _Split.TRAIN:
            basename = f"{class_id}_{actual_index}"
        else:  # self in (_Split.VAL, _Split.TEST):
            basename = f"ILSVRC2012_{self.value}_{actual_index:08d}"
        return os.path.join(dirname, basename + ".JPEG")

    def parse_image_relpath(self, image_relpath: str) -> Tuple[str, int]:
        assert self != _Split.TEST
        dirname, filename = os.path.split(image_relpath)
        class_id = os.path.split(dirname)[-1]
        basename, _ = os.path.splitext(filename)
        actual_index = int(basename.split("_")[-1])
        return class_id, actual_index


class ImageNet(ExtendedVisionDataset):
    Target = Union[_Target]
    Split = Union[_Split]

    def __init__(
        self,
        *,
        split: "ImageNet.Split",
        root: str,
        extra: str,
        transforms: Optional[Callable] = None,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
    ) -> None:
        super().__init__(
            root=root,
            transforms=transforms,
            transform=transform,
            target_transform=target_transform,
            image_decoder=ImageDataDecoder,
            target_decoder=TargetDecoder,
        )
        self._extra_root = extra
        self._split = split

        self._entries = None
        self._class_ids = None
        self._class_names = None

    @property
    def split(self) -> "ImageNet.Split":
        return self._split

    def _get_extra_full_path(self, extra_path: str) -> str:
        return os.path.join(self._extra_root, extra_path)

    def _load_extra(self, extra_path: str) -> np.ndarray:
        extra_full_path = self._get_extra_full_path(extra_path)
        return np.load(extra_full_path, mmap_mode="r")

    def _save_extra(self, extra_array: np.ndarray, extra_path: str) -> None:
        extra_full_path = self._get_extra_full_path(extra_path)
        os.makedirs(self._extra_root, exist_ok=True)
        np.save(extra_full_path, extra_array)

    @property
    def _entries_path(self) -> str:
        return f"entries-{self._split.value.upper()}.npy"

    @property
    def _class_ids_path(self) -> str:
        return f"class-ids-{self._split.value.upper()}.npy"

    @property
    def _class_names_path(self) -> str:
        return f"class-names-{self._split.value.upper()}.npy"

    def _get_entries(self) -> np.ndarray:
        if self._entries is None:
            self._entries = self._load_extra(self._entries_path)
        assert self._entries is not None
        return self._entries

    def _get_class_ids(self) -> np.ndarray:
        if self._split == _Split.TEST:
            raise AssertionError("Class IDs are not available in TEST split")
        if self._class_ids is None:
            self._class_ids = self._load_extra(self._class_ids_path)
        assert self._class_ids is not None
        return self._class_ids

    def _get_class_names(self) -> np.ndarray:
        if self._split == _Split.TEST:
            raise AssertionError("Class names are not available in TEST split")
        if self._class_names is None:
            self._class_names = self._load_extra(self._class_names_path)
        assert self._class_names is not None
        return self._class_names

    def find_class_id(self, class_index: int) -> str:
        class_ids = self._get_class_ids()
        return str(class_ids[class_index])

    def find_class_name(self, class_index: int) -> str:
        class_names = self._get_class_names()
        return str(class_names[class_index])

    def get_image_data(self, index: int) -> bytes:
        entries = self._get_entries()
        actual_index = entries[index]["actual_index"]

        class_id = self.get_class_id(index)

        image_relpath = self.split.get_image_relpath(actual_index, class_id)
        image_full_path = os.path.join(self.root, image_relpath)
        with open(image_full_path, mode="rb") as f:
            image_data = f.read()
        return image_data

    def get_target(self, index: int) -> Optional[Target]:
        entries = self._get_entries()
        class_index = entries[index]["class_index"]
        return None if self.split == _Split.TEST else int(class_index)

    def get_targets(self) -> Optional[np.ndarray]:
        entries = self._get_entries()
        return None if self.split == _Split.TEST else entries["class_index"]

    def get_class_id(self, index: int) -> Optional[str]:
        entries = self._get_entries()
        class_id = entries[index]["class_id"]
        return None if self.split == _Split.TEST else str(class_id)

    def get_class_name(self, index: int) -> Optional[str]:
        entries = self._get_entries()
        class_name = entries[index]["class_name"]
        return None if self.split == _Split.TEST else str(class_name)

    def __len__(self) -> int:
        entries = self._get_entries()
        assert len(entries) == self.split.length
        return len(entries)

    def _load_labels(self, labels_path: str) -> List[Tuple[str, str]]:
        labels_full_path = os.path.join(self.root, labels_path)
        labels = []

        try:
            with open(labels_full_path, "r") as f:
                reader = csv.reader(f)
                for row in reader:
                    class_id, class_name = row
                    labels.append((class_id, class_name))
        except OSError as e:
            raise RuntimeError(f'can not read labels file "{labels_full_path}"') from e

        return labels

    def _dump_entries(self) -> None:
        split = self.split
        if split == ImageNet.Split.TEST:
            dataset = None
            sample_count = split.length
            max_class_id_length, max_class_name_length = 0, 0
        else:
            labels_path = "labels.txt"
            logger.info(f'loading labels from "{labels_path}"')
            labels = self._load_labels(labels_path)

            # NOTE: Using torchvision ImageFolder for consistency
            from torchvision.datasets import ImageFolder

            dataset_root = os.path.join(self.root, split.get_dirname())
            dataset = ImageFolder(dataset_root)
            sample_count = len(dataset)
            max_class_id_length, max_class_name_length = -1, -1
            for sample in dataset.samples:
                _, class_index = sample
                class_id, class_name = labels[class_index]
                max_class_id_length = max(len(class_id), max_class_id_length)
                max_class_name_length = max(len(class_name), max_class_name_length)

        dtype = np.dtype(
            [
                ("actual_index", "<u4"),
                ("class_index", "<u4"),
                ("class_id", f"U{max_class_id_length}"),
                ("class_name", f"U{max_class_name_length}"),
            ]
        )
        entries_array = np.empty(sample_count, dtype=dtype)

        if split == ImageNet.Split.TEST:
            old_percent = -1
            for index in range(sample_count):
                percent = 100 * (index + 1) // sample_count
                if percent > old_percent:
                    logger.info(f"creating entries: {percent}%")
                    old_percent = percent

                actual_index = index + 1
                class_index = np.uint32(-1)
                class_id, class_name = "", ""
                entries_array[index] = (actual_index, class_index, class_id, class_name)
        else:
            class_names = {class_id: class_name for class_id, class_name in labels}

            assert dataset
            old_percent = -1
            for index in range(sample_count):
                percent = 100 * (index + 1) // sample_count
                if percent > old_percent:
                    logger.info(f"creating entries: {percent}%")
                    old_percent = percent

                image_full_path, class_index = dataset.samples[index]
                image_relpath = os.path.relpath(image_full_path, self.root)
                class_id, actual_index = split.parse_image_relpath(image_relpath)
                class_name = class_names[class_id]
                entries_array[index] = (actual_index, class_index, class_id, class_name)

        logger.info(f'saving entries to "{self._entries_path}"')
        self._save_extra(entries_array, self._entries_path)

    def _dump_class_ids_and_names(self) -> None:
        split = self.split
        if split == ImageNet.Split.TEST:
            return

        entries_array = self._load_extra(self._entries_path)

        max_class_id_length, max_class_name_length, max_class_index = -1, -1, -1
        for entry in entries_array:
            class_index, class_id, class_name = (
                entry["class_index"],
                entry["class_id"],
                entry["class_name"],
            )
            max_class_index = max(int(class_index), max_class_index)
            max_class_id_length = max(len(str(class_id)), max_class_id_length)
            max_class_name_length = max(len(str(class_name)), max_class_name_length)

        class_count = max_class_index + 1
        class_ids_array = np.empty(class_count, dtype=f"U{max_class_id_length}")
        class_names_array = np.empty(class_count, dtype=f"U{max_class_name_length}")
        for entry in entries_array:
            class_index, class_id, class_name = (
                entry["class_index"],
                entry["class_id"],
                entry["class_name"],
            )
            class_ids_array[class_index] = class_id
            class_names_array[class_index] = class_name

        logger.info(f'saving class IDs to "{self._class_ids_path}"')
        self._save_extra(class_ids_array, self._class_ids_path)

        logger.info(f'saving class names to "{self._class_names_path}"')
        self._save_extra(class_names_array, self._class_names_path)

    def dump_extra(self) -> None:
        self._dump_entries()
        self._dump_class_ids_and_names()
'''

# ============================================================================
# SOURCE: dinov3.data.datasets.image_net_22k
# ============================================================================
_SOURCES['dinov3.data.datasets.image_net_22k'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import os
import warnings
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from gzip import GzipFile
from io import BytesIO
from mmap import ACCESS_READ, mmap
from typing import Any, Callable, List, Optional, Set, Tuple

import numpy as np

from .extended import ExtendedVisionDataset

_Labels = int

_DEFAULT_MMAP_CACHE_SIZE = 16  # Warning: This can exhaust file descriptors


@dataclass
class _ClassEntry:
    block_offset: int
    maybe_filename: Optional[str] = None


@dataclass
class _Entry:
    class_index: int  # noqa: E701
    start_offset: int
    end_offset: int
    filename: str


class _Split(Enum):
    TRAIN = "train"
    VAL = "val"

    @property
    def length(self) -> int:
        return {
            _Split.TRAIN: 11_797_647,
            _Split.VAL: 561_050,
        }[self]

    def entries_path(self):
        return f"imagenet21kp_{self.value}.txt"


def _get_tarball_path(class_id: str) -> str:
    return f"{class_id}.tar"


def _make_mmap_tarball(tarballs_root: str, mmap_cache_size: int):
    @lru_cache(maxsize=mmap_cache_size)
    def _mmap_tarball(class_id: str) -> mmap:
        tarball_path = _get_tarball_path(class_id)
        tarball_full_path = os.path.join(tarballs_root, tarball_path)
        with open(tarball_full_path) as f:
            return mmap(fileno=f.fileno(), length=0, access=ACCESS_READ)

    return _mmap_tarball


class ImageNet22k(ExtendedVisionDataset):
    _GZIPPED_INDICES: Set[int] = {
        841_545,
        1_304_131,
        2_437_921,
        2_672_079,
        2_795_676,
        2_969_786,
        6_902_965,
        6_903_550,
        6_903_628,
        7_432_557,
        7_432_589,
        7_813_809,
        8_329_633,
        10_296_990,
        10_417_652,
        10_492_265,
        10_598_078,
        10_782_398,
        10_902_612,
        11_203_736,
        11_342_890,
        11_397_596,
        11_589_762,
        11_705_103,
        12_936_875,
        13_289_782,
    }
    Labels = _Labels

    def __init__(
        self,
        *,
        root: str,
        extra: str,
        transforms: Optional[Callable] = None,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        mmap_cache_size: int = _DEFAULT_MMAP_CACHE_SIZE,
    ) -> None:
        super().__init__(root, transforms, transform, target_transform)
        self._extra_root = extra

        entries_path = self._get_entries_path(root)
        self._entries = self._load_extra(entries_path)

        class_ids_path = self._get_class_ids_path(root)
        self._class_ids = self._load_extra(class_ids_path)

        self._gzipped_indices = ImageNet22k._GZIPPED_INDICES
        self._mmap_tarball = _make_mmap_tarball(self._tarballs_root, mmap_cache_size)

    def _get_entries_path(self, root: Optional[str] = None) -> str:
        return "entries.npy"

    def _get_class_ids_path(self, root: Optional[str] = None) -> str:
        return "class-ids.npy"

    def _find_class_ids(self, path: str) -> List[str]:
        class_ids = []

        with os.scandir(path) as entries:
            for entry in entries:
                root, ext = os.path.splitext(entry.name)
                if ext != ".tar":
                    continue
                class_ids.append(root)

        return sorted(class_ids)

    def _load_entries_class_ids(self, root: Optional[str] = None) -> Tuple[List[_Entry], List[str]]:
        root = self.get_root(root)
        entries: List[_Entry] = []
        class_ids = self._find_class_ids(root)

        for class_index, class_id in enumerate(class_ids):
            path = os.path.join(root, "blocks", f"{class_id}.log")
            class_entries = []

            try:
                with open(path) as f:
                    for line in f:
                        line = line.rstrip()
                        block, filename = line.split(":")
                        block_offset = int(block[6:])
                        filename = filename[1:]

                        maybe_filename = None
                        if filename != "** Block of NULs **":
                            maybe_filename = filename
                            _, ext = os.path.splitext(filename)
                            # assert ext == ".JPEG"

                        class_entry = _ClassEntry(block_offset, maybe_filename)
                        class_entries.append(class_entry)
            except OSError as e:
                raise RuntimeError(f'can not read blocks file "{path}"') from e

            assert class_entries[-1].maybe_filename is None

            for class_entry1, class_entry2 in zip(class_entries, class_entries[1:]):
                assert class_entry1.block_offset <= class_entry2.block_offset
                start_offset = 512 * class_entry1.block_offset
                end_offset = 512 * class_entry2.block_offset
                assert class_entry1.maybe_filename is not None
                filename = class_entry1.maybe_filename
                entry = _Entry(class_index, start_offset, end_offset, filename)
                # Skip invalid image files (PIL throws UnidentifiedImageError)
                if filename == "n06470073_47249.JPEG":
                    continue
                entries.append(entry)

        return entries, class_ids

    def _load_extra(self, extra_path: str) -> np.ndarray:
        extra_root = self._extra_root
        extra_full_path = os.path.join(extra_root, extra_path)
        return np.load(extra_full_path, mmap_mode="r")

    def _save_extra(self, extra_array: np.ndarray, extra_path: str) -> None:
        extra_root = self._extra_root
        extra_full_path = os.path.join(extra_root, extra_path)
        os.makedirs(extra_root, exist_ok=True)
        np.save(extra_full_path, extra_array)

    @property
    def _tarballs_root(self) -> str:
        return self.root

    def find_class_id(self, class_index: int) -> str:
        return str(self._class_ids[class_index])

    def get_image_data(self, index: int) -> bytes:
        entry = self._entries[index]
        class_id = entry["class_id"]
        class_mmap = self._mmap_tarball(class_id)

        start_offset, end_offset = entry["start_offset"], entry["end_offset"]
        try:
            mapped_data = class_mmap[start_offset:end_offset]
            data = mapped_data[512:]  # Skip entry header block

            if len(data) >= 2 and tuple(data[:2]) == (0x1F, 0x8B):
                assert index in self._gzipped_indices, f"unexpected gzip header for sample {index}"
                with GzipFile(fileobj=BytesIO(data)) as g:
                    data = g.read()
        except Exception as e:
            raise RuntimeError(f"can not retrieve image data for sample {index} " f'from "{class_id}" tarball') from e

        return data

    def get_target(self, index: int) -> Any:
        return int(self._entries[index]["class_index"])

    def get_targets(self) -> np.ndarray:
        return self._entries["class_index"]

    def get_class_id(self, index: int) -> str:
        return str(self._entries[index]["class_id"])

    def get_class_ids(self) -> np.ndarray:
        return self._entries["class_id"]

    def __getitem__(self, index: int) -> Tuple[Any, Any]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return super().__getitem__(index)

    def __len__(self) -> int:
        return len(self._entries)

    def _dump_entries(self, *args, **kwargs) -> None:
        entries, class_ids = self._load_entries_class_ids(*args, **kwargs)

        max_class_id_length, max_filename_length, max_class_index = -1, -1, -1
        for entry in entries:
            class_id = class_ids[entry.class_index]
            max_class_index = max(entry.class_index, max_class_index)
            max_class_id_length = max(len(class_id), max_class_id_length)
            max_filename_length = max(len(entry.filename), max_filename_length)

        dtype = np.dtype(
            [
                ("class_index", "<u4"),
                ("class_id", f"U{max_class_id_length}"),
                ("start_offset", "<u4"),
                ("end_offset", "<u4"),
                ("filename", f"U{max_filename_length}"),
            ]
        )
        sample_count = len(entries)
        entries_array = np.empty(sample_count, dtype=dtype)
        for i, entry in enumerate(entries):
            class_index = entry.class_index
            class_id = class_ids[class_index]
            start_offset = entry.start_offset
            end_offset = entry.end_offset
            filename = entry.filename
            entries_array[i] = (
                class_index,
                class_id,
                start_offset,
                end_offset,
                filename,
            )

        entries_path = self._get_entries_path(*args, **kwargs)
        self._save_extra(entries_array, entries_path)

    def _dump_class_ids(self, *args, **kwargs) -> None:
        entries_path = self._get_entries_path(*args, **kwargs)
        entries_array = self._load_extra(entries_path)

        max_class_id_length, max_class_index = -1, -1
        for entry in entries_array:
            class_index, class_id = entry["class_index"], entry["class_id"]
            max_class_index = max(int(class_index), max_class_index)
            max_class_id_length = max(len(str(class_id)), max_class_id_length)

        class_ids_array = np.empty(max_class_index + 1, dtype=f"U{max_class_id_length}")
        for entry in entries_array:
            class_index, class_id = entry["class_index"], entry["class_id"]
            class_ids_array[class_index] = class_id
        class_ids_path = self._get_class_ids_path(*args, **kwargs)
        self._save_extra(class_ids_array, class_ids_path)

    def _dump_extra(self, *args, **kwargs) -> None:
        self._dump_entries(*args, *kwargs)
        self._dump_class_ids(*args, *kwargs)

    def dump_extra(self, root: Optional[str] = None) -> None:
        return self._dump_extra(root)
'''

# ============================================================================
# SOURCE: dinov3.data.datasets.nyu
# ============================================================================
_SOURCES['dinov3.data.datasets.nyu'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import os
from enum import Enum
from typing import Any, Callable, Optional, Union

from PIL import Image

from .decoders import Decoder, DenseTargetDecoder, ImageDataDecoder
from .extended import ExtendedVisionDataset


class _Split(Enum):
    TRAIN = "train"
    VAL = "val"
    TEST = "test"

    @property
    def data_fname(self) -> str:
        _DATA_FNAMES = {
            _Split.TRAIN: "nyu_train.txt",
            _Split.VAL: "nyu_test.txt",
            _Split.TEST: "nyu_test.txt",
        }
        return _DATA_FNAMES[self]


class NYU(ExtendedVisionDataset):
    Split = Union[_Split]
    Labels = Union[Image.Image]

    def __init__(
        self,
        *,
        split: "NYU.Split",
        root: Optional[str] = None,
        transforms: Optional[Callable] = None,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        image_decoder: Decoder = ImageDataDecoder,
        target_decoder: Decoder = DenseTargetDecoder,
    ) -> None:
        super().__init__(
            root=root,
            transforms=transforms,
            transform=transform,
            target_transform=target_transform,
            image_decoder=image_decoder,
            target_decoder=target_decoder,
        )
        self.image_paths = []
        self.target_paths = []
        with open(os.path.join(root, split.data_fname)) as f:
            lines = f.readlines()
            lines = sorted(lines)
            for line in lines:
                image_relpath, depth_relpath, _ = line.split()
                image_relpath = image_relpath.strip("/")
                depth_relpath = depth_relpath.strip("/")
                self.image_paths.append(image_relpath)
                self.target_paths.append(depth_relpath)

    def get_image_data(self, index: int) -> bytes:
        image_relpath = self.image_paths[index]
        image_full_path = os.path.join(self.root, image_relpath)
        with open(image_full_path, mode="rb") as f:
            image_data = f.read()
        return image_data

    def get_target(self, index: int) -> Any:
        target_relpath = self.target_paths[index]
        target_full_path = os.path.join(self.root, target_relpath)
        with open(target_full_path, mode="rb") as f:
            target_data = f.read()
        return target_data

    def __len__(self) -> int:
        return len(self.image_paths)
'''

# ============================================================================
# SOURCE: dinov3.data.loaders
# ============================================================================
_SOURCES['dinov3.data.loaders'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import logging
from enum import Enum
from typing import Any, Callable, List, Optional, TypeVar

import torch
from torch.utils.data import Sampler

from .datasets import ADE20K, CocoCaptions, ImageNet, ImageNet22k, NYU
from .samplers import EpochSampler, InfiniteSampler, ShardedInfiniteSampler

logger = logging.getLogger("dinov3")


class SamplerType(Enum):
    DISTRIBUTED = 0
    EPOCH = 1
    INFINITE = 2
    SHARDED_INFINITE = 3
    SHARDED_INFINITE_NEW = 4


def _make_bool_str(b: bool) -> str:
    return "yes" if b else "no"


def _make_sample_transform(
    image_transform: Optional[Callable] = None,
    target_transform: Optional[Callable] = None,
):
    def transform(sample):
        image, target = sample
        if image_transform is not None:
            image = image_transform(image)
        if target_transform is not None:
            target = target_transform(target)
        return image, target

    return transform


def _parse_dataset_str(dataset_str: str):
    tokens = dataset_str.split(":")

    name = tokens[0]
    kwargs = {}

    for token in tokens[1:]:
        key, value = token.split("=")
        assert key in ("root", "extra", "split")
        kwargs[key] = value

    if name == "ImageNet":
        class_ = ImageNet
        if "split" in kwargs:
            kwargs["split"] = ImageNet.Split[kwargs["split"]]
    elif name == "ImageNet22k":
        class_ = ImageNet22k
    elif name == "ADE20K":
        class_ = ADE20K
        if "split" in kwargs:
            kwargs["split"] = ADE20K.Split[kwargs["split"]]
    elif name == "CocoCaptions":
        class_ = CocoCaptions
        if "split" in kwargs:
            kwargs["split"] = CocoCaptions.Split[kwargs["split"]]
    elif name == "NYU":
        class_ = NYU
        if "split" in kwargs:
            kwargs["split"] = NYU.Split[kwargs["split"]]
    else:
        raise ValueError(f'Unsupported dataset "{name}"')

    return class_, kwargs


def make_dataset(
    *,
    dataset_str: str,
    transform: Optional[Callable] = None,
    target_transform: Optional[Callable] = None,
    transforms: Optional[Callable] = None,
):
    """
    Creates a dataset with the specified parameters.

    Args:
        dataset_str: A dataset string description (e.g. ImageNet:split=TRAIN).
        transform: A transform to apply to images.
        target_transform: A transform to apply to targets.
        transforms: A transform to apply to both images and targets.

    Returns:
        The created dataset.
    """
    logger.info(f'using dataset: "{dataset_str}"')

    class_, kwargs = _parse_dataset_str(dataset_str)
    dataset = class_(transform=transform, target_transform=target_transform, transforms=transforms, **kwargs)

    logger.info(f"# of dataset samples: {len(dataset):,d}")

    # Aggregated datasets do not expose (yet) these attributes, so add them.
    if not hasattr(dataset, "transform"):
        dataset.transform = transform
    if not hasattr(dataset, "target_transform"):
        dataset.target_transform = target_transform
    if not hasattr(dataset, "transforms"):
        dataset.transforms = transforms

    return dataset


def _make_sampler(
    *,
    dataset,
    type: Optional[SamplerType] = None,
    shuffle: bool = False,
    seed: int = 0,
    size: int = -1,
    advance: int = 0,
) -> Optional[Sampler]:
    sample_count = len(dataset)

    if type == SamplerType.INFINITE:
        logger.info("sampler: infinite")
        if size > 0:
            raise ValueError("sampler size > 0 is invalid")
        return InfiniteSampler(
            sample_count=sample_count,
            shuffle=shuffle,
            seed=seed,
            advance=advance,
        )
    elif type in (SamplerType.SHARDED_INFINITE, SamplerType.SHARDED_INFINITE_NEW):
        logger.info("sampler: sharded infinite")
        if size > 0:
            raise ValueError("sampler size > 0 is invalid")
        use_new_shuffle_tensor_slice = type == SamplerType.SHARDED_INFINITE_NEW
        return ShardedInfiniteSampler(
            sample_count=sample_count,
            shuffle=shuffle,
            seed=seed,
            advance=advance,
            use_new_shuffle_tensor_slice=use_new_shuffle_tensor_slice,
        )
    elif type == SamplerType.EPOCH:
        logger.info("sampler: epoch")
        if advance > 0:
            raise NotImplementedError("sampler advance > 0 is not supported")
        size = size if size > 0 else sample_count
        logger.info(f"# of samples / epoch: {size:,d}")
        return EpochSampler(
            size=size,
            sample_count=sample_count,
            shuffle=shuffle,
            seed=seed,
        )
    elif type == SamplerType.DISTRIBUTED:
        logger.info("sampler: distributed")
        if size > 0:
            raise ValueError("sampler size > 0 is invalid")
        if advance > 0:
            raise ValueError("sampler advance > 0 is invalid")
        return torch.utils.data.DistributedSampler(
            dataset=dataset,
            shuffle=shuffle,
            seed=seed,
            drop_last=False,
        )

    logger.info("sampler: none")
    return None


T = TypeVar("T")


def make_data_loader(
    *,
    dataset,
    batch_size: int,
    num_workers: int,
    shuffle: bool = True,
    seed: int = 0,
    sampler_type: Optional[SamplerType] = SamplerType.INFINITE,
    sampler_size: int = -1,
    sampler_advance: int = 0,
    drop_last: bool = True,
    persistent_workers: bool = False,
    collate_fn: Optional[Callable[[List[T]], Any]] = None,
    worker_init_fn: Optional[Callable[[List[T]], Any]] = None,
):
    """
    Creates a data loader with the specified parameters.

    Args:
        dataset: A dataset (third party, LaViDa or WebDataset).
        batch_size: The size of batches to generate.
        num_workers: The number of workers to use.
        shuffle: Whether to shuffle samples.
        seed: The random seed to use.
        sampler_type: Which sampler to use: EPOCH, INFINITE, SHARDED_INFINITE, SHARDED_INFINITE_NEW, DISTRIBUTED or None.
        sampler_size: The number of images per epoch (when applicable) or -1 for the entire dataset.
        sampler_advance: How many samples to skip (when applicable).
        drop_last: Whether the last non-full batch of data should be dropped.
        persistent_workers: maintain the workers Dataset instances alive after a dataset has been consumed once.
        collate_fn: Function that performs batch collation
        worker_init_fn: Optional init function for each dataloader worker.
    """

    sampler = _make_sampler(
        dataset=dataset,
        type=sampler_type,
        shuffle=shuffle,
        seed=seed,
        size=sampler_size,
        advance=sampler_advance,
    )

    logger.info("using PyTorch data loader")
    data_loader = torch.utils.data.DataLoader(
        dataset,
        sampler=sampler,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=drop_last,
        persistent_workers=persistent_workers,
        collate_fn=collate_fn,
        worker_init_fn=worker_init_fn,
    )

    try:
        logger.info(f"# of batches: {len(data_loader):,d}")
    except TypeError:  # data loader has no length
        logger.info("infinite data loader")
    return data_loader
'''

# ============================================================================
# SOURCE: dinov3.data.masking
# ============================================================================
_SOURCES['dinov3.data.masking'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import math
import random

import numpy as np


class MaskingGenerator:
    def __init__(
        self,
        input_size,
        num_masking_patches=None,
        min_num_patches=4,
        max_num_patches=None,
        min_aspect=0.3,
        max_aspect=None,
    ):
        if not isinstance(input_size, tuple):
            input_size = (input_size,) * 2
        self.height, self.width = input_size

        self.num_patches = self.height * self.width
        self.num_masking_patches = num_masking_patches

        self.min_num_patches = min_num_patches
        self.max_num_patches = num_masking_patches if max_num_patches is None else max_num_patches

        max_aspect = max_aspect or 1 / min_aspect
        self.log_aspect_ratio = (math.log(min_aspect), math.log(max_aspect))

    def __repr__(self):
        repr_str = "Generator(%d, %d -> [%d ~ %d], max = %d, %.3f ~ %.3f)" % (
            self.height,
            self.width,
            self.min_num_patches,
            self.max_num_patches,
            self.num_masking_patches,
            self.log_aspect_ratio[0],
            self.log_aspect_ratio[1],
        )
        return repr_str

    def get_shape(self):
        return self.height, self.width

    def _mask(self, mask, max_mask_patches):
        delta = 0
        for _ in range(10):
            target_area = random.uniform(self.min_num_patches, max_mask_patches)
            aspect_ratio = math.exp(random.uniform(*self.log_aspect_ratio))
            h = int(round(math.sqrt(target_area * aspect_ratio)))
            w = int(round(math.sqrt(target_area / aspect_ratio)))
            if w < self.width and h < self.height:
                top = random.randint(0, self.height - h)
                left = random.randint(0, self.width - w)

                num_masked = mask[top : top + h, left : left + w].sum()
                # Overlap
                if 0 < h * w - num_masked <= max_mask_patches:
                    for i in range(top, top + h):
                        for j in range(left, left + w):
                            if mask[i, j] == 0:
                                mask[i, j] = 1
                                delta += 1

                if delta > 0:
                    break
        return delta

    def __call__(self, num_masking_patches=0):
        mask = np.zeros(shape=self.get_shape(), dtype=bool)
        mask_count = 0
        while mask_count < num_masking_patches:
            max_mask_patches = num_masking_patches - mask_count
            max_mask_patches = min(max_mask_patches, self.max_num_patches)

            delta = self._mask(mask, max_mask_patches)
            if delta == 0:
                break
            else:
                mask_count += delta

        return self.complete_mask_randomly(mask, num_masking_patches)

    def complete_mask_randomly(self, mask, num_masking_patches):
        shape = mask.shape
        m2 = mask.flatten()
        to_add = np.random.choice(np.where(~m2)[0], size=num_masking_patches - m2.sum(), replace=False)
        m2[to_add] = True
        return m2.reshape(shape)
'''

# ============================================================================
# SOURCE: dinov3.data.meta_loaders
# ============================================================================
_SOURCES['dinov3.data.meta_loaders'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import logging
from typing import Any, Iterable, Iterator, List, Tuple, TypeVar

import numpy as np

logger = logging.getLogger("dinov3")
Loader = Iterable[List[Any]]
T = TypeVar("T")


class CombinedDataLoader:
    """
    Combines data loaders using the provided sampling ratios
    """

    GLOBAL_HOMOGENEOUS = 0
    LOCAL_HOMOGENEOUS = 1

    def __init__(
        self,
        loaders_with_ratios: Iterable[Tuple[Loader, float]],
        batch_size: int,
        combining_mode: int = 1,
        seed: int = 65537,
        name: str = None,
        logging_period: int = 100,
    ):
        if combining_mode not in [self.GLOBAL_HOMOGENEOUS, self.LOCAL_HOMOGENEOUS]:
            raise ValueError(f"Unsupported value of combining_mode ({combining_mode})")
        loaders, ratios = zip(*loaders_with_ratios)
        assert np.all([loader.batch_size == batch_size for loader in loaders]), (
            f"All individual loaders must have the same batch size to the combined data loader for combining_mode={combining_mode}"
        )
        self.loaders = loaders
        self.ratios = ratios
        self.batch_size = batch_size
        self.combining_mode = combining_mode
        self.initial_seed = seed
        self.name = name if name is not None else ""
        self.logging_period = logging_period
        if combining_mode == self.GLOBAL_HOMOGENEOUS:
            logger.info(f"Initialize CDL {self.name} with seed={seed}")
            self.seed = seed
            self.rng = np.random.default_rng(seed=seed)
        else:
            logger.info(f"Initialize CDL {self.name} with random seed")
            self.seed = 0
            self.rng = np.random.default_rng()
        self.loader_count = np.zeros(len(self.loaders))

    def homogeneous_iterator(self) -> Iterator[List[Any]]:
        iteration = 0
        iters = [iter(loader) for loader in self.loaders]
        while True:
            iteration += 1
            try:
                idx = self.rng.choice(len(self.loaders), p=self.ratios)
                self.loader_count[idx] += 1
                if iteration % self.logging_period == 0:
                    logger.info(f"Empirical ratios: CDL {self.name} {self.loader_count / self.loader_count.sum()}")
                yield next(iters[idx])
            except StopIteration:
                break

    def heterogeneous_iterator(self) -> Iterator[List[Any]]:
        pass

    def __iter__(self) -> Iterator[List[Any]]:
        if self.combining_mode in [self.GLOBAL_HOMOGENEOUS, self.LOCAL_HOMOGENEOUS]:
            logger.info(f"Using homogeneous iterator for CDL {self.name}")
            return self.homogeneous_iterator()
        else:
            raise ValueError(f"Unsupported value of combining_mode ({self.combining_mode})")
'''

# ============================================================================
# SOURCE: dinov3.data.samplers
# ============================================================================
_SOURCES['dinov3.data.samplers'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import itertools
import warnings
from typing import Any, Optional

import numpy as np
import torch
from torch.utils.data.sampler import Sampler

from dinov3.distributed import get_rank, get_world_size


class EpochSampler(Sampler):
    def __init__(
        self,
        *,
        size: int,
        sample_count: int,
        shuffle: bool = False,
        seed: int = 0,
        start: Optional[int] = None,
        step: Optional[int] = None,
    ):
        self._size = size
        self._sample_count = sample_count
        self._shuffle = shuffle
        self._seed = seed
        self._start = get_rank() if start is None else start
        self._step = get_world_size() if step is None else step
        self._epoch = 0

    def __iter__(self):
        count = (self._size + self._sample_count - 1) // self._sample_count
        tiled_indices = np.tile(np.arange(self._sample_count), count)
        if self._shuffle:
            seed = self._seed * self._epoch if self._seed != 0 else self._epoch
            rng = np.random.default_rng(seed)
            iterable = rng.choice(tiled_indices, self._size, replace=False)
        else:
            iterable = tiled_indices[: self._size]

        yield from itertools.islice(iterable, self._start, None, self._step)

    def __len__(self):
        return (self._size - self._start + self._step - 1) // self._step

    def set_epoch(self, epoch):
        self._epoch = epoch


def _get_numpy_dtype(size: int) -> Any:
    return np.int32 if size <= 2**31 else np.int64


def _get_torch_dtype(size: int) -> Any:
    return torch.int32 if size <= 2**31 else torch.int64


def _generate_randperm_indices(*, size: int, generator: torch.Generator):
    """Generate the indices of a random permutation."""
    dtype = _get_torch_dtype(size)
    # This is actually matching PyTorch's CPU implementation, see: https://github.com/pytorch/pytorch/blob/master/aten/src/ATen/native/TensorFactories.cpp#L900-L921
    perm = torch.arange(size, dtype=dtype)
    for i in range(size):
        j = torch.randint(i, size, size=(1,), generator=generator).item()

        # Always swap even if no-op
        value = perm[j].item()
        perm[j] = perm[i].item()
        perm[i] = value
        yield value


class InfiniteSampler(Sampler):
    def __init__(
        self,
        *,
        sample_count: int,
        shuffle: bool = False,
        seed: int = 0,
        start: Optional[int] = None,
        step: Optional[int] = None,
        advance: int = 0,
    ):
        self._sample_count = sample_count
        self._seed = seed
        self._shuffle = shuffle
        self._start = get_rank() if start is None else start
        self._step = get_world_size() if step is None else step
        self._advance = advance

    def __iter__(self):
        if self._shuffle:
            iterator = self._shuffled_iterator()
        else:
            iterator = self._iterator()

        yield from itertools.islice(iterator, self._advance, None)

    def _iterator(self):
        assert not self._shuffle

        while True:
            iterable = range(self._sample_count)
            yield from itertools.islice(iterable, self._start, None, self._step)

    def _shuffled_iterator(self):
        assert self._shuffle

        # Instantiate a generator here (rather than in the ctor) to keep the class
        # picklable (requirement of mp.spawn)
        generator = torch.Generator().manual_seed(self._seed)

        while True:
            iterable = _generate_randperm_indices(size=self._sample_count, generator=generator)
            yield from itertools.islice(iterable, self._start, None, self._step)


# The following function is somewhat equivalent to _new_shuffle_tensor_slice below,
# but avoids a full in-place random permutation generation.
def _shuffle_tensor_slice(
    *, tensor: torch.Tensor, start: int = 0, step: int = 1, generator: torch.Generator
) -> np.ndarray:
    stop = len(tensor)
    count = stop // step
    drop_count = stop - step * count
    if drop_count:
        warnings.warn(f"# of dropped samples: {drop_count}", stacklevel=1)

    dtype = _get_numpy_dtype(stop)
    result = np.empty(count, dtype=dtype)

    for i in range(count):
        j = torch.randint(0, i + 1, size=(1,), generator=generator).item() if i > 0 else 0

        result[i] = result[j]
        result[j] = tensor[start + i * step].item()

    return result


def _new_shuffle_tensor_slice(
    *, tensor: torch.Tensor, start: int = 0, step: int = 1, generator: torch.Generator
) -> np.ndarray:
    stop = len(tensor)
    count = stop // step
    dtype = torch.int64  # Needed for using randperm result as indices
    count = stop // step
    drop_count = stop - step * count
    if drop_count:
        warnings.warn(f"# of dropped samples: {drop_count}", stacklevel=1)
    indices = torch.randperm(count, dtype=dtype, generator=generator)
    return tensor[start::step][indices].numpy()


def _make_seed(seed: int, start: int, iter_count: int) -> int:
    # NOTE: Tried a few variants (including iter_count << 32), this one worked best.
    return seed + start + (iter_count << 24)


class ShardedInfiniteSampler(Sampler):
    def __init__(
        self,
        *,
        sample_count: int,
        shuffle: bool = False,
        seed: int = 0,
        start: Optional[int] = None,
        step: Optional[int] = None,
        advance: int = 0,
        use_new_shuffle_tensor_slice: bool = False,
    ):
        self._sample_count = sample_count
        self._seed = seed
        self._shuffle = shuffle
        self._start = get_rank() if start is None else start
        self._step = get_world_size() if step is None else step
        self._advance = advance
        self._iter_count = 0
        self._shuffle_tensor_slice_fn = (
            _new_shuffle_tensor_slice if use_new_shuffle_tensor_slice else _shuffle_tensor_slice
        )

    def __iter__(self):
        iter_count = self._advance // self._sample_count
        if iter_count > 0:
            self._advance -= iter_count * self._sample_count
            self._iter_count += iter_count

        if self._shuffle:
            iterator = self._shuffled_iterator()
        else:
            iterator = self._iterator()

        yield from itertools.islice(iterator, self._advance, None)

    def _iterator(self):
        assert not self._shuffle

        while True:
            iterable = range(self._sample_count)
            yield from itertools.islice(iterable, self._start, None, self._step)

    def _shuffled_iterator(self):
        assert self._shuffle

        # Instantiate a generator here (rather than in the ctor) to be keep the class
        # picklable (requirement of mp.spawn)
        generator = torch.Generator()

        # Always shuffle everything first
        generator.manual_seed(self._seed)
        dtype = _get_torch_dtype(self._sample_count)
        perm = torch.randperm(self._sample_count, dtype=dtype, generator=generator)

        while True:
            # Re-seed on each iteration to allow skipping whole permutations
            seed = _make_seed(self._seed, self._start, self._iter_count)
            generator.manual_seed(seed)

            iterable = self._shuffle_tensor_slice_fn(
                tensor=perm, start=self._start, step=self._step, generator=generator
            )
            yield from iterable
            self._iter_count += 1
'''

# ============================================================================
# SOURCE: dinov3.data.transforms
# ============================================================================
_SOURCES['dinov3.data.transforms'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import logging
from typing import Sequence

import torch
from torchvision.transforms import v2

logger = logging.getLogger("dinov3")


def make_interpolation_mode(mode_str: str) -> v2.InterpolationMode:
    return {mode.value: mode for mode in v2.InterpolationMode}[mode_str]


class GaussianBlur(v2.RandomApply):
    """
    Apply Gaussian Blur to the PIL image.
    """

    def __init__(self, *, p: float = 0.5, radius_min: float = 0.1, radius_max: float = 2.0):
        # NOTE: torchvision is applying 1 - probability to return the original image
        keep_p = 1 - p
        transform = v2.GaussianBlur(kernel_size=9, sigma=(radius_min, radius_max))
        super().__init__(transforms=[transform], p=keep_p)


# Use timm's names
IMAGENET_DEFAULT_MEAN = (0.485, 0.456, 0.406)
IMAGENET_DEFAULT_STD = (0.229, 0.224, 0.225)

CROP_DEFAULT_SIZE = 224
RESIZE_DEFAULT_SIZE = int(256 * CROP_DEFAULT_SIZE / 224)


def make_normalize_transform(
    mean: Sequence[float] = IMAGENET_DEFAULT_MEAN,
    std: Sequence[float] = IMAGENET_DEFAULT_STD,
) -> v2.Normalize:
    return v2.Normalize(mean=mean, std=std)


def make_base_transform(
    mean: Sequence[float] = IMAGENET_DEFAULT_MEAN,
    std: Sequence[float] = IMAGENET_DEFAULT_STD,
) -> v2.Normalize:
    return v2.Compose(
        [
            v2.ToDtype(torch.float32, scale=True),
            make_normalize_transform(mean=mean, std=std),
        ]
    )


# This roughly matches torchvision's preset for classification training:
#   https://github.com/pytorch/vision/blob/main/references/classification/presets.py#L6-L44
def make_classification_train_transform(
    *,
    crop_size: int = CROP_DEFAULT_SIZE,
    interpolation=v2.InterpolationMode.BICUBIC,
    hflip_prob: float = 0.5,
    mean: Sequence[float] = IMAGENET_DEFAULT_MEAN,
    std: Sequence[float] = IMAGENET_DEFAULT_STD,
):
    transforms_list = [v2.ToImage(), v2.RandomResizedCrop(crop_size, interpolation=interpolation)]
    if hflip_prob > 0.0:
        transforms_list.append(v2.RandomHorizontalFlip(hflip_prob))
    transforms_list.append(make_base_transform(mean, std))
    transform = v2.Compose(transforms_list)
    logger.info(f"Built classification train transform\n{transform}")
    return transform


def make_resize_transform(
    *,
    resize_size: int,
    resize_square: bool = False,
    resize_large_side: bool = False,  # Set the larger side to resize_size instead of the smaller
    interpolation: v2.InterpolationMode = v2.InterpolationMode.BICUBIC,
):
    assert not (resize_square and resize_large_side), "These two options can not be set together"
    if resize_square:
        logger.info("resizing image as a square")
        size = (resize_size, resize_size)
        transform = v2.Resize(size=size, interpolation=interpolation)
        return transform
    elif resize_large_side:
        logger.info("resizing based on large side")
        transform = v2.Resize(size=None, max_size=resize_size, interpolation=interpolation)
        return transform
    else:
        transform = v2.Resize(resize_size, interpolation=interpolation)
        return transform


# Derived from make_classification_eval_transform() with more control over resize and crop
def make_eval_transform(
    *,
    resize_size: int = RESIZE_DEFAULT_SIZE,
    crop_size: int = CROP_DEFAULT_SIZE,
    resize_square: bool = False,
    resize_large_side: bool = False,  # Set the larger side to resize_size instead of the smaller
    interpolation: v2.InterpolationMode = v2.InterpolationMode.BICUBIC,
    mean: Sequence[float] = IMAGENET_DEFAULT_MEAN,
    std: Sequence[float] = IMAGENET_DEFAULT_STD,
) -> v2.Compose:
    transforms_list = [v2.ToImage()]
    resize_transform = make_resize_transform(
        resize_size=resize_size,
        resize_square=resize_square,
        resize_large_side=resize_large_side,
        interpolation=interpolation,
    )
    transforms_list.append(resize_transform)
    if crop_size:
        transforms_list.append(v2.CenterCrop(crop_size))
    transforms_list.append(make_base_transform(mean, std))
    transform = v2.Compose(transforms_list)
    logger.info(f"Built eval transform\n{transform}")
    return transform


# This matches (roughly) torchvision's preset for classification evaluation:
#   https://github.com/pytorch/vision/blob/main/references/classification/presets.py#L47-L69
def make_classification_eval_transform(
    *,
    resize_size: int = RESIZE_DEFAULT_SIZE,
    crop_size: int = CROP_DEFAULT_SIZE,
    interpolation=v2.InterpolationMode.BICUBIC,
    mean: Sequence[float] = IMAGENET_DEFAULT_MEAN,
    std: Sequence[float] = IMAGENET_DEFAULT_STD,
) -> v2.Compose:
    return make_eval_transform(
        resize_size=resize_size,
        crop_size=crop_size,
        interpolation=interpolation,
        mean=mean,
        std=std,
        resize_square=False,
        resize_large_side=False,
    )


def voc2007_classification_target_transform(label, n_categories=20):
    one_hot = torch.zeros(n_categories, dtype=int)
    for instance in label.instances:
        one_hot[instance.category_id] = True
    return one_hot


def imaterialist_classification_target_transform(label, n_categories=294):
    one_hot = torch.zeros(n_categories, dtype=int)
    one_hot[label.attributes] = True
    return one_hot


def get_target_transform(dataset_str):
    if "VOC2007" in dataset_str:
        return voc2007_classification_target_transform
    elif "IMaterialist" in dataset_str:
        return imaterialist_classification_target_transform
    return None
'''

# ============================================================================
# SOURCE: dinov3.distributed
# ============================================================================
_SOURCES['dinov3.distributed'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

# isort: skip_file
from .torch_distributed_wrapper import (
    disable_distributed as disable,
    enable_distributed as enable,
    get_default_process_group,
    get_process_subgroup,
    get_rank,
    get_subgroup_rank,
    get_subgroup_size,
    get_world_size,
    is_distributed_enabled as is_enabled,
    is_main_process,
    is_subgroup_main_process,
    new_subgroups,
    save_in_main_process,
    TorchDistributedEnvironment,
)

from .torch_distributed_primitives import gather_all_tensors, reduce_dict
'''
_PACKAGES.add('dinov3.distributed')

# ============================================================================
# SOURCE: dinov3.distributed.torch_distributed_primitives
# ============================================================================
_SOURCES['dinov3.distributed.torch_distributed_primitives'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

from typing import Any, Dict, List, Optional

import torch
import torch.distributed as dist
from torch.nn import functional as F

from .torch_distributed_wrapper import get_default_process_group, get_world_size


def reduce_dict(input_dict: Dict[Any, torch.Tensor], average: bool = True) -> Dict[Any, torch.Tensor]:
    """
    Reduce the values in the dictionary from all processes so that all processes
    have the averaged results. Returns a dictionary with the same fields as
    the input dictionary, after reduction.

    Args:
        input_dict (dict): all the values will be reduced
        average (bool): whether to do average or sum
    """
    world_size = get_world_size()
    if world_size <= 1:
        return input_dict
    with torch.no_grad():
        names = []
        values = []
        # Sort the keys so that they are consistent across processes
        for k in sorted(input_dict.keys()):
            names.append(k)
            values.append(input_dict[k])
        stacked_values = torch.stack(values, dim=0)
        dist.all_reduce(stacked_values)
        if average:
            stacked_values /= world_size
        reduced_dict = {k: v for k, v in zip(names, stacked_values)}
    return reduced_dict


def _simple_gather_all_tensors(result: torch.Tensor, group: Any, world_size: int) -> List[torch.Tensor]:
    gathered_result = [torch.zeros_like(result) for _ in range(world_size)]
    dist.all_gather(gathered_result, result, group)
    return gathered_result


def gather_all_tensors(result: torch.Tensor, group: Optional[Any] = None) -> List[torch.Tensor]:
    """
    Copied from https://github.com/Lightning-AI/torchmetrics/blob/master/src/torchmetrics/utilities/distributed.py
    Gather all tensors from several ddp processes onto a list that is broadcasted to all processes.

    Works on tensors that have the same number of dimensions, but where each dimension may differ. In this case
    tensors are padded, gathered and then trimmed to secure equal workload for all processes.

    Args:
        result: the value to sync
        group: the process group to gather results from. Defaults to all processes (world)

    Return:
        list with size equal to the process group where element i corresponds to result tensor from process i
    """
    if group is None:
        group = get_default_process_group()

    # convert tensors to contiguous format
    result = result.contiguous()

    world_size = get_world_size()
    dist.barrier(group=group)

    # if the tensor is scalar, things are easy
    if result.ndim == 0:
        return _simple_gather_all_tensors(result, group, world_size)

    # 1. Gather sizes of all tensors
    local_size = torch.tensor(result.shape, device=result.device)
    local_sizes = [torch.zeros_like(local_size) for _ in range(world_size)]
    dist.all_gather(local_sizes, local_size, group=group)
    max_size = torch.stack(local_sizes).max(dim=0).values
    all_sizes_equal = all(all(ls == max_size) for ls in local_sizes)

    # 2. If shapes are all the same, then do a simple gather:
    if all_sizes_equal:
        return _simple_gather_all_tensors(result, group, world_size)

    # 3. If not, we need to pad each local tensor to maximum size, gather and then truncate
    pad_dims = []
    pad_by = (max_size - local_size).detach().cpu()
    for val in reversed(pad_by):
        pad_dims.append(0)
        pad_dims.append(val.item())
    result_padded = F.pad(result, pad_dims)
    gathered_result = [torch.zeros_like(result_padded) for _ in range(world_size)]
    dist.all_gather(gathered_result, result_padded, group)
    for idx, item_size in enumerate(local_sizes):
        slice_param = [slice(dim_size) for dim_size in item_size]
        gathered_result[idx] = gathered_result[idx][slice_param]
    return gathered_result
'''

# ============================================================================
# SOURCE: dinov3.distributed.torch_distributed_wrapper
# ============================================================================
_SOURCES['dinov3.distributed.torch_distributed_wrapper'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import logging
import os
import random
import socket
import subprocess
from datetime import timedelta
from enum import Enum
from typing import List, Sequence

import torch
import torch.distributed as dist

logger = logging.getLogger("dinov3")

_DEFAULT_PROCESS_GROUP = None
_PROCESS_SUBGROUP = None
_BUILTIN_PRINT = None


def is_distributed_enabled() -> bool:
    """
    Returns:
        True if distributed training is enabled.
    """
    return dist.is_available() and dist.is_initialized()


def get_rank(group=None) -> int:
    """
    Returns:
        The rank of the current process within the specified process group.
    """
    if not is_distributed_enabled():
        return 0
    return dist.get_rank(group=group)


def get_world_size(group=None) -> int:
    """
    Returns:
        The number of processes in the specified process group.
    """
    if not is_distributed_enabled():
        return 1
    return dist.get_world_size(group=group)


def is_main_process(group=None) -> bool:
    """
    Returns:
        True if the current process is the main one in the specified process group.
    """
    return get_rank(group) == 0


def save_in_main_process(*args, **kwargs) -> None:
    """Utility function to save only from the main process."""
    group = kwargs.pop("group", None)
    if not is_main_process(group):
        return
    torch.save(*args, **kwargs)


def _restrict_print_to_main_process() -> None:
    """This function disables printing when not in the main process."""
    import builtins as __builtin__

    global _BUILTIN_PRINT
    _BUILTIN_PRINT = __builtin__.print

    def print(*args, **kwargs):
        force = kwargs.pop("force", False)
        if is_main_process() or force:
            _BUILTIN_PRINT(*args, **kwargs)

    __builtin__.print = print


def _get_master_port(seed: int = 0) -> int:
    MIN_MASTER_PORT, MAX_MASTER_PORT = (20_000, 60_000)

    master_port_str = os.environ.get("MASTER_PORT")
    if master_port_str is None:
        rng = random.Random(seed)
        return rng.randint(MIN_MASTER_PORT, MAX_MASTER_PORT)

    return int(master_port_str)


def _get_available_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        # A "" host address means INADDR_ANY i.e. binding to all interfaces.
        # Note this is not compatible with IPv6.
        s.bind(("", 0))
        port = s.getsockname()[1]
        return port


def _parse_slurm_node_list(s: str) -> List[str]:
    return subprocess.check_output(["scontrol", "show", "hostnames", s], text=True).splitlines()


class JobType(Enum):
    TORCHELASTIC = "TorchElastic"
    SLURM = "Slurm"
    MANUAL = "manual"


class TorchDistributedEnvironment:
    """
    Helper class to get (and set) distributed job information from the
    environment. Identifies and supports (in this order):
    - TorchElastic,
    - Slurm,
    - Manual launch (single-node).
    """

    def __init__(self):
        if "TORCHELASTIC_RUN_ID" in os.environ:
            # TorchElastic job created with torchrun
            self.job_id = os.environ["TORCHELASTIC_RUN_ID"]
            self.job_type = JobType.TORCHELASTIC

            self.master_addr = os.environ["MASTER_ADDR"]
            self.master_port = int(os.environ["MASTER_PORT"])
            self.rank = int(os.environ["RANK"])
            self.world_size = int(os.environ["WORLD_SIZE"])
            self.local_rank = int(os.environ["LOCAL_RANK"])
            self.local_world_size = int(os.environ["LOCAL_WORLD_SIZE"])
        elif "SLURM_JOB_ID" in os.environ:
            # Slurm job created with sbatch, submitit, etc...
            self.job_id = int(os.environ["SLURM_JOB_ID"])
            self.job_type = JobType.SLURM

            node_count = int(os.environ["SLURM_JOB_NUM_NODES"])
            nodes = _parse_slurm_node_list(os.environ["SLURM_JOB_NODELIST"])
            assert len(nodes) == node_count

            self.master_addr = nodes[0]
            self.master_port = _get_master_port(seed=self.job_id)
            self.rank = int(os.environ["SLURM_PROCID"])
            self.world_size = int(os.environ["SLURM_NTASKS"])
            self.local_rank = int(os.environ["SLURM_LOCALID"])
            self.local_world_size = self.world_size // node_count
        else:
            # Single node and single job launched manually
            self.job_id = None
            self.job_type = JobType.MANUAL

            self.master_addr = "127.0.0.1"
            self.master_port = _get_available_port()
            self.rank = 0
            self.world_size = 1
            self.local_rank = 0
            self.local_world_size = 1

        assert self.rank < self.world_size
        assert self.local_rank < self.local_world_size

    def export(
        self,
        *,
        overwrite: bool,
        nccl_async_error_handling: bool = False,
    ) -> "TorchDistributedEnvironment":
        # See the "Environment variable initialization" section from
        # https://pytorch.org/docs/stable/distributed.html for the complete list of
        # environment variables required for the env:// initialization method.
        env_vars = {
            "MASTER_ADDR": self.master_addr,
            "MASTER_PORT": str(self.master_port),
            "RANK": str(self.rank),
            "WORLD_SIZE": str(self.world_size),
            "LOCAL_RANK": str(self.local_rank),
            "LOCAL_WORLD_SIZE": str(self.local_world_size),
        }
        if nccl_async_error_handling:
            env_vars.update(
                {
                    "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",  # "TORCH_" prefix added in PyTorch 2.2
                }
            )

        if not overwrite:
            for k, v in env_vars.items():
                # Only check for difference with preset environment variables
                if k not in os.environ:
                    continue
                if os.environ[k] == v:
                    continue
                raise RuntimeError(f"Cannot export environment variables as {k} is already set")

        os.environ.update(env_vars)
        return self

    @property
    def is_main_process(self) -> bool:
        return self.rank == 0

    def __str__(self):
        return (
            f"{self.job_type.value} job "
            + (f"({self.job_id}) " if self.job_id else "")
            + f"using {self.master_addr}:{self.master_port} "  # noqa: E231
            f"(rank={self.rank}, world size={self.world_size})"
        )

    def __repr__(self):
        return (
            f"{self.__class__.__name__}("
            f"master_addr={self.master_addr},"  # noqa: E231
            f"master_port={self.master_port},"  # noqa: E231
            f"rank={self.rank},"  # noqa: E231
            f"world_size={self.world_size},"  # noqa: E231
            f"local_rank={self.local_rank},"  # noqa: E231
            f"local_world_size={self.local_world_size}"
            ")"
        )


def enable_distributed(
    *,
    set_cuda_current_device: bool = True,
    overwrite: bool = False,
    nccl_async_error_handling: bool = False,
    restrict_print_to_main_process: bool = True,
    timeout: timedelta | None = None,
):
    """Enable distributed mode.

    Args:
        set_cuda_current_device: If True, call torch.cuda.set_device() to set the
            current PyTorch CUDA device to the one matching the local rank.
        overwrite: If True, overwrites already set variables. Else fails.
        nccl_async_error_handling: Enables NCCL asynchronous error handling. As a
            side effect, this enables timing out PyTorch distributed operations
            after a default 30 minutes delay).
        restrict_print_to_main_process: If True, the print function of non-main processes
            (ie rank>0) is disabled. Use print(..., force=True) to print anyway.
            If False, nothing is changed and all processes can print as usual.
        timeout: Timeout for operations executed against the process group.
            Default value is 10 minutes for NCCL and 30 minutes for other backends.
    """
    global _DEFAULT_PROCESS_GROUP

    if _DEFAULT_PROCESS_GROUP is not None:
        raise RuntimeError("Distributed mode has already been enabled")

    torch_env = TorchDistributedEnvironment()
    logger.info(f"PyTorch distributed environment: {torch_env}")
    torch_env.export(
        overwrite=overwrite,
        nccl_async_error_handling=nccl_async_error_handling,
    )

    if set_cuda_current_device:
        torch.cuda.set_device(torch_env.local_rank)

    dist.init_process_group(backend="nccl", timeout=timeout)
    dist.barrier()

    if restrict_print_to_main_process:
        _restrict_print_to_main_process()

    # Finalize setup
    _DEFAULT_PROCESS_GROUP = torch.distributed.group.WORLD


def get_default_process_group():
    return _DEFAULT_PROCESS_GROUP


def disable_distributed() -> None:
    global _BUILTIN_PRINT
    if _BUILTIN_PRINT is not None:
        import builtins as __builtin__

        __builtin__.print = _BUILTIN_PRINT

    global _PROCESS_SUBGROUP
    # checking here because get_process_subgroup can return _DEFAULT_PROCESS_GROUP
    if _PROCESS_SUBGROUP is not None:
        torch.distributed.destroy_process_group(_PROCESS_SUBGROUP)
        _PROCESS_SUBGROUP = None

    global _DEFAULT_PROCESS_GROUP
    if _DEFAULT_PROCESS_GROUP is not None:  # not initialized
        torch.distributed.destroy_process_group(_DEFAULT_PROCESS_GROUP)
        _DEFAULT_PROCESS_GROUP = None


def new_subgroups(all_subgroup_ranks: Sequence[Sequence[int]]):
    """Create new process subgroups according to the provided specification.

    Args:
       all_subgroup_ranks: a sequence of rank sequences (first rank, ..., last rank),
           one for each process subgroup. Example: ((0, 1), (2, 3), (4, 5, 6, 7)).

    Note:
       This is similar to the (non-documented) new_subgroups_by_enumeration().
       This should be called once (and not sequentially) to create all subgroups.
    """
    all_ranks = tuple(rank for subgroup_ranks in all_subgroup_ranks for rank in subgroup_ranks)
    rank = get_rank()
    assert len(all_ranks) == len(set(all_ranks))
    assert rank in all_ranks

    global _PROCESS_SUBGROUP
    assert _PROCESS_SUBGROUP is None

    for subgroup_ranks in all_subgroup_ranks:
        subgroup = torch.distributed.new_group(subgroup_ranks)
        if rank in subgroup_ranks:
            _PROCESS_SUBGROUP = subgroup


def get_process_subgroup():
    """
    Returns:
        The process subgroup of this rank (or None).
    """
    return _PROCESS_SUBGROUP or _DEFAULT_PROCESS_GROUP


def get_subgroup_rank() -> int:
    """
    Returns:
        The rank of the current process within its process subgroup.
    """
    return get_rank(group=get_process_subgroup())


def get_subgroup_size() -> int:
    """
    Returns:
        The number of processes in the process subgroup
    """
    return get_world_size(group=get_process_subgroup())


def is_subgroup_main_process() -> bool:
    """
    Returns:
        True if the current process is the main one within its process subgroup.
    """
    return get_rank(group=get_process_subgroup()) == 0
'''

# ============================================================================
# SOURCE: dinov3.eval
# ============================================================================
_SOURCES['dinov3.eval'] = r''''''
_PACKAGES.add('dinov3.eval')

# ============================================================================
# SOURCE: dinov3.eval.accumulators
# ============================================================================
_SOURCES['dinov3.eval.accumulators'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import logging
from collections import defaultdict
from typing import Dict, List, Optional

import torch
from torch import Tensor

from dinov3.distributed import gather_all_tensors  # Gathers tensors of different sizes

logger = logging.getLogger("dinov3")


def _cat_and_gather_tensor_list(tensor_list: List[Tensor]) -> Tensor:
    local_cat = torch.cat(tensor_list)
    return torch.cat(gather_all_tensors(local_cat))


class Accumulator:
    def __init__(self) -> None:
        pass

    def update(self, preds: Tensor, target: Tensor, index: Tensor) -> None:
        raise NotImplementedError

    def accumulate(self) -> Optional[Dict[str, Tensor]]:
        raise NotImplementedError


class NoOpAccumulator(Accumulator):
    def __init__(self) -> None:
        pass

    def update(self, preds: Tensor, target: Tensor, index: Tensor) -> None:
        pass

    def accumulate(self) -> None:
        return None


class ResultsAccumulator(Accumulator):
    """
    Accumulate predictions and targets across processes
    """

    def __init__(self) -> None:
        self._local_values: Dict[str, List[Tensor]] = defaultdict(list)
        self._gathered_values: Dict[str, Tensor] = {}
        self._gathered = False

    def update(self, preds: Tensor, target: Tensor, index: Tensor) -> None:
        assert len(preds) == len(target) == len(index)
        assert not self._gathered, "Tensors have already been gathered in this helper"
        self._local_values["preds"].append(preds)
        self._local_values["target"].append(target)
        self._local_values["index"].append(index)
        self._gathered = False

    def _gather_tensors(self):
        for k, tensor_list in self._local_values.items():
            self._gathered_values[k] = _cat_and_gather_tensor_list(tensor_list)
        self._gathered = True

    def accumulate(self) -> Dict[str, Tensor]:
        if not self._gathered:
            self._gather_tensors()
        preds, target, index = [self._gathered_values[k] for k in ["preds", "target", "index"]]
        assert len(preds) == len(target) == len(index) and index.min() == 0
        preds_ordered = torch.zeros((index.max() + 1, *preds.shape[1:]), dtype=preds.dtype, device=preds.device)
        preds_ordered[index] = preds
        target_ordered = torch.zeros((index.max() + 1, *target.shape[1:]), dtype=target.dtype, device=target.device)
        target_ordered[index] = target
        return {"preds": preds_ordered, "target": target_ordered}
'''

# ============================================================================
# SOURCE: dinov3.eval.segmentation
# ============================================================================
_SOURCES['dinov3.eval.segmentation'] = r''''''
_PACKAGES.add('dinov3.eval.segmentation')

# ============================================================================
# SOURCE: dinov3.eval.segmentation.models
# ============================================================================
_SOURCES['dinov3.eval.segmentation.models'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

from enum import Enum
from functools import partial

import torch

from dinov3.eval.segmentation.models.backbone.dinov3_adapter import DINOv3_Adapter
from dinov3.eval.segmentation.models.heads.linear_head import LinearHead
from dinov3.eval.segmentation.models.heads.mask2former_head import Mask2FormerHead
from dinov3.eval.utils import ModelWithIntermediateLayers


class BackboneLayersSet(Enum):
    """
    Set of intermediate layers to take from the backbone.
    """

    LAST = "LAST"  # extracting only the last layer
    FOUR_LAST = "FOUR_LAST"  # extracting the four last layers
    FOUR_EVEN_INTERVALS = "FOUR_EVEN_INTERVALS"  # extracting outputs every 1/4 of the total number of blocks


def _get_backbone_out_indices(
    model: torch.nn.Module,
    backbone_out_layers: BackboneLayersSet = BackboneLayersSet.FOUR_EVEN_INTERVALS,
):
    """
    Get indices for output layers of the ViT backbone. For now there are 3 options available:
    BackboneLayersSet.LAST : only extract the last layer, used in segmentation tasks with a bn head.
    BackboneLayersSet.FOUR_EVEN_INTERVALS : extract outputs every 1/4 of the total number of blocks
    Reference outputs in 'FOUR_EVEN_INTERVALS' mode :
    ViT/S (12 blocks): [2, 5, 8, 11]
    ViT/B (12 blocks): [2, 5, 8, 11]
    ViT/L (24 blocks): [5, 11, 17, 23] (classic), [4, 11, 17, 23] (used in the paper)
    ViT/g (40 blocks): [9, 19, 29, 39]
    """
    n_blocks = getattr(model, "n_blocks", 1)
    if backbone_out_layers == BackboneLayersSet.LAST:
        out_indices = [n_blocks - 1]
    elif backbone_out_layers == BackboneLayersSet.FOUR_LAST:
        out_indices = [i for i in range(n_blocks - 4, n_blocks)]
    elif backbone_out_layers == BackboneLayersSet.FOUR_EVEN_INTERVALS:
        # Take indices that were used in the paper (for ViT/L only)
        if n_blocks == 24:
            out_indices = [4, 11, 17, 23]
        else:
            out_indices = [i * (n_blocks // 4) - 1 for i in range(1, 5)]
    assert all([out_index < n_blocks for out_index in out_indices])
    return out_indices


class FeatureDecoder(torch.nn.Module):
    def __init__(self, segmentation_model: torch.nn.ModuleList, autocast_ctx):
        super().__init__()
        self.segmentation_model = segmentation_model
        self.autocast_ctx = autocast_ctx

    def forward(self, inputs):
        with self.autocast_ctx():
            for module in self.segmentation_model:
                inputs = module.forward(inputs)
        return inputs

    def predict(self, inputs, rescale_to=(512, 512)):
        with torch.inference_mode():
            with self.autocast_ctx():
                out = self.segmentation_model[0](inputs)  # backbone forward
                out = self.segmentation_model[1].predict(out, rescale_to=rescale_to)  # decoder head prediction
        return out


def build_segmentation_decoder(
    backbone_model,
    backbone_out_layers=BackboneLayersSet.FOUR_EVEN_INTERVALS,
    decoder_type="linear",
    hidden_dim=2048,
    num_classes=150,
    dropout=0.1,
    autocast_dtype=torch.float32,
):
    backbone_indices_to_use = _get_backbone_out_indices(backbone_model, backbone_out_layers)
    autocast_ctx = partial(torch.autocast, device_type="cuda", enabled=True, dtype=autocast_dtype)
    if decoder_type == "m2f":
        backbone_model = DINOv3_Adapter(
            backbone_model,
            interaction_indexes=backbone_indices_to_use,
        )
        backbone_model.eval()
        embed_dim = backbone_model.backbone.embed_dim
        patch_size = backbone_model.patch_size
        decoder = Mask2FormerHead(
            input_shape={
                "1": [embed_dim, patch_size * 4, patch_size * 4, 4],
                "2": [embed_dim, patch_size * 2, patch_size * 2, 4],
                "3": [embed_dim, patch_size, patch_size, 4],
                "4": [embed_dim, int(patch_size / 2), int(patch_size / 2), 4],
            },
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            ignore_value=255,
        )
    elif decoder_type == "linear":
        backbone_model = ModelWithIntermediateLayers(
            backbone_model,
            n=backbone_indices_to_use,
            autocast_ctx=autocast_ctx,
            reshape=True,
            return_class_token=False,
        )
        # Important: we freeze the backbone
        backbone_model.requires_grad_(False)
        embed_dim = backbone_model.feature_model.embed_dim
        if isinstance(embed_dim, int):
            if backbone_out_layers in [BackboneLayersSet.FOUR_LAST, BackboneLayersSet.FOUR_EVEN_INTERVALS]:
                embed_dim = [embed_dim] * 4
            else:
                embed_dim = [embed_dim]
        decoder = LinearHead(
            in_channels=embed_dim,
            n_output_channels=num_classes,
            dropout=dropout,
        )
    else:
        raise ValueError(f'Unsupported decoder "{decoder_type}"')

    segmentation_model = FeatureDecoder(
        torch.nn.ModuleList(
            [
                backbone_model,
                decoder,
            ]
        ),
        autocast_ctx=autocast_ctx,
    )
    return segmentation_model
'''
_PACKAGES.add('dinov3.eval.segmentation.models')

# ============================================================================
# SOURCE: dinov3.eval.segmentation.models.backbone
# ============================================================================
_SOURCES['dinov3.eval.segmentation.models.backbone'] = r''''''
_PACKAGES.add('dinov3.eval.segmentation.models.backbone')

# ============================================================================
# SOURCE: dinov3.eval.segmentation.models.backbone.dinov3_adapter
# ============================================================================
_SOURCES['dinov3.eval.segmentation.models.backbone.dinov3_adapter'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp

from functools import partial

from dinov3.eval.segmentation.models.utils.ms_deform_attn import MSDeformAttn


def drop_path(x, drop_prob: float = 0.0, training: bool = False):
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0:
        random_tensor.div_(keep_prob)
    return x * random_tensor


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks)."""

    def __init__(self, drop_prob: float = 0.0):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


def get_reference_points(spatial_shapes, device):
    reference_points_list = []
    for lvl, (H_, W_) in enumerate(spatial_shapes):
        ref_y, ref_x = torch.meshgrid(
            torch.linspace(0.5, H_ - 0.5, H_, dtype=torch.float32, device=device),
            torch.linspace(0.5, W_ - 0.5, W_, dtype=torch.float32, device=device),
        )
        ref_y = ref_y.reshape(-1)[None] / H_
        ref_x = ref_x.reshape(-1)[None] / W_
        ref = torch.stack((ref_x, ref_y), -1)
        reference_points_list.append(ref)
    reference_points = torch.cat(reference_points_list, 1)
    reference_points = reference_points[:, :, None]
    return reference_points


def deform_inputs(x, patch_size):
    bs, c, h, w = x.shape
    spatial_shapes = torch.as_tensor(
        [(h // 8, w // 8), (h // 16, w // 16), (h // 32, w // 32)], dtype=torch.long, device=x.device
    )
    level_start_index = torch.cat((spatial_shapes.new_zeros((1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))
    reference_points = get_reference_points([(h // patch_size, w // patch_size)], x.device)
    deform_inputs1 = [reference_points, spatial_shapes, level_start_index]

    spatial_shapes = torch.as_tensor([(h // patch_size, w // patch_size)], dtype=torch.long, device=x.device)
    level_start_index = torch.cat((spatial_shapes.new_zeros((1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))
    reference_points = get_reference_points([(h // 8, w // 8), (h // 16, w // 16), (h // 32, w // 32)], x.device)
    deform_inputs2 = [reference_points, spatial_shapes, level_start_index]

    return deform_inputs1, deform_inputs2


class ConvFFN(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.dwconv = DWConv(hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x, H, W):
        x = self.fc1(x)
        x = self.dwconv(x, H, W)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class DWConv(nn.Module):
    def __init__(self, dim=768):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, bias=True, groups=dim)

    def forward(self, x, H, W):
        B, N, C = x.shape
        n = N // 21
        x1 = x[:, 0 : 16 * n, :].transpose(1, 2).view(B, C, H * 2, W * 2).contiguous()
        x2 = x[:, 16 * n : 20 * n, :].transpose(1, 2).view(B, C, H, W).contiguous()
        x3 = x[:, 20 * n :, :].transpose(1, 2).view(B, C, H // 2, W // 2).contiguous()
        x1 = self.dwconv(x1).flatten(2).transpose(1, 2)
        x2 = self.dwconv(x2).flatten(2).transpose(1, 2)
        x3 = self.dwconv(x3).flatten(2).transpose(1, 2)
        x = torch.cat([x1, x2, x3], dim=1)
        return x


class Extractor(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=6,
        n_points=4,
        n_levels=1,
        deform_ratio=1.0,
        with_cffn=True,
        cffn_ratio=0.25,
        drop=0.0,
        drop_path=0.0,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        with_cp=False,
    ):
        super().__init__()
        self.query_norm = norm_layer(dim)
        self.feat_norm = norm_layer(dim)
        self.attn = MSDeformAttn(
            d_model=dim, n_levels=n_levels, n_heads=num_heads, n_points=n_points, ratio=deform_ratio
        )
        self.with_cffn = with_cffn
        self.with_cp = with_cp
        if with_cffn:
            self.ffn = ConvFFN(in_features=dim, hidden_features=int(dim * cffn_ratio), drop=drop)
            self.ffn_norm = norm_layer(dim)
            self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, query, reference_points, feat, spatial_shapes, level_start_index, H, W):
        def _inner_forward(query, feat):
            attn = self.attn(
                self.query_norm(query), reference_points, self.feat_norm(feat), spatial_shapes, level_start_index, None
            )
            query = query + attn

            if self.with_cffn:
                query = query + self.drop_path(self.ffn(self.ffn_norm(query), H, W))
            return query

        if self.with_cp and query.requires_grad:
            query = cp.checkpoint(_inner_forward, query, feat)
        else:
            query = _inner_forward(query, feat)

        return query


class InteractionBlockWithCls(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=6,
        n_points=4,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        drop=0.0,
        drop_path=0.0,
        with_cffn=True,
        cffn_ratio=0.25,
        init_values=0.0,
        deform_ratio=1.0,
        extra_extractor=False,
        with_cp=False,
    ):
        super().__init__()
        self.extractor = Extractor(
            dim=dim,
            n_levels=1,
            num_heads=num_heads,
            n_points=n_points,
            norm_layer=norm_layer,
            deform_ratio=deform_ratio,
            with_cffn=with_cffn,
            cffn_ratio=cffn_ratio,
            drop=drop,
            drop_path=drop_path,
            with_cp=with_cp,
        )
        if extra_extractor:
            self.extra_extractors = nn.Sequential(
                *[
                    Extractor(
                        dim=dim,
                        num_heads=num_heads,
                        n_points=n_points,
                        norm_layer=norm_layer,
                        with_cffn=with_cffn,
                        cffn_ratio=cffn_ratio,
                        deform_ratio=deform_ratio,
                        drop=drop,
                        drop_path=drop_path,
                        with_cp=with_cp,
                    )
                    for _ in range(2)
                ]
            )
        else:
            self.extra_extractors = None

    def forward(self, x, c, cls, deform_inputs1, deform_inputs2, H_c, W_c, H_toks, W_toks):
        c = self.extractor(
            query=c,
            reference_points=deform_inputs2[0],
            feat=x,
            spatial_shapes=deform_inputs2[1],
            level_start_index=deform_inputs2[2],
            H=H_c,
            W=W_c,
        )
        if self.extra_extractors is not None:
            for extractor in self.extra_extractors:
                c = extractor(
                    query=c,
                    reference_points=deform_inputs2[0],
                    feat=x,
                    spatial_shapes=deform_inputs2[1],
                    level_start_index=deform_inputs2[2],
                    H=H_c,
                    W=W_c,
                )
        return x, c, cls


class SpatialPriorModule(nn.Module):
    def __init__(self, inplanes=64, embed_dim=384, with_cp=False):
        super().__init__()
        self.with_cp = with_cp

        self.stem = nn.Sequential(
            *[
                nn.Conv2d(3, inplanes, kernel_size=3, stride=2, padding=1, bias=False),
                nn.SyncBatchNorm(inplanes),
                nn.ReLU(inplace=True),
                nn.Conv2d(inplanes, inplanes, kernel_size=3, stride=1, padding=1, bias=False),
                nn.SyncBatchNorm(inplanes),
                nn.ReLU(inplace=True),
                nn.Conv2d(inplanes, inplanes, kernel_size=3, stride=1, padding=1, bias=False),
                nn.SyncBatchNorm(inplanes),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            ]
        )
        self.conv2 = nn.Sequential(
            *[
                nn.Conv2d(inplanes, 2 * inplanes, kernel_size=3, stride=2, padding=1, bias=False),
                nn.SyncBatchNorm(2 * inplanes),
                nn.ReLU(inplace=True),
            ]
        )
        self.conv3 = nn.Sequential(
            *[
                nn.Conv2d(2 * inplanes, 4 * inplanes, kernel_size=3, stride=2, padding=1, bias=False),
                nn.SyncBatchNorm(4 * inplanes),
                nn.ReLU(inplace=True),
            ]
        )
        self.conv4 = nn.Sequential(
            *[
                nn.Conv2d(4 * inplanes, 4 * inplanes, kernel_size=3, stride=2, padding=1, bias=False),
                nn.SyncBatchNorm(4 * inplanes),
                nn.ReLU(inplace=True),
            ]
        )
        self.fc1 = nn.Conv2d(inplanes, embed_dim, kernel_size=1, stride=1, padding=0, bias=True)
        self.fc2 = nn.Conv2d(2 * inplanes, embed_dim, kernel_size=1, stride=1, padding=0, bias=True)
        self.fc3 = nn.Conv2d(4 * inplanes, embed_dim, kernel_size=1, stride=1, padding=0, bias=True)
        self.fc4 = nn.Conv2d(4 * inplanes, embed_dim, kernel_size=1, stride=1, padding=0, bias=True)

    def forward(self, x):
        def _inner_forward(x):
            c1 = self.stem(x)
            c2 = self.conv2(c1)
            c3 = self.conv3(c2)
            c4 = self.conv4(c3)
            c1 = self.fc1(c1)
            c2 = self.fc2(c2)
            c3 = self.fc3(c3)
            c4 = self.fc4(c4)

            bs, dim, _, _ = c1.shape
            # c1 = c1.view(bs, dim, -1).transpose(1, 2)  # 4s
            c2 = c2.view(bs, dim, -1).transpose(1, 2)  # 8s
            c3 = c3.view(bs, dim, -1).transpose(1, 2)  # 16s
            c4 = c4.view(bs, dim, -1).transpose(1, 2)  # 32s

            return c1, c2, c3, c4

        if self.with_cp and x.requires_grad:
            outs = cp.checkpoint(_inner_forward, x)
        else:
            outs = _inner_forward(x)
        return outs


class DINOv3_Adapter(nn.Module):
    def __init__(
        self,
        backbone,
        interaction_indexes=[9, 19, 29, 39],
        pretrain_size=512,
        conv_inplane=64,
        n_points=4,
        deform_num_heads=16,
        drop_path_rate=0.3,
        init_values=0.0,
        with_cffn=True,
        cffn_ratio=0.25,
        deform_ratio=0.5,
        add_vit_feature=True,
        use_extra_extractor=True,
        with_cp=True,
    ):
        super(DINOv3_Adapter, self).__init__()
        self.backbone = backbone
        # Important: we freeze the backbone
        self.backbone.requires_grad_(False)

        self.pretrain_size = (pretrain_size, pretrain_size)
        self.interaction_indexes = interaction_indexes
        self.add_vit_feature = add_vit_feature
        embed_dim = self.backbone.embed_dim
        self.patch_size = self.backbone.patch_size
        print("embed dim", embed_dim)
        print("interaction_indexes", self.interaction_indexes)
        print("patch_size", self.patch_size)

        block_fn = InteractionBlockWithCls
        self.level_embed = nn.Parameter(torch.zeros(3, embed_dim))
        self.spm = SpatialPriorModule(inplanes=conv_inplane, embed_dim=embed_dim, with_cp=False)
        self.interactions = nn.Sequential(
            *[
                block_fn(
                    dim=embed_dim,
                    num_heads=deform_num_heads,
                    n_points=n_points,
                    init_values=init_values,
                    drop_path=drop_path_rate,
                    norm_layer=partial(nn.LayerNorm, eps=1e-6),
                    with_cffn=with_cffn,
                    cffn_ratio=cffn_ratio,
                    deform_ratio=deform_ratio,
                    extra_extractor=(
                        (True if i == len(self.interaction_indexes) - 1 else False) and use_extra_extractor
                    ),
                    with_cp=with_cp,
                )
                for i in range(len(self.interaction_indexes))
            ]
        )
        self.up = nn.ConvTranspose2d(embed_dim, embed_dim, 2, 2)
        self.norm1 = nn.SyncBatchNorm(embed_dim)
        self.norm2 = nn.SyncBatchNorm(embed_dim)
        self.norm3 = nn.SyncBatchNorm(embed_dim)
        self.norm4 = nn.SyncBatchNorm(embed_dim)

        self.up.apply(self._init_weights)
        self.spm.apply(self._init_weights)
        self.interactions.apply(self._init_weights)
        self.apply(self._init_deform_weights)
        torch.nn.init.normal_(self.level_embed)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm) or isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def _get_pos_embed(self, pos_embed, H, W):
        pos_embed = pos_embed.reshape(
            1, self.pretrain_size[0] // self.patch_size, self.pretrain_size[1] // self.patch_size, -1
        ).permute(0, 3, 1, 2)
        pos_embed = (
            F.interpolate(pos_embed, size=(H, W), mode="bicubic", align_corners=False)
            .reshape(1, -1, H * W)
            .permute(0, 2, 1)
        )
        return pos_embed

    def _init_deform_weights(self, m):
        if isinstance(m, MSDeformAttn):
            m._reset_parameters()

    def _add_level_embed(self, c2, c3, c4):
        c2 = c2 + self.level_embed[0]
        c3 = c3 + self.level_embed[1]
        c4 = c4 + self.level_embed[2]
        return c2, c3, c4

    def forward(self, x):
        deform_inputs1, deform_inputs2 = deform_inputs(x, self.patch_size)

        # SPM forward
        c1, c2, c3, c4 = self.spm(x)
        c2, c3, c4 = self._add_level_embed(c2, c3, c4)

        c = torch.cat([c2, c3, c4], dim=1)

        # Code for matching with oss
        H_c, W_c = x.shape[2] // 16, x.shape[3] // 16
        H_toks, W_toks = x.shape[2] // self.patch_size, x.shape[3] // self.patch_size
        bs, C, h, w = x.shape

        with torch.autocast("cuda", torch.bfloat16):
            with torch.no_grad():
                all_layers = self.backbone.get_intermediate_layers(
                    x, n=self.interaction_indexes, return_class_token=True
                )

        x_for_shape, _ = all_layers[0]
        bs, _, dim = x_for_shape.shape
        del x_for_shape

        cls, x = (
            x[
                :,
                :1,
            ],
            x[
                :,
                5:,
            ],
        )

        outs = list()
        for i, layer in enumerate(self.interactions):
            x, cls = all_layers[i]
            _, c, _ = layer(
                x,
                c,
                cls,
                deform_inputs1,
                deform_inputs2,
                H_c,
                W_c,
                H_toks,
                W_toks,
            )
            outs.append(x.transpose(1, 2).view(bs, dim, H_toks, W_toks).contiguous())

        # Split & Reshape
        c2 = c[:, 0 : c2.size(1), :]
        c3 = c[:, c2.size(1) : c2.size(1) + c3.size(1), :]
        c4 = c[:, c2.size(1) + c3.size(1) :, :]

        c2 = c2.transpose(1, 2).view(bs, dim, H_c * 2, W_c * 2).contiguous()
        c3 = c3.transpose(1, 2).view(bs, dim, H_c, W_c).contiguous()
        c4 = c4.transpose(1, 2).view(bs, dim, H_c // 2, W_c // 2).contiguous()
        c1 = self.up(c2) + c1

        if self.add_vit_feature:
            x1, x2, x3, x4 = outs

            x1 = F.interpolate(x1, size=(4 * H_c, 4 * W_c), mode="bilinear", align_corners=False)
            x2 = F.interpolate(x2, size=(2 * H_c, 2 * W_c), mode="bilinear", align_corners=False)
            x3 = F.interpolate(x3, size=(1 * H_c, 1 * W_c), mode="bilinear", align_corners=False)
            x4 = F.interpolate(x4, size=(H_c // 2, W_c // 2), mode="bilinear", align_corners=False)
            c1, c2, c3, c4 = c1 + x1, c2 + x2, c3 + x3, c4 + x4

        # Final Norm
        f1 = self.norm1(c1)
        f2 = self.norm2(c2)
        f3 = self.norm3(c3)
        f4 = self.norm4(c4)

        return {"1": f1, "2": f2, "3": f3, "4": f4}
'''

# ============================================================================
# SOURCE: dinov3.eval.segmentation.models.heads
# ============================================================================
_SOURCES['dinov3.eval.segmentation.models.heads'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

'''
_PACKAGES.add('dinov3.eval.segmentation.models.heads')

# ============================================================================
# SOURCE: dinov3.eval.segmentation.models.heads.linear_head
# ============================================================================
_SOURCES['dinov3.eval.segmentation.models.heads.linear_head'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import torch
import torch.nn as nn
import torch.nn.functional as F


class LinearHead(nn.Module):
    """Linear layer ."""

    def __init__(
        self,
        in_channels,
        n_output_channels,
        use_batchnorm=True,
        use_cls_token=False,
        dropout=0.1,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.channels = sum(in_channels)
        if use_cls_token:
            self.channels *= 2  # concatenate CLS to patch tokens
        self.n_output_channels = n_output_channels
        self.use_cls_token = use_cls_token
        self.batchnorm_layer = nn.SyncBatchNorm(self.channels) if use_batchnorm else nn.Identity(self.channels)
        self.conv = nn.Conv2d(self.channels, self.n_output_channels, kernel_size=1, padding=0, stride=1)
        self.dropout = nn.Dropout2d(dropout)
        nn.init.normal_(self.conv.weight, mean=0, std=0.01)
        nn.init.constant_(self.conv.bias, 0)

    def _transform_inputs(self, inputs):
        """Transform inputs for decoder.
        Args:
            inputs (list[Tensor]): List of multi-level img features.
        Returns:
            Tensor: The transformed inputs
        """
        inputs = [
            torch.nn.functional.interpolate(
                input=x,
                size=inputs[0].shape[2:],
                mode="bilinear",
                align_corners=False,
            )
            for x in inputs
        ]
        inputs = torch.cat(inputs, dim=1)
        return inputs

    def _forward_feature(self, inputs):
        """Forward function for feature maps before classifying each pixel with
        ``self.cls_seg`` fc.
        Args:
            inputs (list[Tensor]): List of multi-level img features.
        Returns:
            feats (Tensor): A tensor of shape (batch_size, self.channels,
                H, W) which is feature map for last layer of decoder head.
        """
        # accept lists (for cls token)
        inputs = list(inputs)
        for i, x in enumerate(inputs):
            if self.use_cls_token:
                assert len(x) == 2, "Missing class tokens"
                x, cls_token = x[0], x[1]
                if len(x.shape) == 2:
                    x = x[:, :, None, None]
                cls_token = cls_token[:, :, None, None].expand_as(x)
                inputs[i] = torch.cat((x, cls_token), 1)
            else:
                if len(x.shape) == 2:
                    x = x[:, :, None, None]
                inputs[i] = x
        x = self._transform_inputs(inputs)
        return x

    def forward(self, inputs):
        """Forward function."""
        output = self._forward_feature(inputs)
        output = self.dropout(output)
        output = self.batchnorm_layer(output)
        output = self.conv(output)
        return output

    def predict(self, x, rescale_to=(512, 512)):
        """
        Predict function used in evaluation.
        No dropout is used, and the output is rescaled to the ground truth
        for computing metrics.
        """
        x = self._forward_feature(x)
        x = self.batchnorm_layer(x)
        x = self.conv(x)
        x = F.interpolate(input=x, size=rescale_to, mode="bilinear")
        return x
'''

# ============================================================================
# SOURCE: dinov3.eval.segmentation.models.heads.mask2former_head
# ============================================================================
_SOURCES['dinov3.eval.segmentation.models.heads.mask2former_head'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

# Copyright (c) Facebook, Inc. and its affiliates.
from typing import Dict, Tuple

from torch import nn
from torch.nn import functional as F

from dinov3.eval.segmentation.models.heads.pixel_decoder import MSDeformAttnPixelDecoder
from dinov3.eval.segmentation.models.heads.mask2former_transformer_decoder import MultiScaleMaskedTransformerDecoder


class Mask2FormerHead(nn.Module):
    def __init__(
        self,
        input_shape: Dict[str, Tuple[int]],  # ShapeSpec: [channels, height, width, stride]
        hidden_dim: int = 2048,
        num_classes: int = 150,
        loss_weight: float = 1.0,
        ignore_value: int = -1,
        # extra parameters
        transformer_in_feature: str = "multi_scale_pixel_decoder",
    ):
        """
        NOTE: this interface is experimental.
        Args:
            input_shape: shapes (channels and stride) of the input features
            num_classes: number of classes to predict
            pixel_decoder: the pixel decoder module
            loss_weight: loss weight
            ignore_value: category id to be ignored during training.
            transformer_predictor: the transformer decoder that makes prediction
            transformer_in_feature: input feature name to the transformer_predictor
        """
        super().__init__()
        orig_input_shape = input_shape
        input_shape = sorted(input_shape.items(), key=lambda x: x[1][-1])
        self.in_features = [k for k, _ in input_shape]

        self.ignore_value = ignore_value
        self.common_stride = 4
        self.loss_weight = loss_weight

        self.pixel_decoder = MSDeformAttnPixelDecoder(
            input_shape=orig_input_shape,
            transformer_dropout=0.0,
            transformer_nheads=16,
            transformer_dim_feedforward=4096,
            transformer_enc_layers=6,
            conv_dim=hidden_dim,
            mask_dim=hidden_dim,
            norm="GN",
            transformer_in_features=["1", "2", "3", "4"],
            common_stride=4,
        )
        self.predictor = MultiScaleMaskedTransformerDecoder(
            in_channels=hidden_dim,
            mask_classification=True,
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            num_queries=100,
            nheads=16,
            dim_feedforward=4096,
            dec_layers=9,
            pre_norm=False,
            mask_dim=hidden_dim,
            enforce_input_project=False,
        )

        self.transformer_in_feature = transformer_in_feature
        self.num_classes = num_classes

    def forward_features(self, features, mask=None):
        return self.layers(features, mask)

    def forward(self, features, mask=None):
        output = self.forward_features(features, mask)
        return output

    def predict(self, features, mask=None, rescale_to=(512, 512)):
        output = self.forward_features(features, mask)
        output["pred_masks"] = F.interpolate(
            output["pred_masks"],
            size=rescale_to,
            mode="bilinear",
            align_corners=False,
        )
        return output

    def layers(self, features, mask=None):
        mask_features, _, multi_scale_features = self.pixel_decoder.forward_features(features)
        predictions = self.predictor(multi_scale_features, mask_features, mask)
        return predictions
'''

# ============================================================================
# SOURCE: dinov3.eval.segmentation.models.heads.mask2former_transformer_decoder
# ============================================================================
_SOURCES['dinov3.eval.segmentation.models.heads.mask2former_transformer_decoder'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

# Copyright (c) Facebook, Inc. and its affiliates.
# Adapted from: https://github.com/facebookresearch/detr/blob/master/models/detr.py

from typing import Optional
import torch
from torch import nn, Tensor
from torch.nn import functional as F

from dinov3.eval.segmentation.models.utils.position_encoding import PositionEmbeddingSine


def c2_xavier_fill(module: nn.Module) -> None:
    """
    Initialize `module.weight` using the "XavierFill" implemented in Caffe2.
    Also initializes `module.bias` to 0.

    Args:
        module (torch.nn.Module): module to initialize.
    """
    # Caffe2 implementation of XavierFill in fact
    # corresponds to kaiming_uniform_ in PyTorch
    # pyre-fixme[6]: For 1st param expected `Tensor` but got `Union[Module, Tensor]`.
    nn.init.kaiming_uniform_(module.weight, a=1)
    if module.bias is not None:
        # pyre-fixme[6]: Expected `Tensor` for 1st param but got `Union[nn.Module,
        #  torch.Tensor]`.
        nn.init.constant_(module.bias, 0)


class Conv2d(torch.nn.Conv2d):
    """
    A wrapper around :class:`torch.nn.Conv2d` to support empty inputs and more features.
    """

    def __init__(self, *args, **kwargs):
        """
        Extra keyword arguments supported in addition to those in `torch.nn.Conv2d`:

        Args:
            norm (nn.Module, optional): a normalization layer
            activation (callable(Tensor) -> Tensor): a callable activation function

        It assumes that norm layer is used before activation.
        """
        norm = kwargs.pop("norm", None)
        activation = kwargs.pop("activation", None)
        super().__init__(*args, **kwargs)

        self.norm = norm
        self.activation = activation

    def forward(self, x):
        x = F.conv2d(x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)
        if self.norm is not None:
            x = self.norm(x)
        if self.activation is not None:
            x = self.activation(x)
        return x


class SelfAttentionLayer(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.0, activation="relu", normalize_before=False):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)

        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward_post(
        self,
        tgt,
        tgt_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None,
    ):
        q = k = self.with_pos_embed(tgt, query_pos)
        tgt2 = self.self_attn(q, k, value=tgt, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask)[0]
        tgt = tgt + self.dropout(tgt2)
        tgt = self.norm(tgt)

        return tgt

    def forward_pre(
        self,
        tgt,
        tgt_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None,
    ):
        tgt2 = self.norm(tgt)
        q = k = self.with_pos_embed(tgt2, query_pos)
        tgt2 = self.self_attn(q, k, value=tgt2, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask)[0]
        tgt = tgt + self.dropout(tgt2)

        return tgt

    def forward(
        self,
        tgt,
        tgt_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None,
    ):
        if self.normalize_before:
            return self.forward_pre(tgt, tgt_mask, tgt_key_padding_mask, query_pos)
        return self.forward_post(tgt, tgt_mask, tgt_key_padding_mask, query_pos)


class CrossAttentionLayer(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.0, activation="relu", normalize_before=False):
        super().__init__()
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)

        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward_post(
        self,
        tgt,
        memory,
        memory_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None,
    ):
        tgt2 = self.multihead_attn(
            query=self.with_pos_embed(tgt, query_pos),
            key=self.with_pos_embed(memory, pos),
            value=memory,
            attn_mask=memory_mask,
            key_padding_mask=memory_key_padding_mask,
        )[0]
        tgt = tgt + self.dropout(tgt2)
        tgt = self.norm(tgt)

        return tgt

    def forward_pre(
        self,
        tgt,
        memory,
        memory_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None,
    ):
        tgt2 = self.norm(tgt)
        tgt2 = self.multihead_attn(
            query=self.with_pos_embed(tgt2, query_pos),
            key=self.with_pos_embed(memory, pos),
            value=memory,
            attn_mask=memory_mask,
            key_padding_mask=memory_key_padding_mask,
        )[0]
        tgt = tgt + self.dropout(tgt2)

        return tgt

    def forward(
        self,
        tgt,
        memory,
        memory_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None,
    ):
        if self.normalize_before:
            return self.forward_pre(tgt, memory, memory_mask, memory_key_padding_mask, pos, query_pos)
        return self.forward_post(tgt, memory, memory_mask, memory_key_padding_mask, pos, query_pos)


class FFNLayer(nn.Module):
    def __init__(self, d_model, dim_feedforward=2048, dropout=0.0, activation="relu", normalize_before=False):
        super().__init__()
        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm = nn.LayerNorm(d_model)

        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward_post(self, tgt):
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout(tgt2)
        tgt = self.norm(tgt)
        return tgt

    def forward_pre(self, tgt):
        tgt2 = self.norm(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt2))))
        tgt = tgt + self.dropout(tgt2)
        return tgt

    def forward(self, tgt):
        if self.normalize_before:
            return self.forward_pre(tgt)
        return self.forward_post(tgt)


def _get_activation_fn(activation):
    """Return an activation function given a string"""
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(f"activation should be relu/gelu, not {activation}.")


class MLP(nn.Module):
    """Very simple multi-layer perceptron (also called FFN)"""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


class MultiScaleMaskedTransformerDecoder(nn.Module):
    def __init__(
        self,
        in_channels,
        mask_classification=True,
        *,
        num_classes: int,
        hidden_dim: int,
        num_queries: int,
        nheads: int,
        dim_feedforward: int,
        dec_layers: int,
        pre_norm: bool,
        mask_dim: int,
        enforce_input_project: bool,
    ):
        """
        NOTE: this interface is experimental.
        Args:
            in_channels: channels of the input features
            mask_classification: whether to add mask classifier or not
            num_classes: number of classes
            hidden_dim: Transformer feature dimension
            num_queries: number of queries
            nheads: number of heads
            dim_feedforward: feature dimension in feedforward network
            enc_layers: number of Transformer encoder layers
            dec_layers: number of Transformer decoder layers
            pre_norm: whether to use pre-LayerNorm or not
            mask_dim: mask feature dimension
            enforce_input_project: add input project 1x1 conv even if input
                channels and hidden dim is identical
        """
        super().__init__()

        assert mask_classification, "Only support mask classification model"
        self.mask_classification = mask_classification

        # positional encoding
        N_steps = hidden_dim // 2
        self.pe_layer = PositionEmbeddingSine(N_steps, normalize=True)

        # define Transformer decoder here
        self.num_heads = nheads
        self.num_layers = dec_layers
        self.transformer_self_attention_layers = nn.ModuleList()
        self.transformer_cross_attention_layers = nn.ModuleList()
        self.transformer_ffn_layers = nn.ModuleList()

        for _ in range(self.num_layers):
            self.transformer_self_attention_layers.append(
                SelfAttentionLayer(
                    d_model=hidden_dim,
                    nhead=nheads,
                    dropout=0.0,
                    normalize_before=pre_norm,
                )
            )

            self.transformer_cross_attention_layers.append(
                CrossAttentionLayer(
                    d_model=hidden_dim,
                    nhead=nheads,
                    dropout=0.0,
                    normalize_before=pre_norm,
                )
            )

            self.transformer_ffn_layers.append(
                FFNLayer(
                    d_model=hidden_dim,
                    dim_feedforward=dim_feedforward,
                    dropout=0.0,
                    normalize_before=pre_norm,
                )
            )

        self.post_norm = nn.LayerNorm(hidden_dim)

        self.num_queries = num_queries
        # learnable query features
        self.query_feat = nn.Embedding(num_queries, hidden_dim)
        # learnable query p.e.
        self.query_embed = nn.Embedding(num_queries, hidden_dim)

        # level embedding (we always use 3 scales)
        self.num_feature_levels = 3
        self.level_embed = nn.Embedding(self.num_feature_levels, hidden_dim)
        self.input_proj = nn.ModuleList()
        for _ in range(self.num_feature_levels):
            if in_channels != hidden_dim or enforce_input_project:
                self.input_proj.append(Conv2d(in_channels, hidden_dim, kernel_size=1))
                c2_xavier_fill(self.input_proj[-1])
            else:
                self.input_proj.append(nn.Sequential())

        # output FFNs
        if self.mask_classification:
            self.class_embed = nn.Linear(hidden_dim, num_classes + 1)
        self.mask_embed = MLP(hidden_dim, hidden_dim, mask_dim, 3)

    def forward(self, x, mask_features, mask=None):
        # x is a list of multi-scale feature
        assert len(x) == self.num_feature_levels
        src = []
        pos = []
        size_list = []

        # disable mask, it does not affect performance
        del mask

        for i in range(self.num_feature_levels):
            size_list.append(x[i].shape[-2:])
            pos.append(self.pe_layer(x[i], None).flatten(2))
            src.append(self.input_proj[i](x[i]).flatten(2) + self.level_embed.weight[i][None, :, None])

            # flatten NxCxHxW to HWxNxC
            pos[-1] = pos[-1].permute(2, 0, 1)
            src[-1] = src[-1].permute(2, 0, 1)

        _, bs, _ = src[0].shape

        # QxNxC
        query_embed = self.query_embed.weight.unsqueeze(1).repeat(1, bs, 1)
        output = self.query_feat.weight.unsqueeze(1).repeat(1, bs, 1)

        predictions_class = []
        predictions_mask = []

        # prediction heads on learnable query features
        outputs_class, outputs_mask, attn_mask = self.forward_prediction_heads(
            output, mask_features, attn_mask_target_size=size_list[0]
        )
        predictions_class.append(outputs_class)
        predictions_mask.append(outputs_mask)

        for i in range(self.num_layers):
            level_index = i % self.num_feature_levels
            attn_mask[torch.where(attn_mask.sum(-1) == attn_mask.shape[-1])] = False
            # attention: cross-attention first
            output = self.transformer_cross_attention_layers[i](
                output,
                src[level_index],
                memory_mask=attn_mask,
                memory_key_padding_mask=None,  # here we do not apply masking on padded region
                pos=pos[level_index],
                query_pos=query_embed,
            )

            output = self.transformer_self_attention_layers[i](
                output, tgt_mask=None, tgt_key_padding_mask=None, query_pos=query_embed
            )

            # FFN
            output = self.transformer_ffn_layers[i](output)

            outputs_class, outputs_mask, attn_mask = self.forward_prediction_heads(
                output, mask_features, attn_mask_target_size=size_list[(i + 1) % self.num_feature_levels]
            )
            predictions_class.append(outputs_class)
            predictions_mask.append(outputs_mask)

        assert len(predictions_class) == self.num_layers + 1

        out = {
            "pred_logits": predictions_class[-1],
            "pred_masks": predictions_mask[-1],
            "aux_outputs": self._set_aux_loss(
                predictions_class if self.mask_classification else None, predictions_mask
            ),
        }
        return out

    def forward_prediction_heads(self, output, mask_features, attn_mask_target_size):
        decoder_output = self.post_norm(output)
        decoder_output = decoder_output.transpose(0, 1)
        outputs_class = self.class_embed(decoder_output)
        mask_embed = self.mask_embed(decoder_output)
        outputs_mask = torch.einsum("bqc,bchw->bqhw", mask_embed, mask_features)

        # NOTE: prediction is of higher-resolution
        # [B, Q, H, W] -> [B, Q, H*W] -> [B, h, Q, H*W] -> [B*h, Q, HW]
        attn_mask = F.interpolate(outputs_mask, size=attn_mask_target_size, mode="bilinear", align_corners=False)
        # must use bool type
        # If a BoolTensor is provided, positions with ``True`` are not allowed to attend while ``False`` values will be unchanged.
        attn_mask = (
            attn_mask.sigmoid().flatten(2).unsqueeze(1).repeat(1, self.num_heads, 1, 1).flatten(0, 1) < 0.5
        ).bool()
        attn_mask = attn_mask.detach()

        return outputs_class, outputs_mask, attn_mask

    @torch.jit.unused
    def _set_aux_loss(self, outputs_class, outputs_seg_masks):
        # this is a workaround to make torchscript happy, as torchscript
        # doesn't support dictionary with non-homogeneous values, such
        # as a dict having both a Tensor and a list.
        if self.mask_classification:
            return [{"pred_logits": a, "pred_masks": b} for a, b in zip(outputs_class[:-1], outputs_seg_masks[:-1])]
        else:
            return [{"pred_masks": b} for b in outputs_seg_masks[:-1]]
'''

# ============================================================================
# SOURCE: dinov3.eval.segmentation.models.heads.pixel_decoder
# ============================================================================
_SOURCES['dinov3.eval.segmentation.models.heads.pixel_decoder'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

# Copyright (c) Facebook, Inc. and its affiliates.
import numpy as np
from typing import Callable, Dict, List, Optional, Tuple, Union

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.init import normal_
from torch.amp import autocast

from dinov3.eval.segmentation.models.utils.batch_norm import get_norm
from dinov3.eval.segmentation.models.utils.position_encoding import PositionEmbeddingSine
from dinov3.eval.segmentation.models.utils.transformer import _get_clones, _get_activation_fn
from dinov3.eval.segmentation.models.utils.ms_deform_attn import MSDeformAttn


def c2_xavier_fill(module: nn.Module) -> None:
    """
    Initialize `module.weight` using the "XavierFill" implemented in Caffe2.
    Also initializes `module.bias` to 0.

    Args:
        module (torch.nn.Module): module to initialize.
    """
    # Caffe2 implementation of XavierFill in fact
    # corresponds to kaiming_uniform_ in PyTorch
    # pyre-fixme[6]: For 1st param expected `Tensor` but got `Union[Module, Tensor]`.
    nn.init.kaiming_uniform_(module.weight, a=1)
    if module.bias is not None:
        # pyre-fixme[6]: Expected `Tensor` for 1st param but got `Union[nn.Module,
        #  torch.Tensor]`.
        nn.init.constant_(module.bias, 0)


class Conv2d(torch.nn.Conv2d):
    """
    A wrapper around :class:`torch.nn.Conv2d` to support empty inputs and more features.
    """

    def __init__(self, *args, **kwargs):
        """
        Extra keyword arguments supported in addition to those in `torch.nn.Conv2d`:

        Args:
            norm (nn.Module, optional): a normalization layer
            activation (callable(Tensor) -> Tensor): a callable activation function

        It assumes that norm layer is used before activation.
        """
        norm = kwargs.pop("norm", None)
        activation = kwargs.pop("activation", None)
        super().__init__(*args, **kwargs)

        self.norm = norm
        self.activation = activation

    def forward(self, x):
        # torchscript does not support SyncBatchNorm yet
        # https://github.com/pytorch/pytorch/issues/40507
        # and we skip these codes in torchscript since:
        # 1. currently we only support torchscript in evaluation mode
        # 2. features needed by exporting module to torchscript are added in PyTorch 1.6 or
        # later version, `Conv2d` in these PyTorch versions has already supported empty inputs.
        # if not torch.jit.is_scripting():
        #     # Dynamo doesn't support context managers yet
        #     is_dynamo_compiling = check_if_dynamo_compiling()
        #     if not is_dynamo_compiling:
        #         with warnings.catch_warnings(record=True):
        #             if x.numel() == 0 and self.training:
        #                 # https://github.com/pytorch/pytorch/issues/12013
        #                 assert not isinstance(
        #                     self.norm, torch.nn.SyncBatchNorm
        #                 ), "SyncBatchNorm does not support empty inputs!"

        x = F.conv2d(x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)
        if self.norm is not None:
            x = self.norm(x)
        if self.activation is not None:
            x = self.activation(x)
        return x


# MSDeformAttn Transformer encoder in deformable detr
class MSDeformAttnTransformerEncoderOnly(nn.Module):
    def __init__(
        self,
        d_model=256,
        nhead=8,
        num_encoder_layers=6,
        dim_feedforward=1024,
        dropout=0.1,
        activation="relu",
        num_feature_levels=4,
        enc_n_points=4,
    ):
        super().__init__()

        self.d_model = d_model
        self.nhead = nhead

        encoder_layer = MSDeformAttnTransformerEncoderLayer(
            d_model, dim_feedforward, dropout, activation, num_feature_levels, nhead, enc_n_points
        )
        self.encoder = MSDeformAttnTransformerEncoder(encoder_layer, num_encoder_layers)

        self.level_encoding = nn.Parameter(torch.Tensor(num_feature_levels, d_model))

        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        for m in self.modules():
            if isinstance(m, MSDeformAttn):
                m._reset_parameters()
        normal_(self.level_encoding)

    def get_valid_ratio(self, mask):
        _, H, W = mask.shape
        valid_H = torch.sum(~mask[:, :, 0], 1)
        valid_W = torch.sum(~mask[:, 0, :], 1)
        valid_ratio_h = valid_H.float() / H
        valid_ratio_w = valid_W.float() / W
        valid_ratio = torch.stack([valid_ratio_w, valid_ratio_h], -1)
        return valid_ratio

    def forward(self, srcs, pos_embeds):
        masks = [torch.zeros((x.size(0), x.size(2), x.size(3)), device=x.device, dtype=torch.bool) for x in srcs]
        # prepare input for encoder
        src_flatten = []
        mask_flatten = []
        lvl_pos_embed_flatten = []
        spatial_shapes = []
        for lvl, (src, mask, pos_embed) in enumerate(zip(srcs, masks, pos_embeds)):
            bs, c, h, w = src.shape
            spatial_shape = (h, w)
            spatial_shapes.append(spatial_shape)
            src = src.flatten(2).transpose(1, 2)
            mask = mask.flatten(1)
            pos_embed = pos_embed.flatten(2).transpose(1, 2)
            lvl_pos_embed = pos_embed + self.level_encoding[lvl].view(1, 1, -1)
            lvl_pos_embed_flatten.append(lvl_pos_embed)
            src_flatten.append(src)
            mask_flatten.append(mask)
        src_flatten = torch.cat(src_flatten, 1)
        mask_flatten = torch.cat(mask_flatten, 1)
        lvl_pos_embed_flatten = torch.cat(lvl_pos_embed_flatten, 1)
        spatial_shapes = torch.as_tensor(spatial_shapes, dtype=torch.long, device=src_flatten.device)
        level_start_index = torch.cat((spatial_shapes.new_zeros((1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))
        valid_ratios = torch.stack([self.get_valid_ratio(m) for m in masks], 1)

        # encoder
        memory = self.encoder(
            src_flatten, spatial_shapes, level_start_index, valid_ratios, lvl_pos_embed_flatten, mask_flatten
        )

        return memory, spatial_shapes, level_start_index


class MSDeformAttnTransformerEncoderLayer(nn.Module):
    def __init__(self, d_model=256, d_ffn=1024, dropout=0.1, activation="relu", n_levels=4, n_heads=8, n_points=4):
        super().__init__()

        # self attention
        self.self_attn = MSDeformAttn(d_model, n_levels, n_heads, n_points)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        # ffn
        self.linear1 = nn.Linear(d_model, d_ffn)
        self.activation = _get_activation_fn(activation)
        self.dropout2 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ffn, d_model)
        self.dropout3 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

    @staticmethod
    def with_pos_embed(tensor, pos):
        return tensor if pos is None else tensor + pos

    def forward_ffn(self, src):
        src2 = self.linear2(self.dropout2(self.activation(self.linear1(src))))
        src = src + self.dropout3(src2)
        src = self.norm2(src)
        return src

    def forward(self, src, pos, reference_points, spatial_shapes, level_start_index, padding_mask=None):
        # self attention
        src2 = self.self_attn(
            self.with_pos_embed(src, pos), reference_points, src, spatial_shapes, level_start_index, padding_mask
        )
        src = src + self.dropout1(src2)
        src = self.norm1(src)

        # ffn
        src = self.forward_ffn(src)

        return src


class MSDeformAttnTransformerEncoder(nn.Module):
    def __init__(self, encoder_layer, num_layers):
        super().__init__()
        self.layers = _get_clones(encoder_layer, num_layers)
        self.num_layers = num_layers

    @staticmethod
    def get_reference_points(spatial_shapes, valid_ratios, device):
        reference_points_list = []
        for lvl, (H_, W_) in enumerate(spatial_shapes):
            ref_y, ref_x = torch.meshgrid(
                torch.linspace(0.5, H_ - 0.5, H_, dtype=torch.float32, device=device),
                torch.linspace(0.5, W_ - 0.5, W_, dtype=torch.float32, device=device),
            )
            ref_y = ref_y.reshape(-1)[None] / (valid_ratios[:, None, lvl, 1] * H_)
            ref_x = ref_x.reshape(-1)[None] / (valid_ratios[:, None, lvl, 0] * W_)
            ref = torch.stack((ref_x, ref_y), -1)
            reference_points_list.append(ref)
        reference_points = torch.cat(reference_points_list, 1)
        reference_points = reference_points[:, :, None] * valid_ratios[:, None]
        return reference_points

    def forward(self, src, spatial_shapes, level_start_index, valid_ratios, pos=None, padding_mask=None):
        output = src
        reference_points = self.get_reference_points(spatial_shapes, valid_ratios, device=src.device)
        for _, layer in enumerate(self.layers):
            output = layer(output, pos, reference_points, spatial_shapes, level_start_index, padding_mask)

        return output


# @SEM_SEG_HEADS_REGISTRY.register()
class MSDeformAttnPixelDecoder(nn.Module):
    # @configurable
    def __init__(
        self,
        input_shape: Dict[str, Tuple[int]],  # ShapeSpec: [channels, height, width, stride]
        *,
        transformer_dropout: float,
        transformer_nheads: int,
        transformer_dim_feedforward: int,
        transformer_enc_layers: int,
        conv_dim: int,
        mask_dim: int,
        norm: Optional[Union[str, Callable]] = None,
        # deformable transformer encoder args
        transformer_in_features: List[str],
        common_stride: int,
    ):
        """
        NOTE: this interface is experimental.
        Args:
            input_shape: shapes (channels and stride) of the input features
            transformer_dropout: dropout probability in transformer
            transformer_nheads: number of heads in transformer
            transformer_dim_feedforward: dimension of feedforward network
            transformer_enc_layers: number of transformer encoder layers
            conv_dims: number of output channels for the intermediate conv layers.
            mask_dim: number of output channels for the final conv layer.
            norm (str or callable): normalization for all conv layers
        """
        super().__init__()
        transformer_input_shape = {k: v for k, v in input_shape.items() if k in transformer_in_features}

        # this is the input shape of pixel decoder  # ShapeSpec: [channels, height, width, stride]
        input_shape = sorted(input_shape.items(), key=lambda x: x[1][-1])
        self.in_features = [k for k, v in input_shape]  # starting from "res2" to "res5"
        self.feature_strides = [v[-1] for k, v in input_shape]
        self.feature_channels = [v[0] for k, v in input_shape]

        # this is the input shape of transformer encoder (could use less features than pixel decoder
        transformer_input_shape = sorted(transformer_input_shape.items(), key=lambda x: x[1][-1])
        self.transformer_in_features = [k for k, v in transformer_input_shape]  # starting from "res2" to "res5"
        transformer_in_channels = [v[0] for k, v in transformer_input_shape]
        self.transformer_feature_strides = [v[-1] for k, v in transformer_input_shape]  # to decide extra FPN layers

        self.transformer_num_feature_levels = 3  # TODO switch with len(self.transformer_in_features)
        if self.transformer_num_feature_levels > 1:
            input_proj_list = []
            # from low resolution to high resolution (res5 -> res2)
            for in_channels in transformer_in_channels[::-1][:-1]:  # TODO remove [:-1]
                input_proj_list.append(
                    nn.Sequential(
                        nn.Conv2d(in_channels, conv_dim, kernel_size=1),
                        nn.GroupNorm(32, conv_dim),
                    )
                )
            self.input_convs = nn.ModuleList(input_proj_list)
        else:
            self.input_convs = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Conv2d(transformer_in_channels[-1], conv_dim, kernel_size=1),
                        nn.GroupNorm(32, conv_dim),
                    )
                ]
            )

        for proj in self.input_convs:
            nn.init.xavier_uniform_(proj[0].weight, gain=1)
            nn.init.constant_(proj[0].bias, 0)

        self.encoder = MSDeformAttnTransformerEncoderOnly(
            d_model=conv_dim,
            dropout=transformer_dropout,
            nhead=transformer_nheads,
            dim_feedforward=transformer_dim_feedforward,
            num_encoder_layers=transformer_enc_layers,
            num_feature_levels=self.transformer_num_feature_levels,
        )
        N_steps = conv_dim // 2
        self.pe_layer = PositionEmbeddingSine(N_steps, normalize=True)

        self.mask_dim = mask_dim
        # use 1x1 conv instead
        self.mask_feature = Conv2d(
            conv_dim,
            mask_dim,
            kernel_size=1,
            stride=1,
            padding=0,
        )
        c2_xavier_fill(self.mask_feature)

        self.maskformer_num_feature_levels = 3  # always use 3 scales
        self.common_stride = common_stride

        # extra fpn levels
        stride = min(self.transformer_feature_strides)
        self.num_fpn_levels = int(np.log2(stride) - np.log2(self.common_stride))

        lateral_convs = []
        output_convs = []

        use_bias = norm == ""
        for idx, in_channels in enumerate(self.feature_channels[:1]):  # TODO self.num_fpn_levels]):
            lateral_norm = get_norm(norm, conv_dim)
            output_norm = get_norm(norm, conv_dim)

            lateral_conv = Conv2d(in_channels, conv_dim, kernel_size=1, bias=use_bias, norm=lateral_norm)
            output_conv = Conv2d(
                conv_dim,
                conv_dim,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=use_bias,
                norm=output_norm,
                activation=F.relu,
            )
            c2_xavier_fill(lateral_conv)
            c2_xavier_fill(output_conv)
            # self.add_module("lateral_convs".format(idx + 1), lateral_conv)  # TODO replace "adapter_{}"
            # self.add_module("output_convs".format(idx + 1), output_conv)  # TODO replace layer_{}""

            lateral_convs.append(lateral_conv)
            output_convs.append(output_conv)
        # Place convs into top-down order (from low to high resolution)
        # to make the top-down computation in forward clearer.
        self.lateral_convs = nn.ModuleList(lateral_convs[::-1])
        self.output_convs = nn.ModuleList(output_convs[::-1])

    @autocast(device_type="cuda", enabled=False)
    def forward_features(self, features):
        srcs = []
        pos = []
        # Reverse feature maps into top-down order (from low to high resolution)
        for idx, f in enumerate(self.transformer_in_features[::-1][:-1]):  # TODO remove [:-1]
            x = features[f].float()  # deformable detr does not support half precision
            srcs.append(self.input_convs[idx](x))
            pos.append(self.pe_layer(x))

        y, spatial_shapes, level_start_index = self.encoder(srcs, pos)
        bs = y.shape[0]

        split_size_or_sections = [None] * self.transformer_num_feature_levels
        for i in range(self.transformer_num_feature_levels):
            if i < self.transformer_num_feature_levels - 1:
                split_size_or_sections[i] = level_start_index[i + 1] - level_start_index[i]
            else:
                split_size_or_sections[i] = y.shape[1] - level_start_index[i]
        y = torch.split(y, split_size_or_sections, dim=1)

        out = []
        multi_scale_features = []
        num_cur_levels = 0
        for i, z in enumerate(y):
            out.append(z.transpose(1, 2).view(bs, -1, spatial_shapes[i][0], spatial_shapes[i][1]))

        # append `out` with extra FPN levels
        # Reverse feature maps into top-down order (from low to high resolution)
        for idx, f in enumerate(self.in_features[0]):  # TODO re put [:self.num_fpn_levels][::-1]):
            x = features[f].float()
            lateral_conv = self.lateral_convs[idx]
            output_conv = self.output_convs[idx]
            cur_fpn = lateral_conv(x)
            # Following FPN implementation, we use nearest upsampling here
            y = cur_fpn + F.interpolate(out[-1], size=cur_fpn.shape[-2:], mode="bilinear", align_corners=False)
            y = output_conv(y)
            out.append(y)

        for o in out:
            if num_cur_levels < self.maskformer_num_feature_levels:
                multi_scale_features.append(o)
                num_cur_levels += 1

        return self.mask_feature(out[-1]), out[0], multi_scale_features
'''

# ============================================================================
# SOURCE: dinov3.eval.segmentation.models.utils
# ============================================================================
_SOURCES['dinov3.eval.segmentation.models.utils'] = r''''''
_PACKAGES.add('dinov3.eval.segmentation.models.utils')

# ============================================================================
# SOURCE: dinov3.eval.segmentation.models.utils.batch_norm
# ============================================================================
_SOURCES['dinov3.eval.segmentation.models.utils.batch_norm'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

# Copyright (c) Facebook, Inc. and its affiliates.
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn import BatchNorm2d

import dinov3.distributed as distributed


class FrozenBatchNorm2d(nn.Module):
    """
    BatchNorm2d where the batch statistics and the affine parameters are fixed.

    It contains non-trainable buffers called
    "weight" and "bias", "running_mean", "running_var",
    initialized to perform identity transformation.

    The pre-trained backbone models from Caffe2 only contain "weight" and "bias",
    which are computed from the original four parameters of BN.
    The affine transform `x * weight + bias` will perform the equivalent
    computation of `(x - running_mean) / sqrt(running_var) * weight + bias`.
    When loading a backbone model from Caffe2, "running_mean" and "running_var"
    will be left unchanged as identity transformation.

    Other pre-trained backbone models may contain all 4 parameters.

    The forward is implemented by `F.batch_norm(..., training=False)`.
    """

    _version = 3

    def __init__(self, num_features, eps=1e-5):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.register_buffer("weight", torch.ones(num_features))
        self.register_buffer("bias", torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features) - eps)
        self.register_buffer("num_batches_tracked", None)

    def forward(self, x):
        if x.requires_grad:
            # When gradients are needed, F.batch_norm will use extra memory
            # because its backward op computes gradients for weight/bias as well.
            scale = self.weight * (self.running_var + self.eps).rsqrt()
            bias = self.bias - self.running_mean * scale
            scale = scale.reshape(1, -1, 1, 1)
            bias = bias.reshape(1, -1, 1, 1)
            out_dtype = x.dtype  # may be half
            return x * scale.to(out_dtype) + bias.to(out_dtype)
        else:
            # When gradients are not needed, F.batch_norm is a single fused op
            # and provide more optimization opportunities.
            return F.batch_norm(
                x,
                self.running_mean,
                self.running_var,
                self.weight,
                self.bias,
                training=False,
                eps=self.eps,
            )

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        version = local_metadata.get("version", None)

        if version is None or version < 2:
            # No running_mean/var in early versions
            # This will silent the warnings
            if prefix + "running_mean" not in state_dict:
                state_dict[prefix + "running_mean"] = torch.zeros_like(self.running_mean)
            if prefix + "running_var" not in state_dict:
                state_dict[prefix + "running_var"] = torch.ones_like(self.running_var)

        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def __repr__(self):
        return "FrozenBatchNorm2d(num_features={}, eps={})".format(self.num_features, self.eps)

    @classmethod
    def convert_frozen_batchnorm(cls, module):
        """
        Convert all BatchNorm/SyncBatchNorm in module into FrozenBatchNorm.

        Args:
            module (torch.nn.Module):

        Returns:
            If module is BatchNorm/SyncBatchNorm, returns a new module.
            Otherwise, in-place convert module and return it.

        Similar to convert_sync_batchnorm in
        https://github.com/pytorch/pytorch/blob/master/torch/nn/modules/batchnorm.py
        """
        bn_module = nn.modules.batchnorm
        bn_module = (bn_module.BatchNorm2d, bn_module.SyncBatchNorm)
        res = module
        if isinstance(module, bn_module):
            res = cls(module.num_features)
            if module.affine:
                res.weight.data = module.weight.data.clone().detach()
                res.bias.data = module.bias.data.clone().detach()
            res.running_mean.data = module.running_mean.data
            res.running_var.data = module.running_var.data
            res.eps = module.eps
            res.num_batches_tracked = module.num_batches_tracked
        else:
            for name, child in module.named_children():
                new_child = cls.convert_frozen_batchnorm(child)
                if new_child is not child:
                    res.add_module(name, new_child)
        return res

    @classmethod
    def convert_frozenbatchnorm2d_to_batchnorm2d(cls, module: nn.Module) -> nn.Module:
        """
        Convert all FrozenBatchNorm2d to BatchNorm2d

        Args:
            module (torch.nn.Module):

        Returns:
            If module is FrozenBatchNorm2d, returns a new module.
            Otherwise, in-place convert module and return it.

        This is needed for quantization.
        """

        res = module
        if isinstance(module, FrozenBatchNorm2d):
            res = torch.nn.BatchNorm2d(module.num_features, module.eps)

            res.weight.data = module.weight.data.clone().detach()
            res.bias.data = module.bias.data.clone().detach()
            res.running_mean.data = module.running_mean.data.clone().detach()
            res.running_var.data = module.running_var.data.clone().detach()
            res.eps = module.eps
            res.num_batches_tracked = module.num_batches_tracked
        else:
            for name, child in module.named_children():
                new_child = cls.convert_frozenbatchnorm2d_to_batchnorm2d(child)
                if new_child is not child:
                    res.add_module(name, new_child)
        return res


def get_norm(norm, out_channels):
    """
    Args:
        norm (str or callable): either one of BN, SyncBN, FrozenBN, GN;
            or a callable that takes a channel number and returns
            the normalization layer as a nn.Module.

    Returns:
        nn.Module or None: the normalization layer
    """
    if norm is None:
        return None
    if isinstance(norm, str):
        if len(norm) == 0:
            return None
        norm = {
            "BN": BatchNorm2d,
            # Fixed in https://github.com/pytorch/pytorch/pull/36382
            "SyncBN": nn.SyncBatchNorm,
            "FrozenBN": FrozenBatchNorm2d,
            "GN": lambda channels: nn.GroupNorm(32, channels),
            # for debugging:
            "nnSyncBN": nn.SyncBatchNorm,
            "naiveSyncBN": NaiveSyncBatchNorm,
            # expose stats_mode N as an option to caller, required for zero-len inputs
            "naiveSyncBN_N": lambda channels: NaiveSyncBatchNorm(channels, stats_mode="N"),
            "LN": lambda channels: LayerNorm(channels),
        }[norm]
    return norm(out_channels)


class NaiveSyncBatchNorm(BatchNorm2d):
    """
    In PyTorch<=1.5, ``nn.SyncBatchNorm`` has incorrect gradient
    when the batch size on each worker is different.
    (e.g., when scale augmentation is used, or when it is applied to mask head).

    This is a slower but correct alternative to `nn.SyncBatchNorm`.

    Note:
        There isn't a single definition of Sync BatchNorm.

        When ``stats_mode==""``, this module computes overall statistics by using
        statistics of each worker with equal weight.  The result is true statistics
        of all samples (as if they are all on one worker) only when all workers
        have the same (N, H, W). This mode does not support inputs with zero batch size.

        When ``stats_mode=="N"``, this module computes overall statistics by weighting
        the statistics of each worker by their ``N``. The result is true statistics
        of all samples (as if they are all on one worker) only when all workers
        have the same (H, W). It is slower than ``stats_mode==""``.

        Even though the result of this module may not be the true statistics of all samples,
        it may still be reasonable because it might be preferrable to assign equal weights
        to all workers, regardless of their (H, W) dimension, instead of putting larger weight
        on larger images. From preliminary experiments, little difference is found between such
        a simplified implementation and an accurate computation of overall mean & variance.
    """

    def __init__(self, *args, stats_mode="", **kwargs):
        super().__init__(*args, **kwargs)
        assert stats_mode in ["", "N"]
        self._stats_mode = stats_mode

    def forward(self, input):
        if distributed.get_world_size() == 1 or not self.training:
            return super().forward(input)

        B, C = input.shape[0], input.shape[1]

        half_input = input.dtype == torch.float16
        if half_input:
            # fp16 does not have good enough numerics for the reduction here
            input = input.float()
        mean = torch.mean(input, dim=[0, 2, 3])
        meansqr = torch.mean(input * input, dim=[0, 2, 3])

        if self._stats_mode == "":
            assert B > 0, 'SyncBatchNorm(stats_mode="") does not support zero batch size.'
            vec = torch.cat([mean, meansqr], dim=0)
            vec = torch.distributed.nn.all_reduce(vec) * (1.0 / dist.get_world_size())
            mean, meansqr = torch.split(vec, C)
            momentum = self.momentum
        else:
            if B == 0:
                vec = torch.zeros([2 * C + 1], device=mean.device, dtype=mean.dtype)
                vec = vec + input.sum()  # make sure there is gradient w.r.t input
            else:
                vec = torch.cat(
                    [
                        mean,
                        meansqr,
                        torch.ones([1], device=mean.device, dtype=mean.dtype),
                    ],
                    dim=0,
                )
            vec = torch.distributed.nn.all_reduce(vec * B)

            total_batch = vec[-1].detach()
            momentum = total_batch.clamp(max=1) * self.momentum  # no update if total_batch is 0
            mean, meansqr, _ = torch.split(vec / total_batch.clamp(min=1), C)  # avoid div-by-zero

        var = meansqr - mean * mean
        invstd = torch.rsqrt(var + self.eps)
        scale = self.weight * invstd
        bias = self.bias - mean * scale
        scale = scale.reshape(1, -1, 1, 1)
        bias = bias.reshape(1, -1, 1, 1)

        self.running_mean += momentum * (mean.detach() - self.running_mean)
        self.running_var += momentum * (var.detach() - self.running_var)
        ret = input * scale + bias
        if half_input:
            ret = ret.half()
        return ret


class CycleBatchNormList(nn.ModuleList):
    """
    Implement domain-specific BatchNorm by cycling.

    When a BatchNorm layer is used for multiple input domains or input
    features, it might need to maintain a separate test-time statistics
    for each domain. See Sec 5.2 in :paper:`rethinking-batchnorm`.

    This module implements it by using N separate BN layers
    and it cycles through them every time a forward() is called.

    NOTE: The caller of this module MUST guarantee to always call
    this module by multiple of N times. Otherwise its test-time statistics
    will be incorrect.
    """

    def __init__(self, length: int, bn_class=nn.BatchNorm2d, **kwargs):
        """
        Args:
            length: number of BatchNorm layers to cycle.
            bn_class: the BatchNorm class to use
            kwargs: arguments of the BatchNorm class, such as num_features.
        """
        self._affine = kwargs.pop("affine", True)
        super().__init__([bn_class(**kwargs, affine=False) for k in range(length)])
        if self._affine:
            # shared affine, domain-specific BN
            channels = self[0].num_features
            self.weight = nn.Parameter(torch.ones(channels))
            self.bias = nn.Parameter(torch.zeros(channels))
        self._pos = 0

    def forward(self, x):
        ret = self[self._pos](x)
        self._pos = (self._pos + 1) % len(self)

        if self._affine:
            w = self.weight.reshape(1, -1, 1, 1)
            b = self.bias.reshape(1, -1, 1, 1)
            return ret * w + b
        else:
            return ret

    def extra_repr(self):
        return f"affine={self._affine}"


class LayerNorm(nn.Module):
    """
    A LayerNorm variant, popularized by Transformers, that performs point-wise mean and
    variance normalization over the channel dimension for inputs that have shape
    (batch_size, channels, height, width).
    https://github.com/facebookresearch/ConvNeXt/blob/d1fa8f6fef0a165b27399986cc2bdacc92777e40/models/convnext.py#L119  # noqa B950
    """

    def __init__(self, normalized_shape, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x
'''

# ============================================================================
# SOURCE: dinov3.eval.segmentation.models.utils.ms_deform_attn
# ============================================================================
_SOURCES['dinov3.eval.segmentation.models.utils.ms_deform_attn'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import math
import warnings

import torch
import torch.nn.functional as F
from torch import nn
from torch.autograd import Function
from torch.amp import custom_fwd, custom_bwd

from torch.autograd.function import once_differentiable
from torch.nn.init import constant_, xavier_uniform_

try:
    import MultiScaleDeformableAttention as MSDA
except ImportError:
    # if we just care about inference, we don't need
    # the compiled extension for multi-scale deformable attention
    MSDA = None


class MSDeformAttnFunction(Function):
    @staticmethod
    @custom_fwd(device_type="cuda", cast_inputs=torch.float32)
    def forward(
        ctx, value, value_spatial_shapes, value_level_start_index, sampling_locations, attention_weights, im2col_step
    ):
        ctx.im2col_step = im2col_step
        output = ms_deform_attn_core_pytorch(
            value,
            value_spatial_shapes,
            #  value_level_start_index,
            sampling_locations,
            attention_weights,
        )
        ctx.save_for_backward(
            value, value_spatial_shapes, value_level_start_index, sampling_locations, attention_weights
        )
        return output

    @staticmethod
    @once_differentiable
    @custom_bwd(device_type="cuda")
    def backward(ctx, grad_output):
        if MSDA is None:
            raise RuntimeError(
                "MultiScaleDeformableAttention is not available, "
                "please compile with CUDA if you want to train a "
                "segmentation head with deformable attention"
            )
        value, value_spatial_shapes, value_level_start_index, sampling_locations, attention_weights = ctx.saved_tensors
        grad_value, grad_sampling_loc, grad_attn_weight = MSDA.ms_deform_attn_backward(
            value,
            value_spatial_shapes,
            value_level_start_index,
            sampling_locations,
            attention_weights,
            grad_output,
            ctx.im2col_step,
        )

        return grad_value, None, None, grad_sampling_loc, grad_attn_weight, None


def ms_deform_attn_core_pytorch(value, value_spatial_shapes, sampling_locations, attention_weights):
    # for debug and test only,
    # need to use cuda version instead
    N_, S_, M_, D_ = value.shape
    _, Lq_, M_, L_, P_, _ = sampling_locations.shape
    value_list = value.split([H_ * W_ for H_, W_ in value_spatial_shapes], dim=1)
    sampling_grids = 2 * sampling_locations - 1
    sampling_value_list = []
    for lid_, (H_, W_) in enumerate(value_spatial_shapes):
        # N_, H_*W_, M_, D_ -> N_, H_*W_, M_*D_ -> N_, M_*D_, H_*W_ -> N_*M_, D_, H_, W_
        value_l_ = value_list[lid_].flatten(2).transpose(1, 2).reshape(N_ * M_, D_, H_, W_)
        # N_, Lq_, M_, P_, 2 -> N_, M_, Lq_, P_, 2 -> N_*M_, Lq_, P_, 2
        sampling_grid_l_ = sampling_grids[:, :, :, lid_].transpose(1, 2).flatten(0, 1)
        # N_*M_, D_, Lq_, P_
        sampling_value_l_ = F.grid_sample(
            value_l_, sampling_grid_l_, mode="bilinear", padding_mode="zeros", align_corners=False
        )
        sampling_value_list.append(sampling_value_l_)
    # (N_, Lq_, M_, L_, P_) -> (N_, M_, Lq_, L_, P_) -> (N_, M_, 1, Lq_, L_*P_)
    attention_weights = attention_weights.transpose(1, 2).reshape(N_ * M_, 1, Lq_, L_ * P_)
    output = (torch.stack(sampling_value_list, dim=-2).flatten(-2) * attention_weights).sum(-1).view(N_, M_ * D_, Lq_)
    return output.transpose(1, 2).contiguous()


def _is_power_of_2(n):
    if (not isinstance(n, int)) or (n < 0):
        raise ValueError("invalid input for _is_power_of_2: {} (type: {})".format(n, type(n)))
    return (n & (n - 1) == 0) and n != 0


class MSDeformAttn(nn.Module):
    def __init__(self, d_model=256, n_levels=4, n_heads=8, n_points=4, ratio=1.0):
        """Multi-Scale Deformable Attention Module.

        :param d_model      hidden dimension
        :param n_levels     number of feature levels
        :param n_heads      number of attention heads
        :param n_points     number of sampling points per attention head per feature level
        """
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads, but got {} and {}".format(d_model, n_heads))
        _d_per_head = d_model // n_heads
        # you'd better set _d_per_head to a power of 2
        # which is more efficient in our CUDA implementation
        if not _is_power_of_2(_d_per_head):
            warnings.warn(
                "You'd better set d_model in MSDeformAttn to make "
                "the dimension of each attention head a power of 2 "
                "which is more efficient in our CUDA implementation."
            )

        self.im2col_step = 64

        self.d_model = d_model
        self.n_levels = n_levels
        self.n_heads = n_heads
        self.n_points = n_points
        self.ratio = ratio
        self.sampling_offsets = nn.Linear(d_model, n_heads * n_levels * n_points * 2)
        self.attention_weights = nn.Linear(d_model, n_heads * n_levels * n_points)
        self.value_proj = nn.Linear(d_model, int(d_model * ratio))
        self.output_proj = nn.Linear(int(d_model * ratio), d_model)

        self._reset_parameters()

    def _reset_parameters(self):
        constant_(self.sampling_offsets.weight.data, 0.0)
        thetas = torch.arange(self.n_heads, dtype=torch.float32) * (2.0 * math.pi / self.n_heads)
        grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid_init = (
            (grid_init / grid_init.abs().max(-1, keepdim=True)[0])
            .view(self.n_heads, 1, 1, 2)
            .repeat(1, self.n_levels, self.n_points, 1)
        )
        for i in range(self.n_points):
            grid_init[:, :, i, :] *= i + 1

        with torch.no_grad():
            self.sampling_offsets.bias = nn.Parameter(grid_init.view(-1))
        constant_(self.attention_weights.weight.data, 0.0)
        constant_(self.attention_weights.bias.data, 0.0)
        xavier_uniform_(self.value_proj.weight.data)
        constant_(self.value_proj.bias.data, 0.0)
        xavier_uniform_(self.output_proj.weight.data)
        constant_(self.output_proj.bias.data, 0.0)

    def forward(
        self,
        query,
        reference_points,
        input_flatten,
        input_spatial_shapes,
        input_level_start_index,
        input_padding_mask=None,
    ):
        """
        :param query                       (N, Length_{query}, C)
        :param reference_points            (N, Length_{query}, n_levels, 2), range in [0, 1], top-left (0,0), bottom-right (1, 1), including padding area
                                        or (N, Length_{query}, n_levels, 4), add additional (w, h) to form reference boxes
        :param input_flatten               (N, \\sum_{l=0}^{L-1} H_l \\cdot W_l, C)
        :param input_spatial_shapes        (n_levels, 2), [(H_0, W_0), (H_1, W_1), ..., (H_{L-1}, W_{L-1})]
        :param input_level_start_index     (n_levels, ), [0, H_0*W_0, H_0*W_0+H_1*W_1, H_0*W_0+H_1*W_1+H_2*W_2, ..., H_0*W_0+H_1*W_1+...+H_{L-1}*W_{L-1}]
        :param input_padding_mask          (N, \\sum_{l=0}^{L-1} H_l \\cdot W_l), True for padding elements, False for non-padding elements

        :return output                     (N, Length_{query}, C)
        """

        N, Len_q, _ = query.shape
        N, Len_in, _ = input_flatten.shape
        assert (input_spatial_shapes[:, 0] * input_spatial_shapes[:, 1]).sum() == Len_in

        value = self.value_proj(input_flatten)
        if input_padding_mask is not None:
            value = value.masked_fill(input_padding_mask[..., None], float(0))

        value = value.view(N, Len_in, self.n_heads, int(self.ratio * self.d_model) // self.n_heads)
        sampling_offsets = self.sampling_offsets(query).view(N, Len_q, self.n_heads, self.n_levels, self.n_points, 2)
        attention_weights = self.attention_weights(query).view(N, Len_q, self.n_heads, self.n_levels * self.n_points)
        attention_weights = F.softmax(attention_weights, -1).view(N, Len_q, self.n_heads, self.n_levels, self.n_points)

        if reference_points.shape[-1] == 2:
            offset_normalizer = torch.stack([input_spatial_shapes[..., 1], input_spatial_shapes[..., 0]], -1)
            sampling_locations = (
                reference_points[:, :, None, :, None, :]
                + sampling_offsets / offset_normalizer[None, None, None, :, None, :]
            )
        elif reference_points.shape[-1] == 4:
            sampling_locations = (
                reference_points[:, :, None, :, None, :2]
                + sampling_offsets / self.n_points * reference_points[:, :, None, :, None, 2:] * 0.5
            )
        else:
            raise ValueError(
                "Last dim of reference_points must be 2 or 4, but get {} instead.".format(reference_points.shape[-1])
            )
        output = MSDeformAttnFunction.apply(
            value,
            input_spatial_shapes,
            input_level_start_index,
            sampling_locations,
            attention_weights,
            self.im2col_step,
        )
        output = self.output_proj(output)
        return output
'''

# ============================================================================
# SOURCE: dinov3.eval.segmentation.models.utils.position_encoding
# ============================================================================
_SOURCES['dinov3.eval.segmentation.models.utils.position_encoding'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

# Copyright (c) Facebook, Inc. and its affiliates.
# # Modified by Bowen Cheng from: https://github.com/facebookresearch/detr/blob/master/models/position_encoding.py
"""
Various positional encodings for the transformer.
"""

import math

import torch
from torch import nn


class PositionEmbeddingSine(nn.Module):
    """
    This is a more standard version of the position embedding, very similar to the one
    used by the Attention is all you need paper, generalized to work on images.
    """

    def __init__(self, num_pos_feats=64, temperature=10000, normalize=False, scale=None):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        if scale is not None and normalize is False:
            raise ValueError("normalize should be True if scale is passed")
        if scale is None:
            scale = 2 * math.pi
        self.scale = scale

    def forward(self, x, mask=None):
        if mask is None:
            mask = torch.zeros((x.size(0), x.size(2), x.size(3)), device=x.device, dtype=torch.bool)
        not_mask = ~mask
        y_embed = not_mask.cumsum(1, dtype=torch.float32)
        x_embed = not_mask.cumsum(2, dtype=torch.float32)
        if self.normalize:
            eps = 1e-6
            y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale
            x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale

        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)

        pos_x = x_embed[:, :, :, None] / dim_t
        pos_y = y_embed[:, :, :, None] / dim_t
        pos_x = torch.stack((pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos_y = torch.stack((pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos = torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)
        return pos

    def __repr__(self, _repr_indent=4):
        head = "Positional encoding " + self.__class__.__name__
        body = [
            "num_pos_feats: {}".format(self.num_pos_feats),
            "temperature: {}".format(self.temperature),
            "normalize: {}".format(self.normalize),
            "scale: {}".format(self.scale),
        ]
        # _repr_indent = 4
        lines = [head] + [" " * _repr_indent + line for line in body]
        return "\n".join(lines)
'''

# ============================================================================
# SOURCE: dinov3.eval.segmentation.models.utils.transformer
# ============================================================================
_SOURCES['dinov3.eval.segmentation.models.utils.transformer'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

# Copyright (c) Facebook, Inc. and its affiliates.
# Modified by Bowen Cheng from: https://github.com/facebookresearch/detr/blob/master/models/transformer.py
"""
Transformer class.

Copy-paste from torch.nn.Transformer with modifications:
    * positional encodings are passed in MHattention
    * extra LN at the end of encoder is removed
    * decoder returns a stack of activations from all decoding layers
"""

import copy
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class Transformer(nn.Module):
    def __init__(
        self,
        d_model=512,
        nhead=8,
        num_encoder_layers=6,
        num_decoder_layers=6,
        dim_feedforward=2048,
        dropout=0.1,
        activation="relu",
        normalize_before=False,
        return_intermediate_dec=False,
    ):
        super().__init__()

        encoder_layer = TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, activation, normalize_before)
        encoder_norm = nn.LayerNorm(d_model) if normalize_before else None
        self.encoder = TransformerEncoder(encoder_layer, num_encoder_layers, encoder_norm)

        decoder_layer = TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout, activation, normalize_before)
        decoder_norm = nn.LayerNorm(d_model)
        self.decoder = TransformerDecoder(
            decoder_layer,
            num_decoder_layers,
            decoder_norm,
            return_intermediate=return_intermediate_dec,
        )

        self._reset_parameters()

        self.d_model = d_model
        self.nhead = nhead

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, src, mask, query_embed, pos_embed):
        # flatten NxCxHxW to HWxNxC
        bs, c, h, w = src.shape
        src = src.flatten(2).permute(2, 0, 1)
        pos_embed = pos_embed.flatten(2).permute(2, 0, 1)
        query_embed = query_embed.unsqueeze(1).repeat(1, bs, 1)
        if mask is not None:
            mask = mask.flatten(1)

        tgt = torch.zeros_like(query_embed)
        memory = self.encoder(src, src_key_padding_mask=mask, pos=pos_embed)
        hs = self.decoder(tgt, memory, memory_key_padding_mask=mask, pos=pos_embed, query_pos=query_embed)
        return hs.transpose(1, 2), memory.permute(1, 2, 0).view(bs, c, h, w)


class TransformerEncoder(nn.Module):
    def __init__(self, encoder_layer, num_layers, norm=None):
        super().__init__()
        self.layers = _get_clones(encoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm

    def forward(
        self,
        src,
        mask: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
    ):
        output = src

        for layer in self.layers:
            output = layer(output, src_mask=mask, src_key_padding_mask=src_key_padding_mask, pos=pos)

        if self.norm is not None:
            output = self.norm(output)

        return output


class TransformerDecoder(nn.Module):
    def __init__(self, decoder_layer, num_layers, norm=None, return_intermediate=False):
        super().__init__()
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm
        self.return_intermediate = return_intermediate

    def forward(
        self,
        tgt,
        memory,
        tgt_mask: Optional[Tensor] = None,
        memory_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None,
    ):
        output = tgt

        intermediate = []

        for layer in self.layers:
            output = layer(
                output,
                memory,
                tgt_mask=tgt_mask,
                memory_mask=memory_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=memory_key_padding_mask,
                pos=pos,
                query_pos=query_pos,
            )
            if self.return_intermediate:
                intermediate.append(self.norm(output))

        if self.norm is not None:
            output = self.norm(output)
            if self.return_intermediate:
                intermediate.pop()
                intermediate.append(output)

        if self.return_intermediate:
            return torch.stack(intermediate)

        return output.unsqueeze(0)


class TransformerEncoderLayer(nn.Module):
    def __init__(
        self,
        d_model,
        nhead,
        dim_feedforward=2048,
        dropout=0.1,
        activation="relu",
        normalize_before=False,
    ):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward_post(
        self,
        src,
        src_mask: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
    ):
        q = k = self.with_pos_embed(src, pos)
        src2 = self.self_attn(q, k, value=src, attn_mask=src_mask, key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        return src

    def forward_pre(
        self,
        src,
        src_mask: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
    ):
        src2 = self.norm1(src)
        q = k = self.with_pos_embed(src2, pos)
        src2 = self.self_attn(q, k, value=src2, attn_mask=src_mask, key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(src2)
        src2 = self.norm2(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src2))))
        src = src + self.dropout2(src2)
        return src

    def forward(
        self,
        src,
        src_mask: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
    ):
        if self.normalize_before:
            return self.forward_pre(src, src_mask, src_key_padding_mask, pos)
        return self.forward_post(src, src_mask, src_key_padding_mask, pos)


class TransformerDecoderLayer(nn.Module):
    def __init__(
        self,
        d_model,
        nhead,
        dim_feedforward=2048,
        dropout=0.1,
        activation="relu",
        normalize_before=False,
    ):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward_post(
        self,
        tgt,
        memory,
        tgt_mask: Optional[Tensor] = None,
        memory_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None,
    ):
        q = k = self.with_pos_embed(tgt, query_pos)
        tgt2 = self.self_attn(q, k, value=tgt, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask)[0]
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)
        tgt2 = self.multihead_attn(
            query=self.with_pos_embed(tgt, query_pos),
            key=self.with_pos_embed(memory, pos),
            value=memory,
            attn_mask=memory_mask,
            key_padding_mask=memory_key_padding_mask,
        )[0]
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)
        return tgt

    def forward_pre(
        self,
        tgt,
        memory,
        tgt_mask: Optional[Tensor] = None,
        memory_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None,
    ):
        tgt2 = self.norm1(tgt)
        q = k = self.with_pos_embed(tgt2, query_pos)
        tgt2 = self.self_attn(q, k, value=tgt2, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask)[0]
        tgt = tgt + self.dropout1(tgt2)
        tgt2 = self.norm2(tgt)
        tgt2 = self.multihead_attn(
            query=self.with_pos_embed(tgt2, query_pos),
            key=self.with_pos_embed(memory, pos),
            value=memory,
            attn_mask=memory_mask,
            key_padding_mask=memory_key_padding_mask,
        )[0]
        tgt = tgt + self.dropout2(tgt2)
        tgt2 = self.norm3(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt2))))
        tgt = tgt + self.dropout3(tgt2)
        return tgt

    def forward(
        self,
        tgt,
        memory,
        tgt_mask: Optional[Tensor] = None,
        memory_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None,
    ):
        if self.normalize_before:
            return self.forward_pre(
                tgt,
                memory,
                tgt_mask,
                memory_mask,
                tgt_key_padding_mask,
                memory_key_padding_mask,
                pos,
                query_pos,
            )
        return self.forward_post(
            tgt,
            memory,
            tgt_mask,
            memory_mask,
            tgt_key_padding_mask,
            memory_key_padding_mask,
            pos,
            query_pos,
        )


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


def _get_activation_fn(activation):
    """Return an activation function given a string"""
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(f"activation should be relu/gelu, not {activation}.")
'''

# ============================================================================
# SOURCE: dinov3.eval.utils
# ============================================================================
_SOURCES['dinov3.eval.utils'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import gc
import logging
import os
from enum import Enum
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch import nn
from torchmetrics import Metric

import dinov3.distributed as distributed
from dinov3.data import DatasetWithEnumeratedTargets, SamplerType, make_data_loader
from dinov3.eval.accumulators import NoOpAccumulator, ResultsAccumulator
from dinov3.logging import MetricLogger

logger = logging.getLogger("dinov3")


class LossType(Enum):
    CROSS_ENTROPY = "cross_entropy"
    BINARY_CROSS_ENTROPY = "binary_cross_entropy"


class ModelWithNormalize(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self._model = model

    def forward(self, samples):
        return nn.functional.normalize(self._model(samples), dim=1, p=2)


class ModelWithMultiScale(torch.nn.Module):
    def __init__(self, model: torch.nn.Module, mode: str = "bilinear") -> None:
        super().__init__()
        self._model = model
        self._mode = mode

    def forward(self, samples):
        output = None
        for scale in (1, 0.5**0.5, 0.5):
            if scale == 1:
                resized_samples = samples.clone()
            else:
                resized_samples = nn.functional.interpolate(
                    samples, scale_factor=scale, mode=self._mode, align_corners=False
                )
            scale_output = self._model(resized_samples).clone()
            if output is None:
                output = scale_output
            else:
                output += scale_output
        return output / 3


def wrap_model(
    model: nn.Module,
    *,
    normalize: bool = True,
    multi_scale: bool = False,
) -> nn.Module:
    logger.info("multi-scale: {}".format("enabled" if multi_scale else "disabled"))
    if multi_scale:
        model = ModelWithMultiScale(model)

    logger.info("normalize: {}".format("enabled" if normalize else "disabled"))
    if normalize:
        model = ModelWithNormalize(model)
    return model


class ModelWithIntermediateLayers(nn.Module):
    def __init__(self, feature_model, n, autocast_ctx, reshape=False, return_class_token=True):
        super().__init__()
        self.feature_model = feature_model
        self.feature_model.eval()
        self.n = n  # Layer indices (Sequence) or n last layers (int) to take
        self.autocast_ctx = autocast_ctx
        self.reshape = reshape
        self.return_class_token = return_class_token

    def forward(self, images):
        with torch.inference_mode():
            with self.autocast_ctx():
                features = self.feature_model.get_intermediate_layers(
                    images,
                    n=self.n,
                    reshape=self.reshape,
                    return_class_token=self.return_class_token
                )
        return features


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    data_loader,
    postprocessors: Dict[str, nn.Module],
    metrics: Dict[str, Metric],
    device: torch.device,
    criterion: Optional[nn.Module] = None,
    accumulate_results: bool = False,
):
    gc.collect()  # Avoids garbage collection errors in DataLoader workers
    model.eval()
    if criterion is not None:
        criterion.eval()

    for metric in metrics.values():
        metric = metric.to(device)

    metric_logger = MetricLogger(delimiter="  ")
    header = "Test:"

    accumulator_class = ResultsAccumulator if accumulate_results else NoOpAccumulator
    accumulators = {k: accumulator_class() for k in postprocessors.keys()}

    # Dataset needs to be wrapped in fairvit.data.adapters.DatasetWithEnumeratedTargets
    for samples, (index, targets), *_ in metric_logger.log_every(data_loader, 10, header):
        samples, targets, index = samples[index >= 0], targets[index >= 0], index[index >= 0]
        if len(index) == 0:
            continue

        outputs = model(samples.to(device))
        index = index.to(device)
        targets = targets.to(device)

        if criterion is not None:
            loss = criterion(outputs, targets)
            metric_logger.update(loss=loss.item())

        for k, metric in metrics.items():
            metric_inputs = postprocessors[k](outputs, targets)
            metric.update(**metric_inputs)
            accumulators[k].update(preds=metric_inputs["preds"], target=metric_inputs["target"], index=index)

    metric_logger.synchronize_between_processes()
    logger.info(f"Averaged stats: {metric_logger}")
    stats = {k: metric.compute() for k, metric in metrics.items()}
    metric_logger_stats = {k: meter.global_avg for k, meter in metric_logger.meters.items()}

    # accumulator.accumulate() returns None for the NoOpAccumulator
    accumulated_results = {k: accumulator.accumulate() for k, accumulator in accumulators.items()}

    return metric_logger_stats, stats, accumulated_results


def all_gather_and_flatten(tensor_rank):
    tensor_all_ranks = torch.empty(
        distributed.get_world_size(),
        *tensor_rank.shape,
        dtype=tensor_rank.dtype,
        device=tensor_rank.device,
    )
    tensor_list = list(tensor_all_ranks.unbind(0))
    torch.distributed.all_gather(tensor_list, tensor_rank.contiguous())
    return tensor_all_ranks.flatten(end_dim=1)


def extract_features(model, dataset, batch_size, num_workers, gather_on_cpu=False):
    dataset_with_enumerated_targets = DatasetWithEnumeratedTargets(dataset)
    sample_count = len(dataset_with_enumerated_targets)
    data_loader = make_data_loader(
        dataset=dataset_with_enumerated_targets,
        batch_size=batch_size,
        num_workers=num_workers,
        sampler_type=SamplerType.DISTRIBUTED,
        drop_last=False,
        shuffle=False,
    )
    return extract_features_with_dataloader(model, data_loader, sample_count, gather_on_cpu)


@torch.inference_mode()
def extract_features_with_dataloader(model, data_loader, sample_count, gather_on_cpu=False):
    gather_device = torch.device("cpu") if gather_on_cpu else torch.device("cuda")
    metric_logger = MetricLogger(delimiter="  ")
    features, all_labels = None, None
    for samples, (index, labels_rank) in metric_logger.log_every(data_loader, 10):
        samples = samples.cuda(non_blocking=True)
        labels_rank = labels_rank.cuda(non_blocking=True)
        index = index.cuda(non_blocking=True)
        features_rank = model(samples).float()

        # init storage feature matrix
        if features is None:
            features = torch.zeros(sample_count, features_rank.shape[-1], device=gather_device)
            labels_shape = list(labels_rank.shape)
            labels_shape[0] = sample_count
            all_labels = torch.full(labels_shape, fill_value=-1, device=gather_device)
            logger.info(f"Storing features into tensor of shape {features.shape}")

        # share indexes, features and labels between processes
        index_all = all_gather_and_flatten(index).to(gather_device)
        features_all_ranks = all_gather_and_flatten(features_rank).to(gather_device)
        labels_all_ranks = all_gather_and_flatten(labels_rank).to(gather_device)

        # update storage feature matrix
        if len(index_all) > 0:
            features.index_copy_(0, index_all, features_all_ranks)
            all_labels.index_copy_(0, index_all, labels_all_ranks)

    logger.info(f"Features Shape {features.shape}")
    logger.info(f"Labels Shape {all_labels.shape}")

    return features, all_labels


def save_features_dict(features_dict: Dict[str, torch.Tensor], path: str) -> None:
    logger.info(f'saving features to "{path}"')

    for key, value in features_dict.items():
        assert isinstance(key, str)
        assert isinstance(value, torch.Tensor)

    _, ext = os.path.splitext(path)
    if ext == ".pt":
        torch.save(features_dict, path)
    elif ext == ".npy":
        numpy_features_dict = {  # Convert to NumPy arrays (if possible)
            key: value.cpu().numpy() for key, value in features_dict.items()
        }
        np.save(path, numpy_features_dict, allow_pickle=True)
    else:
        raise ValueError(f'Unsupported features dict extension "{ext}"')


def load_features_dict(path: str) -> Dict[str, torch.Tensor]:
    logger.info(f'loading features from "{path}"')

    _, ext = os.path.splitext(path)
    if ext == ".pt":
        features_dict = torch.load(path)
    elif ext == ".npy":
        numpy_features_dict = np.load(path, allow_pickle=True).item()
        features_dict = {key: torch.from_numpy(value) for key, value in numpy_features_dict.items()}
    else:
        raise ValueError(f'Unsupported features dict extension "{ext}"')

    for key, value in features_dict.items():
        assert isinstance(key, str)
        assert isinstance(value, torch.Tensor)

    return features_dict


def average_metrics(eval_metrics_dict: dict[Any, dict[str, torch.Tensor]], ignore_keys: List[str] = []):
    """
    Function that computes the average and the std on a metrics dict.
    A linear evaluation dictionary contains "best_classifier",
    so this specific key is removed for computing aggregated metrics.
    """
    output_metrics_dict = {}
    metrics = [metric for metric in eval_metrics_dict[0].keys() if metric not in ignore_keys]
    for metric in metrics:
        stats_tensor = torch.tensor([stat[metric] for stat in eval_metrics_dict.values()])
        output_metrics_dict[metric + "_mean"] = stats_tensor.mean().item()
        output_metrics_dict[metric + "_std"] = torch.std(stats_tensor).item()

    return output_metrics_dict


def save_results(
    preds: torch.Tensor,
    target: torch.Tensor,
    output_dir: str,
    filename_suffix: Optional[str] = None,
) -> None:
    """
    Helper to save predictions from a model and their associated targets, aligned by their index
    """
    filename_suffix = "" if filename_suffix is None else f"_{filename_suffix}"
    preds_filename = f"preds{filename_suffix}.npy"
    target_filename = f"target{filename_suffix}.npy"
    preds_path = os.path.join(output_dir, preds_filename)
    target_path = os.path.join(output_dir, target_filename)
    logger.info(f"Saving to {preds_path}")
    np.save(preds_path, preds.cpu().numpy())
    logger.info(f"Saving to {target_path}")
    np.save(target_path, target.cpu().numpy())
'''

# ============================================================================
# SOURCE: dinov3.hub
# ============================================================================
_SOURCES['dinov3.hub'] = r''''''
_PACKAGES.add('dinov3.hub')

# ============================================================================
# SOURCE: dinov3.hub.backbones
# ============================================================================
_SOURCES['dinov3.hub.backbones'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import os
from enum import Enum
from typing import List, Optional, Union
from urllib.parse import urlparse
from pathlib import Path

from .utils import _DINOV3_BASE_URL, _safe_load_state_dict_from_url


class Weights(Enum):
    LVD1689M = "LVD1689M"
    SAT493M = "SAT493M"


def is_url(path: str) -> bool:
    parsed = urlparse(path)
    return parsed.scheme in ("https", "file")


def convert_path_or_url_to_url(path: str) -> str:
    if is_url(path):
        return path
    return Path(path).expanduser().resolve().as_uri()


def _make_dinov3_vit_model_arch(
    *,
    patch_size: int = 16,
    compact_arch_name: str = "vitb",
):
    if "plus" in compact_arch_name:
        model_arch = compact_arch_name.replace("plus", f"{patch_size}plus")
    else:
        model_arch = f"{compact_arch_name}{patch_size}"
    return model_arch


def _make_dinov3_vit_model_url(
    *,
    patch_size: int = 16,
    compact_arch_name: str = "vitb",
    version: Optional[str] = None,
    weights: Union[Weights, str] = Weights.LVD1689M,
    hash: Optional[str] = None,
):
    model_name = "dinov3"
    model_arch = _make_dinov3_vit_model_arch(patch_size=patch_size, compact_arch_name=compact_arch_name)
    version_suffix = f"_{version}" if version else ""
    weights_name = weights.value.lower()
    hash_suffix = f"-{hash}" if hash else ""
    model_dir = f"{model_name}_{model_arch}"
    model_filename = f"{model_name}_{model_arch}_pretrain_{weights_name}{version_suffix}{hash_suffix}.pth"
    return os.path.join(_DINOV3_BASE_URL, model_dir, model_filename)


def _make_dinov3_vit(
    *,
    img_size: int = 224,
    patch_size: int = 16,
    in_chans: int = 3,
    compact_arch_name: str = "vitb",
    pos_embed_rope_base: float = 100.0,
    pos_embed_rope_min_period: float | None = None,
    pos_embed_rope_max_period: float | None = None,
    pos_embed_rope_normalize_coords: str = "separate",
    pos_embed_rope_shift_coords: float | None = None,
    pos_embed_rope_jitter_coords: float | None = None,
    pos_embed_rope_rescale_coords: float | None = None,
    pos_embed_rope_dtype: str = "fp32",
    embed_dim: int = 768,
    depth: int = 12,
    num_heads: int = 12,
    ffn_ratio: float = 4.0,
    qkv_bias: bool = True,
    drop_path_rate: float = 0.0,
    layerscale_init: float | None = None,
    norm_layer: str = "layernorm",
    ffn_layer: str = "mlp",
    ffn_bias: bool = True,
    proj_bias: bool = True,
    n_storage_tokens: int = 0,
    mask_k_bias: bool = False,
    pretrained: bool = True,
    version: Optional[str] = None,
    weights: Union[Weights, str] = Weights.LVD1689M,
    hash: Optional[str] = None,
    check_hash: bool = False,
    **kwargs,
):
    from ..models.vision_transformer import DinoVisionTransformer

    vit_kwargs = dict(
        img_size=img_size,
        patch_size=patch_size,
        in_chans=in_chans,
        pos_embed_rope_base=pos_embed_rope_base,
        pos_embed_rope_min_period=pos_embed_rope_min_period,
        pos_embed_rope_max_period=pos_embed_rope_max_period,
        pos_embed_rope_normalize_coords=pos_embed_rope_normalize_coords,
        pos_embed_rope_shift_coords=pos_embed_rope_shift_coords,
        pos_embed_rope_jitter_coords=pos_embed_rope_jitter_coords,
        pos_embed_rope_rescale_coords=pos_embed_rope_rescale_coords,
        pos_embed_rope_dtype=pos_embed_rope_dtype,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        ffn_ratio=ffn_ratio,
        qkv_bias=qkv_bias,
        drop_path_rate=drop_path_rate,
        layerscale_init=layerscale_init,
        norm_layer=norm_layer,
        ffn_layer=ffn_layer,
        ffn_bias=ffn_bias,
        proj_bias=proj_bias,
        n_storage_tokens=n_storage_tokens,
        mask_k_bias=mask_k_bias,
    )
    vit_kwargs.update(**kwargs)
    model = DinoVisionTransformer(**vit_kwargs)
    if pretrained:
        if type(weights) is Weights and weights not in {Weights.LVD1689M, Weights.SAT493M}:
            raise ValueError(f"Unsupported weights for the backbone: {weights}")
        elif type(weights) is Weights:
            url = _make_dinov3_vit_model_url(
                patch_size=patch_size,
                compact_arch_name=compact_arch_name,
                version=version,
                weights=weights,
                hash=hash,
            )
        else:
            url = convert_path_or_url_to_url(weights)
        state_dict = _safe_load_state_dict_from_url(url, map_location="cpu", check_hash=check_hash)
        model.load_state_dict(state_dict, strict=True)
    else:
        model.init_weights()
    return model


def _make_dinov3_convnext_model_url(
    *,
    compact_arch_name: str = "convnext_base",
    weights: Union[Weights, str] = Weights.LVD1689M,
    hash: Optional[str] = None,
):
    model_name = "dinov3"
    weights_name = weights.value.lower()
    hash_suffix = f"-{hash}" if hash else ""

    model_dir = f"{model_name}_{compact_arch_name}"
    model_filename = f"{model_name}_{compact_arch_name}_pretrain_{weights_name}{hash_suffix}.pth"
    return os.path.join(_DINOV3_BASE_URL, model_dir, model_filename)


def _make_dinov3_convnext(
    in_chans: int = 3,
    depths: List[int] = [3, 3, 27, 3],
    dims: List[int] = [128, 256, 512, 1024],
    compact_arch_name: str = "convnext_base",
    drop_path_rate: float = 0.0,
    layer_scale_init_value: float = 1e-6,
    pretrained: bool = True,
    weights: Union[Weights, str] = Weights.LVD1689M,
    hash: Optional[str] = None,
    **kwargs,
):
    from ..models.convnext import ConvNeXt

    model_kwargs = dict(
        in_chans=in_chans,
        depths=depths,
        dims=dims,
        drop_path_rate=drop_path_rate,
        layer_scale_init_value=layer_scale_init_value,
    )
    model_kwargs.update(**kwargs)
    model = ConvNeXt(**model_kwargs)
    if pretrained:
        if type(weights) is Weights and weights not in {Weights.LVD1689M, Weights.SAT493M}:
            raise ValueError(f"Unsupported weights for the backbone: {weights}")
        elif type(weights) is Weights:
            url = _make_dinov3_convnext_model_url(
                compact_arch_name=compact_arch_name,
                weights=weights,
                hash=hash,
            )
        else:
            url = convert_path_or_url_to_url(weights)
        state_dict = _safe_load_state_dict_from_url(url, map_location="cpu")
        model.load_state_dict(state_dict, strict=True)
    return model


def dinov3_vits16(
    *,
    pretrained: bool = True,
    weights: Union[Weights, str] = Weights.LVD1689M,
    check_hash: bool = False,
    **kwargs,
):
    if "hash" not in kwargs:
        kwargs["hash"] = "08c60483"
    kwargs["version"] = None
    return _make_dinov3_vit(
        img_size=224,
        patch_size=16,
        in_chans=3,
        pos_embed_rope_base=100,
        pos_embed_rope_normalize_coords="separate",
        pos_embed_rope_rescale_coords=2,
        pos_embed_rope_dtype="fp32",
        embed_dim=384,
        depth=12,
        num_heads=6,
        ffn_ratio=4,
        qkv_bias=True,
        drop_path_rate=0.0,
        layerscale_init=1.0e-05,
        norm_layer="layernormbf16",
        ffn_layer="mlp",
        ffn_bias=True,
        proj_bias=True,
        n_storage_tokens=4,
        mask_k_bias=True,
        pretrained=pretrained,
        weights=weights,
        compact_arch_name="vits",
        check_hash=check_hash,
        **kwargs,
    )


def dinov3_vits16plus(
    *,
    pretrained: bool = True,
    weights: Union[Weights, str] = Weights.LVD1689M,
    check_hash: bool = False,
    **kwargs,
):
    if "hash" not in kwargs:
        kwargs["hash"] = "4057cbaa"
    kwargs["version"] = None
    return _make_dinov3_vit(
        img_size=224,
        patch_size=16,
        in_chans=3,
        pos_embed_rope_base=100,
        pos_embed_rope_normalize_coords="separate",
        pos_embed_rope_rescale_coords=2,
        pos_embed_rope_dtype="fp32",
        embed_dim=384,
        depth=12,
        num_heads=6,
        ffn_ratio=6,
        qkv_bias=True,
        drop_path_rate=0.0,
        layerscale_init=1.0e-05,
        norm_layer="layernormbf16",
        ffn_layer="swiglu",
        ffn_bias=True,
        proj_bias=True,
        n_storage_tokens=4,
        mask_k_bias=True,
        pretrained=pretrained,
        weights=weights,
        compact_arch_name="vitsplus",
        check_hash=check_hash,
        **kwargs,
    )


def dinov3_vitb16(
    *,
    pretrained: bool = True,
    weights: Union[Weights, str] = Weights.LVD1689M,
    check_hash: bool = False,
    **kwargs,
):
    if "hash" not in kwargs:
        kwargs["hash"] = "73cec8be"
    kwargs["version"] = None
    return _make_dinov3_vit(
        img_size=224,
        patch_size=16,
        in_chans=3,
        pos_embed_rope_base=100,
        pos_embed_rope_normalize_coords="separate",
        pos_embed_rope_rescale_coords=2,
        pos_embed_rope_dtype="fp32",
        embed_dim=768,
        depth=12,
        num_heads=12,
        ffn_ratio=4,
        qkv_bias=True,
        drop_path_rate=0.0,
        layerscale_init=1.0e-05,
        norm_layer="layernormbf16",
        ffn_layer="mlp",
        ffn_bias=True,
        proj_bias=True,
        n_storage_tokens=4,
        mask_k_bias=True,
        pretrained=pretrained,
        weights=weights,
        compact_arch_name="vitb",
        check_hash=check_hash,
        **kwargs,
    )


def dinov3_vitl16(
    *,
    pretrained: bool = True,
    weights: Union[Weights, str] = Weights.LVD1689M,
    check_hash: bool = False,
    **kwargs,
):
    untie_global_and_local_cls_norm = False
    if weights == Weights.LVD1689M:
        if "hash" not in kwargs:
            kwargs["hash"] = "8aa4cbdd"
    elif weights == Weights.SAT493M:
        if "hash" not in kwargs:
            kwargs["hash"] = "eadcf0ff"
        untie_global_and_local_cls_norm = True
    elif type(weights) is str:
        import re

        pattern = r"-(.{8}).pth"
        matches = re.findall(pattern, weights)
        if len(matches) != 1:
            raise ValueError(f"Unexpected weights specification for the ViT-L backbone: {weights}")
        hash = matches[0]
        if hash == "eadcf0ff":
            untie_global_and_local_cls_norm = True
    kwargs["version"] = None
    return _make_dinov3_vit(
        img_size=224,
        patch_size=16,
        in_chans=3,
        pos_embed_rope_base=100,
        pos_embed_rope_normalize_coords="separate",
        pos_embed_rope_rescale_coords=2,
        pos_embed_rope_dtype="fp32",
        embed_dim=1024,
        depth=24,
        num_heads=16,
        ffn_ratio=4,
        qkv_bias=True,
        drop_path_rate=0.0,
        layerscale_init=1.0e-05,
        norm_layer="layernormbf16",
        ffn_layer="mlp",
        ffn_bias=True,
        proj_bias=True,
        n_storage_tokens=4,
        mask_k_bias=True,
        untie_global_and_local_cls_norm=untie_global_and_local_cls_norm,
        pretrained=pretrained,
        weights=weights,
        compact_arch_name="vitl",
        check_hash=check_hash,
        **kwargs,
    )


def dinov3_vitl16plus(
    *,
    pretrained: bool = True,
    weights: Union[Weights, str] = Weights.LVD1689M,
    check_hash: bool = False,
    **kwargs,
):
    if "hash" not in kwargs:
        kwargs["hash"] = "46503df0"

    return _make_dinov3_vit(
        img_size=224,
        patch_size=16,
        in_chans=3,
        pos_embed_rope_base=100,
        pos_embed_rope_normalize_coords="separate",
        pos_embed_rope_rescale_coords=2,
        pos_embed_rope_dtype="fp32",
        embed_dim=1024,
        depth=24,
        num_heads=16,
        ffn_ratio=6.0,
        qkv_bias=True,
        drop_path_rate=0.0,
        layerscale_init=1.0e-05,
        norm_layer="layernormbf16",
        ffn_layer="swiglu",
        ffn_bias=True,
        proj_bias=True,
        n_storage_tokens=4,
        mask_k_bias=True,
        pretrained=pretrained,
        weights=weights,
        compact_arch_name="vitlplus",
        check_hash=check_hash,
        **kwargs,
    )


def dinov3_vith16plus(
    *,
    pretrained: bool = True,
    weights: Union[Weights, str] = Weights.LVD1689M,
    check_hash: bool = False,
    **kwargs,
):
    if "hash" not in kwargs:
        kwargs["hash"] = "7c1da9a5"

    return _make_dinov3_vit(
        img_size=224,
        patch_size=16,
        in_chans=3,
        pos_embed_rope_base=100,
        pos_embed_rope_normalize_coords="separate",
        pos_embed_rope_rescale_coords=2,
        pos_embed_rope_dtype="fp32",
        embed_dim=1280,
        depth=32,
        num_heads=20,
        ffn_ratio=6.0,
        qkv_bias=True,
        drop_path_rate=0.0,
        layerscale_init=1.0e-05,
        norm_layer="layernormbf16",
        ffn_layer="swiglu",
        ffn_bias=True,
        proj_bias=True,
        n_storage_tokens=4,
        mask_k_bias=True,
        pretrained=pretrained,
        weights=weights,
        compact_arch_name="vithplus",
        check_hash=check_hash,
        **kwargs,
    )


def dinov3_vit7b16(
    *,
    pretrained: bool = True,
    weights: Union[Weights, str] = Weights.LVD1689M,
    check_hash: bool = False,
    **kwargs,
):
    if weights == Weights.LVD1689M:
        if "hash" not in kwargs:
            kwargs["hash"] = "a955f4ea"
    elif weights == Weights.SAT493M:
        if "hash" not in kwargs:
            kwargs["hash"] = "a6675841"
    kwargs["version"] = None
    untie_global_and_local_cls_norm = True
    return _make_dinov3_vit(
        img_size=224,
        patch_size=16,
        in_chans=3,
        pos_embed_rope_base=100,
        pos_embed_rope_normalize_coords="separate",
        pos_embed_rope_rescale_coords=2,
        pos_embed_rope_dtype="fp32",
        embed_dim=4096,
        depth=40,
        num_heads=32,
        ffn_ratio=3,
        qkv_bias=False,
        drop_path_rate=0.0,
        layerscale_init=1.0e-05,
        norm_layer="layernormbf16",
        ffn_layer="swiglu64",
        ffn_bias=True,
        proj_bias=True,
        n_storage_tokens=4,
        mask_k_bias=True,
        untie_global_and_local_cls_norm=untie_global_and_local_cls_norm,
        pretrained=pretrained,
        weights=weights,
        compact_arch_name="vit7b",
        check_hash=check_hash,
        **kwargs,
    )


def dinov3_convnext_tiny(
    *,
    pretrained: bool = True,
    weights: Union[Weights, str] = Weights.LVD1689M,
    **kwargs,
):
    _hash_convnext = "21b726bb"
    if "hash" not in kwargs:
        kwargs["hash"] = _hash_convnext

    from ..models.convnext import convnext_sizes

    size_dict = convnext_sizes["tiny"]

    model = _make_dinov3_convnext(
        in_chans=3,
        depths=size_dict["depths"],
        dims=size_dict["dims"],
        compact_arch_name="convnext_tiny",
        drop_path_rate=0,
        layer_scale_init_value=1e-6,
        pretrained=pretrained,
        weights=weights,
        **kwargs,
    )
    if not pretrained:
        model.init_weights()
    return model


def dinov3_convnext_small(
    *,
    pretrained: bool = True,
    weights: Union[Weights, str] = Weights.LVD1689M,
    **kwargs,
):
    _hash_convnext = "296db49d"
    if "hash" not in kwargs:
        kwargs["hash"] = _hash_convnext

    from ..models.convnext import convnext_sizes

    size_dict = convnext_sizes["small"]

    model = _make_dinov3_convnext(
        in_chans=3,
        depths=size_dict["depths"],
        dims=size_dict["dims"],
        compact_arch_name="convnext_small",
        drop_path_rate=0,
        layer_scale_init_value=1e-6,
        pretrained=pretrained,
        weights=weights,
        **kwargs,
    )
    if not pretrained:
        model.init_weights()
    return model


def dinov3_convnext_base(
    *,
    pretrained: bool = True,
    weights: Union[Weights, str] = Weights.LVD1689M,
    **kwargs,
):
    _hash_convnext = "801f2ba9"
    if "hash" not in kwargs:
        kwargs["hash"] = _hash_convnext

    from ..models.convnext import convnext_sizes

    size_dict = convnext_sizes["base"]

    model = _make_dinov3_convnext(
        in_chans=3,
        depths=size_dict["depths"],
        dims=size_dict["dims"],
        compact_arch_name="convnext_base",
        drop_path_rate=0,
        layer_scale_init_value=1e-6,
        pretrained=pretrained,
        weights=weights,
        **kwargs,
    )
    if not pretrained:
        model.init_weights()
    return model


def dinov3_convnext_large(
    *,
    pretrained: bool = True,
    weights: Union[Weights, str] = Weights.LVD1689M,
    **kwargs,
):
    _hash_convnext = "61fa432d"
    if "hash" not in kwargs:
        kwargs["hash"] = _hash_convnext

    from ..models.convnext import convnext_sizes

    size_dict = convnext_sizes["large"]

    model = _make_dinov3_convnext(
        in_chans=3,
        depths=size_dict["depths"],
        dims=size_dict["dims"],
        compact_arch_name="convnext_large",
        drop_path_rate=0,
        layer_scale_init_value=1e-6,
        pretrained=pretrained,
        weights=weights,
        **kwargs,
    )
    if not pretrained:
        model.init_weights()
    return model
'''

# ============================================================================
# SOURCE: dinov3.hub.utils
# ============================================================================
_SOURCES['dinov3.hub.utils'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import torch


_DINOV3_BASE_URL = "https://dl.fbaipublicfiles.com/dinov3"


def _safe_load_state_dict_from_url(url: str, **kwargs):
    # See https://github.com/pytorch/pytorch/releases/tag/v2.1.0 (Misc / #98479)
    if torch.__version__ >= (2, 1):
        local_kwargs = {**kwargs, "weights_only": True}
    else:
        local_kwargs = kwargs
    return torch.hub.load_state_dict_from_url(url, **local_kwargs)
'''

# ============================================================================
# SOURCE: dinov3.layers
# ============================================================================
_SOURCES['dinov3.layers'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

from .attention import CausalSelfAttention, LinearKMaskedBias, SelfAttention
from .block import CausalSelfAttentionBlock, SelfAttentionBlock
from .ffn_layers import Mlp, SwiGLUFFN
from .fp8_linear import convert_linears_to_fp8
from .layer_scale import LayerScale
from .patch_embed import PatchEmbed
from .rms_norm import RMSNorm
from .rope_position_encoding import RopePositionEmbedding
'''
_PACKAGES.add('dinov3.layers')

# ============================================================================
# SOURCE: dinov3.layers.attention
# ============================================================================
_SOURCES['dinov3.layers.attention'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import math
from typing import List, Tuple

import torch
import torch.nn.functional as F
from dinov3.utils import cat_keep_shapes, uncat_with_shapes
from torch import Tensor, nn


# RoPE-related functions:
def rope_rotate_half(x: Tensor) -> Tensor:
    # x:   [ x0  x1  x2  x3  x4  x5]
    # out: [-x3 -x4 -x5  x0  x1  x2]
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def rope_apply(x: Tensor, sin: Tensor, cos: Tensor) -> Tensor:
    # x:   [..., D], eg [x0,     x1,   x2,   x3,   x4,   x5]
    # sin: [..., D], eg [sin0, sin1, sin2, sin0, sin1, sin2]
    # cos: [..., D], eg [cos0, cos1, cos2, cos0, cos1, cos2]
    return (x * cos) + (rope_rotate_half(x) * sin)


class LinearKMaskedBias(nn.Linear):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        o = self.out_features
        assert o % 3 == 0
        if self.bias is not None:
            self.register_buffer("bias_mask", torch.full_like(self.bias, fill_value=math.nan))

    def forward(self, input: Tensor) -> Tensor:
        masked_bias = self.bias * self.bias_mask.to(self.bias.dtype) if self.bias is not None else None
        return F.linear(input, self.weight, masked_bias)


class SelfAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        mask_k_bias: bool = False,
        device=None,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5

        linear_class = LinearKMaskedBias if mask_k_bias else nn.Linear
        self.qkv = linear_class(dim, dim * 3, bias=qkv_bias, device=device)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=proj_bias, device=device)
        self.proj_drop = nn.Dropout(proj_drop)

    def apply_rope(self, q: Tensor, k: Tensor, rope: Tensor | Tuple[Tensor, Tensor]) -> Tuple[Tensor, Tensor]:
        # All operations will use the dtype of rope, the output is cast back to the dtype of q and k
        q_dtype = q.dtype
        k_dtype = k.dtype
        sin, cos = rope
        rope_dtype = sin.dtype
        q = q.to(dtype=rope_dtype)
        k = k.to(dtype=rope_dtype)
        N = q.shape[-2]
        prefix = N - sin.shape[-2]
        assert prefix >= 0
        q_prefix = q[:, :, :prefix, :]
        q = rope_apply(q[:, :, prefix:, :], sin, cos)  # [B, head, hw, D//head]
        q = torch.cat((q_prefix, q), dim=-2)  # [B, head, N, D//head]
        k_prefix = k[:, :, :prefix, :]
        k = rope_apply(k[:, :, prefix:, :], sin, cos)  # [B, head, hw, D//head]
        k = torch.cat((k_prefix, k), dim=-2)  # [B, head, N, D//head]
        q = q.to(dtype=q_dtype)
        k = k.to(dtype=k_dtype)
        return q, k

    def forward(self, x: Tensor, attn_bias=None, rope: Tensor = None) -> Tensor:
        qkv = self.qkv(x)
        attn_v = self.compute_attention(qkv=qkv, attn_bias=attn_bias, rope=rope)
        x = self.proj(attn_v)
        x = self.proj_drop(x)
        return x

    def forward_list(self, x_list, attn_bias=None, rope_list=None) -> List[Tensor]:
        assert len(x_list) == len(rope_list)  # should be enforced by the Block
        x_flat, shapes, num_tokens = cat_keep_shapes(x_list)
        qkv_flat = self.qkv(x_flat)
        qkv_list = uncat_with_shapes(qkv_flat, shapes, num_tokens)
        att_out = []
        for _, (qkv, _, rope) in enumerate(zip(qkv_list, shapes, rope_list)):
            att_out.append(self.compute_attention(qkv, attn_bias=attn_bias, rope=rope))
        x_flat, shapes, num_tokens = cat_keep_shapes(att_out)
        x_flat = self.proj(x_flat)
        return uncat_with_shapes(x_flat, shapes, num_tokens)

    def compute_attention(self, qkv: Tensor, attn_bias=None, rope=None) -> Tensor:
        assert attn_bias is None
        B, N, _ = qkv.shape
        C = self.qkv.in_features

        qkv = qkv.reshape(B, N, 3, self.num_heads, C // self.num_heads)
        q, k, v = torch.unbind(qkv, 2)
        q, k, v = [t.transpose(1, 2) for t in [q, k, v]]
        if rope is not None:
            q, k = self.apply_rope(q, k, rope)
        x = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        x = x.transpose(1, 2)
        return x.reshape([B, N, C])


class CausalSelfAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = attn_drop
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)

    def init_weights(
        self, init_attn_std: float | None = None, init_proj_std: float | None = None, factor: float = 1.0
    ) -> None:
        init_attn_std = init_attn_std or (self.dim**-0.5)
        init_proj_std = init_proj_std or init_attn_std * factor
        nn.init.normal_(self.qkv.weight, std=init_attn_std)
        nn.init.normal_(self.proj.weight, std=init_proj_std)
        if self.qkv.bias is not None:
            nn.init.zeros_(self.qkv.bias)
        if self.proj.bias is not None:
            nn.init.zeros_(self.proj.bias)

    def forward(self, x: Tensor, is_causal: bool = True) -> Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)
        q, k, v = torch.unbind(qkv, 2)
        q, k, v = [t.transpose(1, 2) for t in [q, k, v]]
        x = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=self.attn_drop if self.training else 0, is_causal=is_causal
        )
        x = x.transpose(1, 2).contiguous().view(B, N, C)
        x = self.proj_drop(self.proj(x))
        return x
'''

# ============================================================================
# SOURCE: dinov3.layers.block
# ============================================================================
_SOURCES['dinov3.layers.block'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

from typing import Callable, List, Optional

import torch
from torch import Tensor, nn

from dinov3.utils import cat_keep_shapes, uncat_with_shapes

from .attention import CausalSelfAttention, SelfAttention
from .ffn_layers import Mlp
from .layer_scale import LayerScale  # , DropPath

torch._dynamo.config.automatic_dynamic_shapes = False
torch._dynamo.config.accumulated_cache_size_limit = 1024


class SelfAttentionBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_ratio: float = 4.0,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        ffn_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        init_values=None,
        drop_path: float = 0.0,
        act_layer: Callable[..., nn.Module] = nn.GELU,
        norm_layer: Callable[..., nn.Module] = nn.LayerNorm,
        attn_class: Callable[..., nn.Module] = SelfAttention,
        ffn_layer: Callable[..., nn.Module] = Mlp,
        mask_k_bias: bool = False,
        device=None,
    ) -> None:
        super().__init__()
        # print(f"biases: qkv: {qkv_bias}, proj: {proj_bias}, ffn: {ffn_bias}")
        self.norm1 = norm_layer(dim)
        self.attn = attn_class(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            proj_bias=proj_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
            mask_k_bias=mask_k_bias,
            device=device,
        )
        self.ls1 = LayerScale(dim, init_values=init_values, device=device) if init_values else nn.Identity()

        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * ffn_ratio)
        self.mlp = ffn_layer(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
            bias=ffn_bias,
            device=device,
        )
        self.ls2 = LayerScale(dim, init_values=init_values, device=device) if init_values else nn.Identity()

        self.sample_drop_ratio = drop_path

    @staticmethod
    def _maybe_index_rope(rope: tuple[Tensor, Tensor] | None, indices: Tensor) -> tuple[Tensor, Tensor] | None:
        if rope is None:
            return None

        sin, cos = rope
        assert sin.ndim == cos.ndim
        if sin.ndim == 4:
            # If the rope embedding has a batch dimension (is different for each batch element), index into it
            return sin[indices], cos[indices]  # [batch, heads, patches, embed_dim]
        else:
            # No batch dimension, do not index
            return sin, cos  # [heads, patches, embed_dim] or [patches, embed_dim]

    def _forward(self, x: Tensor, rope=None) -> Tensor:
        """
        This is the reference implementation for a single tensor, matching what is done below for a list.
        We call the list op on [x] instead of this function.
        """
        b, _, _ = x.shape
        sample_subset_size = max(int(b * (1 - self.sample_drop_ratio)), 1)
        residual_scale_factor = b / sample_subset_size

        if self.training and self.sample_drop_ratio > 0.0:
            indices_1 = (torch.randperm(b, device=x.device))[:sample_subset_size]

            x_subset_1 = x[indices_1]
            rope_subset = self._maybe_index_rope(rope, indices_1)
            residual_1 = self.attn(self.norm1(x_subset_1), rope=rope_subset)

            x_attn = torch.index_add(
                x,
                dim=0,
                source=self.ls1(residual_1),
                index=indices_1,
                alpha=residual_scale_factor,
            )

            indices_2 = (torch.randperm(b, device=x.device))[:sample_subset_size]

            x_subset_2 = x_attn[indices_2]
            residual_2 = self.mlp(self.norm2(x_subset_2))

            x_ffn = torch.index_add(
                x_attn,
                dim=0,
                source=self.ls2(residual_2),
                index=indices_2,
                alpha=residual_scale_factor,
            )
        else:
            x_attn = x + self.ls1(self.attn(self.norm1(x), rope=rope))
            x_ffn = x_attn + self.ls2(self.mlp(self.norm2(x_attn)))

        return x_ffn

    def _forward_list(self, x_list: List[Tensor], rope_list=None) -> List[Tensor]:
        """
        This list operator concatenates the tokens from the list of inputs together to save
        on the elementwise operations. Torch-compile memory-planning allows hiding the overhead
        related to concat ops.
        """
        b_list = [x.shape[0] for x in x_list]
        sample_subset_sizes = [max(int(b * (1 - self.sample_drop_ratio)), 1) for b in b_list]
        residual_scale_factors = [b / sample_subset_size for b, sample_subset_size in zip(b_list, sample_subset_sizes)]

        if self.training and self.sample_drop_ratio > 0.0:
            indices_1_list = [
                (torch.randperm(b, device=x.device))[:sample_subset_size]
                for x, b, sample_subset_size in zip(x_list, b_list, sample_subset_sizes)
            ]
            x_subset_1_list = [x[indices_1] for x, indices_1 in zip(x_list, indices_1_list)]

            if rope_list is not None:
                rope_subset_list = [
                    self._maybe_index_rope(rope, indices_1) for rope, indices_1 in zip(rope_list, indices_1_list)
                ]
            else:
                rope_subset_list = rope_list

            flattened, shapes, num_tokens = cat_keep_shapes(x_subset_1_list)
            norm1 = uncat_with_shapes(self.norm1(flattened), shapes, num_tokens)
            residual_1_list = self.attn.forward_list(norm1, rope_list=rope_subset_list)

            x_attn_list = [
                torch.index_add(
                    x,
                    dim=0,
                    source=self.ls1(residual_1),
                    index=indices_1,
                    alpha=residual_scale_factor,
                )
                for x, residual_1, indices_1, residual_scale_factor in zip(
                    x_list, residual_1_list, indices_1_list, residual_scale_factors
                )
            ]

            indices_2_list = [
                (torch.randperm(b, device=x.device))[:sample_subset_size]
                for x, b, sample_subset_size in zip(x_list, b_list, sample_subset_sizes)
            ]
            x_subset_2_list = [x[indices_2] for x, indices_2 in zip(x_attn_list, indices_2_list)]
            flattened, shapes, num_tokens = cat_keep_shapes(x_subset_2_list)
            norm2_flat = self.norm2(flattened)
            norm2_list = uncat_with_shapes(norm2_flat, shapes, num_tokens)

            residual_2_list = self.mlp.forward_list(norm2_list)

            x_ffn = [
                torch.index_add(
                    x_attn,
                    dim=0,
                    source=self.ls2(residual_2),
                    index=indices_2,
                    alpha=residual_scale_factor,
                )
                for x_attn, residual_2, indices_2, residual_scale_factor in zip(
                    x_attn_list, residual_2_list, indices_2_list, residual_scale_factors
                )
            ]
        else:
            x_out = []
            for x, rope in zip(x_list, rope_list):
                x_attn = x + self.ls1(self.attn(self.norm1(x), rope=rope))
                x_ffn = x_attn + self.ls2(self.mlp(self.norm2(x_attn)))
                x_out.append(x_ffn)
            x_ffn = x_out

        return x_ffn

    def forward(self, x_or_x_list, rope_or_rope_list=None) -> List[Tensor]:
        if isinstance(x_or_x_list, Tensor):
            # for reference:
            # return self._forward(x_or_x_list, rope=rope_or_rope_list)
            # in order to match implementations we call the list op:
            return self._forward_list([x_or_x_list], rope_list=[rope_or_rope_list])[0]
        elif isinstance(x_or_x_list, list):
            if rope_or_rope_list is None:
                rope_or_rope_list = [None for x in x_or_x_list]
            # return [self._forward(x, rope=rope) for x, rope in zip(x_or_x_list, rope_or_rope_list)]
            return self._forward_list(x_or_x_list, rope_list=rope_or_rope_list)
        else:
            raise AssertionError


class CausalSelfAttentionBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_ratio: float = 4.0,
        ls_init_value: Optional[float] = None,
        is_causal: bool = True,
        act_layer: Callable = nn.GELU,
        norm_layer: Callable = nn.LayerNorm,
        dropout_prob: float = 0.0,
    ):
        super().__init__()

        self.dim = dim
        self.is_causal = is_causal
        self.ls1 = LayerScale(dim, init_values=ls_init_value) if ls_init_value else nn.Identity()
        self.attention_norm = norm_layer(dim)
        self.attention = CausalSelfAttention(dim, num_heads, attn_drop=dropout_prob, proj_drop=dropout_prob)

        self.ffn_norm = norm_layer(dim)
        ffn_hidden_dim = int(dim * ffn_ratio)
        self.feed_forward = Mlp(
            in_features=dim,
            hidden_features=ffn_hidden_dim,
            drop=dropout_prob,
            act_layer=act_layer,
        )

        self.ls2 = LayerScale(dim, init_values=ls_init_value) if ls_init_value else nn.Identity()

    def init_weights(
        self,
        init_attn_std: float | None = None,
        init_proj_std: float | None = None,
        init_fc_std: float | None = None,
        factor: float = 1.0,
    ) -> None:
        init_attn_std = init_attn_std or (self.dim**-0.5)
        init_proj_std = init_proj_std or init_attn_std * factor
        init_fc_std = init_fc_std or (2 * self.dim) ** -0.5
        self.attention.init_weights(init_attn_std, init_proj_std)
        self.attention_norm.reset_parameters()
        nn.init.normal_(self.feed_forward.fc1.weight, std=init_fc_std)
        nn.init.normal_(self.feed_forward.fc2.weight, std=init_proj_std)
        self.ffn_norm.reset_parameters()

    def forward(
        self,
        x: torch.Tensor,
    ):

        x_attn = x + self.ls1(self.attention(self.attention_norm(x), self.is_causal))
        x_ffn = x_attn + self.ls2(self.feed_forward(self.ffn_norm(x_attn)))
        return x_ffn
'''

# ============================================================================
# SOURCE: dinov3.layers.ffn_layers
# ============================================================================
_SOURCES['dinov3.layers.ffn_layers'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

from typing import Callable, List, Optional

import torch.nn.functional as F
from torch import Tensor, nn

from dinov3.utils import cat_keep_shapes, uncat_with_shapes


class ListForwardMixin(object):
    def forward(self, x: Tensor):
        raise NotImplementedError

    def forward_list(self, x_list: List[Tensor]) -> List[Tensor]:
        x_flat, shapes, num_tokens = cat_keep_shapes(x_list)
        x_flat = self.forward(x_flat)
        return uncat_with_shapes(x_flat, shapes, num_tokens)


class Mlp(nn.Module, ListForwardMixin):
    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        act_layer: Callable[..., nn.Module] = nn.GELU,
        drop: float = 0.0,
        bias: bool = True,
        device=None,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias, device=device)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias, device=device)
        self.drop = nn.Dropout(drop)

    def forward(self, x: Tensor) -> Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class SwiGLUFFN(nn.Module, ListForwardMixin):
    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        act_layer: Optional[Callable[..., nn.Module]] = None,
        drop: float = 0.0,
        bias: bool = True,
        align_to: int = 8,
        device=None,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        d = int(hidden_features * 2 / 3)
        swiglu_hidden_features = d + (-d % align_to)
        self.w1 = nn.Linear(in_features, swiglu_hidden_features, bias=bias, device=device)
        self.w2 = nn.Linear(in_features, swiglu_hidden_features, bias=bias, device=device)
        self.w3 = nn.Linear(swiglu_hidden_features, out_features, bias=bias, device=device)

    def forward(self, x: Tensor) -> Tensor:
        x1 = self.w1(x)
        x2 = self.w2(x)
        hidden = F.silu(x1) * x2
        return self.w3(hidden)
'''

# ============================================================================
# SOURCE: dinov3.layers.fp8_linear
# ============================================================================
_SOURCES['dinov3.layers.fp8_linear'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import re

import torch

from dinov3.layers.attention import LinearKMaskedBias
from dinov3.utils import named_replace

# avoid division by zero when calculating scale
EPS = 1e-12


def scale(t, amax_t):
    max_v = torch.finfo(torch.float8_e4m3fn).max
    scale_t = torch.clamp(amax_t.float(), min=EPS) / max_v
    t_fp8 = (t / scale_t).to(torch.float8_e4m3fn)
    return t_fp8, scale_t


def matmul(first, amax_first, second_t, amax_second_t, bias):
    first_fp8, scale_first = scale(first, amax_first)
    second_t_fp8, scale_second_t = scale(second_t, amax_second_t)
    # PyTorch's row-wise scaled matmul kernel is based on CUTLASS and is quite
    # slow. Hence we fall back to an "unscaled" matmul, which uses cuBLAS, and
    # apply the scale manually afterwards.
    output = torch._scaled_mm(
        first_fp8,
        second_t_fp8.t(),
        scale_a=scale_first.new_ones((1, 1)),
        scale_b=scale_second_t.t().new_ones((1, 1)),
        bias=None,
        out_dtype=torch.bfloat16,
        use_fast_accum=False,
    )
    output = (output * scale_first * scale_second_t.t()).to(torch.bfloat16)
    if bias is not None:
        output = output + bias
    return output


@torch.compiler.allow_in_graph
class Fp8LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b_t, bias):
        amax_a = a.abs().amax(dim=-1, keepdim=True)
        amax_b_t = b_t.abs().amax(dim=-1, keepdim=True)
        out = matmul(a, amax_a, b_t, amax_b_t, bias)

        ctx.a_requires_grad = a.requires_grad
        ctx.b_requires_grad = b_t.requires_grad
        ctx.bias_requires_grad = bias.requires_grad if bias is not None else False

        ctx.save_for_backward(a, b_t, amax_b_t.max())

        return out

    @staticmethod
    def backward(ctx, grad_out):
        a, b_t, amax_b = ctx.saved_tensors

        if ctx.a_requires_grad:
            b = b_t.t().contiguous()
            amax_grad_out = grad_out.abs().amax(dim=-1, keepdim=True)
            amax_b = amax_b.repeat(b.shape[0], 1)
            grad_a = matmul(grad_out, amax_grad_out, b, amax_b, None)
        else:
            grad_a = None
        if ctx.b_requires_grad:
            grad_b = grad_out.t() @ a
        else:
            grad_b = None
        if ctx.bias_requires_grad:
            grad_bias = grad_out.sum(dim=0)
        else:
            grad_bias = None

        return grad_a, grad_b, grad_bias


class Fp8Linear(torch.nn.Linear):
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        out = Fp8LinearFn.apply(input.flatten(end_dim=-2), self.weight, self.bias)
        out = out.unflatten(0, input.shape[:-1])
        return out


class Fp8LinearKMaskedBias(LinearKMaskedBias):
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        masked_bias = self.bias * self.bias_mask if self.bias is not None else None
        out = Fp8LinearFn.apply(input.flatten(end_dim=-2), self.weight, masked_bias)
        out = out.unflatten(0, input.shape[:-1])
        return out


def convert_linears_to_fp8(root_module: torch.nn.Module, *, filter: str) -> torch.nn.Module:
    filter_re = re.compile(filter)
    total_count = 0

    def replace(module: torch.nn.Module, name: str) -> torch.nn.Module:
        nonlocal total_count
        if not isinstance(module, torch.nn.Linear) or not filter_re.search(name):
            return module
        if type(module) == torch.nn.Linear:
            new_cls = Fp8Linear
        elif type(module) == LinearKMaskedBias:
            new_cls = Fp8LinearKMaskedBias
        else:
            assert False, str(type(module))
        if module.in_features % 64 != 0 or module.out_features % 64 != 0:
            # This is not a strict requirement, but H100 TensorCores for fp8
            # operate on tiles of 64 elements anyways, and Inductor sometimes
            # pads inner dims to become multiples of 64. Also, if one day we
            # switch back to cuBLAS, it artificially requires dims to be
            # multiples of 16.
            raise RuntimeError(
                "fp8 requires all dimensions to be multiples of 64 " "(consider using ffn_layer=swiglu64 or higher)"
            )
        new_module = new_cls(
            in_features=module.in_features,
            out_features=module.out_features,
            bias=module.bias is not None,
            dtype=module.weight.dtype,
            device=module.weight.device,
        )
        new_module.weight = module.weight
        new_module.bias = module.bias
        total_count += 1
        return new_module

    out = named_replace(replace, root_module)
    assert total_count > 0, "fp8: no layer found to convert"
    # Force re-compile everything
    torch._dynamo.reset_code_caches()
    from torch._inductor.cudagraph_trees import reset_cudagraph_trees

    reset_cudagraph_trees()
    return out
'''

# ============================================================================
# SOURCE: dinov3.layers.layer_scale
# ============================================================================
_SOURCES['dinov3.layers.layer_scale'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

from typing import Union

import torch
from torch import Tensor, nn


class LayerScale(nn.Module):
    def __init__(
        self,
        dim: int,
        init_values: Union[float, Tensor] = 1e-5,
        inplace: bool = False,
        device=None,
    ) -> None:
        super().__init__()
        self.inplace = inplace
        self.gamma = nn.Parameter(torch.empty(dim, device=device))
        self.init_values = init_values

    def reset_parameters(self):
        nn.init.constant_(self.gamma, self.init_values)

    def forward(self, x: Tensor) -> Tensor:
        return x.mul_(self.gamma) if self.inplace else x * self.gamma
'''

# ============================================================================
# SOURCE: dinov3.layers.patch_embed
# ============================================================================
_SOURCES['dinov3.layers.patch_embed'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import math
from typing import Callable, Tuple, Union

from torch import Tensor, nn


def make_2tuple(x):
    if isinstance(x, tuple):
        assert len(x) == 2
        return x

    assert isinstance(x, int)
    return (x, x)


class PatchEmbed(nn.Module):
    """
    2D image to patch embedding: (B,C,H,W) -> (B,N,D)

    Args:
        img_size: Image size.
        patch_size: Patch token size.
        in_chans: Number of input image channels.
        embed_dim: Number of linear projection output channels.
        norm_layer: Normalization layer.
    """

    def __init__(
        self,
        img_size: Union[int, Tuple[int, int]] = 224,
        patch_size: Union[int, Tuple[int, int]] = 16,
        in_chans: int = 3,
        embed_dim: int = 768,
        norm_layer: Callable | None = None,
        flatten_embedding: bool = True,
    ) -> None:
        super().__init__()

        image_HW = make_2tuple(img_size)
        patch_HW = make_2tuple(patch_size)
        patch_grid_size = (
            image_HW[0] // patch_HW[0],
            image_HW[1] // patch_HW[1],
        )

        self.img_size = image_HW
        self.patch_size = patch_HW
        self.patches_resolution = patch_grid_size
        self.num_patches = patch_grid_size[0] * patch_grid_size[1]

        self.in_chans = in_chans
        self.embed_dim = embed_dim

        self.flatten_embedding = flatten_embedding

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_HW, stride=patch_HW)
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        _, _, H, W = x.shape
        # patch_H, patch_W = self.patch_size
        # assert H % patch_H == 0, f"Input image height {H} is not a multiple of patch height {patch_H}"
        # assert W % patch_W == 0, f"Input image width {W} is not a multiple of patch width: {patch_W}"

        x = self.proj(x)  # B C H W
        H, W = x.size(2), x.size(3)
        x = x.flatten(2).transpose(1, 2)  # B HW C
        x = self.norm(x)
        if not self.flatten_embedding:
            x = x.reshape(-1, H, W, self.embed_dim)  # B H W C
        return x

    def flops(self) -> float:
        Ho, Wo = self.patches_resolution
        flops = Ho * Wo * self.embed_dim * self.in_chans * (self.patch_size[0] * self.patch_size[1])
        if self.norm is not None:
            flops += Ho * Wo * self.embed_dim
        return flops

    def reset_parameters(self):
        k = 1 / (self.in_chans * (self.patch_size[0] ** 2))
        nn.init.uniform_(self.proj.weight, -math.sqrt(k), math.sqrt(k))
        if self.proj.bias is not None:
            nn.init.uniform_(self.proj.bias, -math.sqrt(k), math.sqrt(k))
'''

# ============================================================================
# SOURCE: dinov3.layers.rms_norm
# ============================================================================
_SOURCES['dinov3.layers.rms_norm'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import torch
from torch import Tensor, nn


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def reset_parameters(self) -> None:
        nn.init.constant_(self.weight, 1)

    def _norm(self, x: Tensor) -> Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: Tensor) -> Tensor:
        output = self._norm(x.float()).type_as(x)
        return output * self.weight
'''

# ============================================================================
# SOURCE: dinov3.layers.rope_position_encoding
# ============================================================================
_SOURCES['dinov3.layers.rope_position_encoding'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import math
from typing import Literal

import numpy as np
import torch
from torch import Tensor, nn


# RoPE positional embedding with no mixing of coordinates (axial) and no learnable weights
# Supports two parametrizations of the rope parameters: either using `base` or `min_period` and `max_period`.
class RopePositionEmbedding(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        *,
        num_heads: int,
        base: float | None = 100.0,
        min_period: float | None = None,
        max_period: float | None = None,
        normalize_coords: Literal["min", "max", "separate"] = "separate",
        shift_coords: float | None = None,
        jitter_coords: float | None = None,
        rescale_coords: float | None = None,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ):
        super().__init__()
        assert embed_dim % (4 * num_heads) == 0
        both_periods = min_period is not None and max_period is not None
        if (base is None and not both_periods) or (base is not None and both_periods):
            raise ValueError("Either `base` or `min_period`+`max_period` must be provided.")

        D_head = embed_dim // num_heads
        self.base = base
        self.min_period = min_period
        self.max_period = max_period
        self.D_head = D_head
        self.normalize_coords = normalize_coords
        self.shift_coords = shift_coords
        self.jitter_coords = jitter_coords
        self.rescale_coords = rescale_coords

        # Needs persistent=True because we do teacher.load_state_dict(student.state_dict()) to initialize the teacher
        self.dtype = dtype  # Don't rely on self.periods.dtype
        self.register_buffer(
            "periods",
            torch.empty(D_head // 4, device=device, dtype=dtype),
            persistent=True,
        )
        self._init_weights()

    def forward(self, *, H: int, W: int) -> tuple[Tensor, Tensor]:
        device = self.periods.device
        dtype = self.dtype
        dd = {"device": device, "dtype": dtype}

        # Prepare coords in range [-1, +1]
        if self.normalize_coords == "max":
            max_HW = max(H, W)
            coords_h = torch.arange(0.5, H, **dd) / max_HW  # [H]
            coords_w = torch.arange(0.5, W, **dd) / max_HW  # [W]
        elif self.normalize_coords == "min":
            min_HW = min(H, W)
            coords_h = torch.arange(0.5, H, **dd) / min_HW  # [H]
            coords_w = torch.arange(0.5, W, **dd) / min_HW  # [W]
        elif self.normalize_coords == "separate":
            coords_h = torch.arange(0.5, H, **dd) / H  # [H]
            coords_w = torch.arange(0.5, W, **dd) / W  # [W]
        else:
            raise ValueError(f"Unknown normalize_coords: {self.normalize_coords}")
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"), dim=-1)  # [H, W, 2]
        coords = coords.flatten(0, 1)  # [HW, 2]
        coords = 2.0 * coords - 1.0  # Shift range [0, 1] to [-1, +1]

        # Shift coords by adding a uniform value in [-shift, shift]
        if self.training and self.shift_coords is not None:
            shift_hw = torch.empty(2, **dd).uniform_(-self.shift_coords, self.shift_coords)
            coords += shift_hw[None, :]

        # Jitter coords by multiplying the range [-1, 1] by a log-uniform value in [1/jitter, jitter]
        if self.training and self.jitter_coords is not None:
            jitter_max = np.log(self.jitter_coords)
            jitter_min = -jitter_max
            jitter_hw = torch.empty(2, **dd).uniform_(jitter_min, jitter_max).exp()
            coords *= jitter_hw[None, :]

        # Rescale coords by multiplying the range [-1, 1] by a log-uniform value in [1/rescale, rescale]
        if self.training and self.rescale_coords is not None:
            rescale_max = np.log(self.rescale_coords)
            rescale_min = -rescale_max
            rescale_hw = torch.empty(1, **dd).uniform_(rescale_min, rescale_max).exp()
            coords *= rescale_hw

        # Prepare angles and sin/cos
        angles = 2 * math.pi * coords[:, :, None] / self.periods[None, None, :]  # [HW, 2, D//4]
        angles = angles.flatten(1, 2)  # [HW, D//2]
        angles = angles.tile(2)  # [HW, D]
        cos = torch.cos(angles)  # [HW, D]
        sin = torch.sin(angles)  # [HW, D]

        return (sin, cos)  # 2 * [HW, D]

    def _init_weights(self):
        device = self.periods.device
        dtype = self.dtype
        if self.base is not None:
            periods = self.base ** (
                2 * torch.arange(self.D_head // 4, device=device, dtype=dtype) / (self.D_head // 2)
            )  # [D//4]
        else:
            base = self.max_period / self.min_period
            exponents = torch.linspace(0, 1, self.D_head // 4, device=device, dtype=dtype)  # [D//4] range [0, 1]
            periods = base**exponents  # range [1, max_period / min_period]
            periods = periods / base  # range [min_period / max_period, 1]
            periods = periods * self.max_period  # range [min_period, max_period]
        self.periods.data = periods
'''

# ============================================================================
# SOURCE: dinov3.logging
# ============================================================================
_SOURCES['dinov3.logging'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import functools
import logging
import os
import sys
from typing import Optional

from termcolor import colored

from dinov3.distributed import TorchDistributedEnvironment

from dinov3.logging.helpers import MetricLogger, SmoothedValue

_LEVEL_COLORED_KWARGS = {
    logging.DEBUG: {"color": "green", "attrs": ["bold"]},
    logging.INFO: {"color": "green"},
    logging.WARNING: {"color": "yellow"},
    logging.ERROR: {"color": "red"},
    logging.CRITICAL: {"color": "red", "attrs": ["bold"]},
}


class _LevelColoredFormatter(logging.Formatter):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def formatMessage(self, record):
        log = super().formatMessage(record)

        colored_kwargs = _LEVEL_COLORED_KWARGS.get(record.levelno)
        if colored_kwargs is None:
            return log

        msg = record.msg % record.args if record.msg == "%s" else record.msg
        index = log.rfind(msg, len(log) - len(msg))
        # Can happen in some cases, like if the msg contains `%s` which
        # have been replaced in `formatMessage`. Fallback to no colors
        if index == -1:
            return log
        prefix = log[:index]
        prefix = colored(prefix, **colored_kwargs)
        return prefix + msg


# So that calling _configure_logger multiple times won't add many handlers
@functools.lru_cache()
def _configure_logger(
    name: Optional[str] = None,
    *,
    level: int = logging.DEBUG,
    output: Optional[str] = None,
    color: bool = True,
    log_to_stdout_only_in_main_process: bool = True,
):
    """
    Configure a logger.

    Adapted from Detectron2.

    Args:
        name: The name of the logger to configure.
        level: The logging level to use.
        output: A file name or a directory to save log. If None, will not save log file.
            If ends with ".txt" or ".log", assumed to be a file name.
            Otherwise, logs will be saved to `output/log.txt`.
        color: Whether stdout output should be colored (ignored if stdout is not a terminal).
        log_to_stdout_only_in_main_process: The main process (rank 0) always logs to stdout,
            regardless of this flag. If False, other ranks will also log to their stdout.

    Returns:
        The configured logger.
    """

    # Disable colored output if the stdout is not a terminal
    color = color and os.isatty(sys.stdout.fileno())

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    # Loosely match Google glog format:
    #   [IWEF]yyyymmdd hh:mm:ss.uuuuuu threadid file:line] msg
    # but use a shorter timestamp and include the logger name:
    #   [IWEF]yyyymmdd hh:mm:ss logger threadid file:line] msg
    fmt_prefix = "%(levelname).1s%(asctime)s %(process)s %(name)s %(filename)s:%(lineno)s] "
    fmt_message = "%(message)s"
    fmt = fmt_prefix + fmt_message
    datefmt = "%Y%m%d %H:%M:%S"
    plain_formatter = logging.Formatter(fmt=fmt, datefmt=datefmt)

    torch_env = TorchDistributedEnvironment()

    # rank 0 always logs to stdout, for other ranks it depends on log_to_stdout_only_in_main_process
    should_log_to_stdout = torch_env.is_main_process or not log_to_stdout_only_in_main_process
    if should_log_to_stdout:
        handler = logging.StreamHandler(stream=sys.stdout)
        handler.setLevel(logging.DEBUG)

        formatter: logging.Formatter
        if color:
            formatter = _LevelColoredFormatter(
                fmt=fmt,
                datefmt=datefmt,
            )
        else:
            formatter = plain_formatter

        handler.setFormatter(formatter)
        logger.addHandler(handler)

    # file logging for all workers
    if output:
        if os.path.splitext(output)[-1] in (".txt", ".log"):
            filename = output
        else:
            filename = os.path.join(output, "logs", "log.txt")

        if not torch_env.is_main_process:
            filename = filename + f".rank{torch_env.rank}"

        os.makedirs(os.path.dirname(filename), exist_ok=True)

        handler = logging.StreamHandler(open(filename, "a"))
        handler.setLevel(logging.DEBUG)
        handler.setFormatter(plain_formatter)
        logger.addHandler(handler)

    logger.debug(f"PyTorch distributed environment: {torch_env}")
    return logger


def setup_logging(
    output: Optional[str] = None,
    *,
    name: Optional[str] = None,
    level: int = logging.DEBUG,
    color: bool = True,
    capture_warnings: bool = True,
    log_to_stdout_only_in_main_process: bool = True,
) -> None:
    """
    Setup logging.

    Args:
        output: A file name or a directory to save log files. If None, log
            files will not be saved. If output ends with ".txt" or ".log", it
            is assumed to be a file name.
            Otherwise, logs will be saved to `output/log.txt`.
        name: The name of the logger to configure, by default the root logger.
        level: The logging level to use.
        color: Whether stdout output should be colored (ignored if stdout is not a terminal).
        capture_warnings: Whether warnings should be captured as logs.
        log_to_stdout_only_in_main_process: The main process (rank 0) always logs to stdout,
            regardless of this flag. If False, other ranks will also log to their stdout.
    """
    logging.captureWarnings(capture_warnings)
    # Ensure the path is canonical to properly use the cache of `_configure_logger`
    output = output if output is None else os.path.realpath(output)
    _configure_logger(
        name,
        level=level,
        output=output,
        color=color,
        log_to_stdout_only_in_main_process=log_to_stdout_only_in_main_process,
    )


def cleanup_logging(*, name: Optional[str] = None) -> None:
    logger = logging.getLogger(name)
    for handler in logger.handlers:
        handler.flush()
        handler.close()
        logger.removeHandler(handler)

    # clears the cache of `_configure_logger` to allow re-initialization
    _configure_logger.cache_clear()
'''
_PACKAGES.add('dinov3.logging')

# ============================================================================
# SOURCE: dinov3.logging.helpers
# ============================================================================
_SOURCES['dinov3.logging.helpers'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import datetime
import json
import logging
import time
from collections import defaultdict, deque

import torch

import dinov3.distributed as distributed

logger = logging.getLogger("dinov3")


class MetricLogger(object):
    def __init__(self, delimiter="\t", output_file=None):
        self.meters = defaultdict(SmoothedValue)
        self.delimiter = delimiter
        self.output_file = output_file

    def update(self, **kwargs):
        for k, v in kwargs.items():
            if isinstance(v, torch.Tensor):
                v = v.item()
            assert isinstance(v, (float, int))
            self.meters[k].update(v)

    def __getattr__(self, attr):
        if attr in self.meters:
            return self.meters[attr]
        if attr in self.__dict__:
            return self.__dict__[attr]
        raise AttributeError("'{}' object has no attribute '{}'".format(type(self).__name__, attr))

    def __str__(self):
        loss_str = []
        for name, meter in self.meters.items():
            loss_str.append("{}: {}".format(name, str(meter)))
        return self.delimiter.join(loss_str)

    def synchronize_between_processes(self):
        for meter in self.meters.values():
            meter.synchronize_between_processes()

    def add_meter(self, name, meter):
        self.meters[name] = meter

    def dump_in_output_file(self, iteration, iter_time, data_time):
        if self.output_file is None or not distributed.is_main_process():
            return
        dict_to_dump = dict(
            iteration=iteration,
            iter_time=iter_time,
            data_time=data_time,
        )
        dict_to_dump.update({k: v.median for k, v in self.meters.items()})
        with open(self.output_file, "a") as f:
            f.write(json.dumps(dict_to_dump) + "\n")
        pass

    def log_every(self, iterable, print_freq, header=None, n_iterations=None, start_iteration=0):
        i = start_iteration
        if not header:
            header = ""
        start_time = time.time()
        end = time.time()
        iter_time = SmoothedValue(fmt="{avg:.6f}")
        data_time = SmoothedValue(fmt="{avg:.6f}")

        if n_iterations is None:
            n_iterations = len(iterable)

        space_fmt = ":" + str(len(str(n_iterations))) + "d"

        log_list = [
            header,
            "[{0" + space_fmt + "}/{1}]",
            "eta: {eta}",
            "{meters}",
            "time: {time}",
            "data: {data}",
        ]
        if torch.cuda.is_available():
            log_list += ["mem: {current_memory:.0f}"]
            log_list += ["(max mem: {max_memory:.0f})"]

        log_msg = self.delimiter.join(log_list)
        MB = 1024.0 * 1024.0
        for obj in iterable:
            if i >= n_iterations:
                break

            data_time.update(time.time() - end)
            yield obj
            iter_time.update(time.time() - end)
            if i % print_freq == 0 or i == n_iterations - 1:
                self.dump_in_output_file(iteration=i, iter_time=iter_time.avg, data_time=data_time.avg)
                eta_seconds = iter_time.global_avg * (n_iterations - i)
                eta_string = str(datetime.timedelta(seconds=int(eta_seconds)))
                if torch.cuda.is_available():
                    logger.info(
                        log_msg.format(
                            i,
                            n_iterations,
                            eta=eta_string,
                            meters=str(self),
                            time=str(iter_time),
                            data=str(data_time),
                            current_memory=torch.cuda.memory_allocated() / MB,
                            max_memory=torch.cuda.max_memory_allocated() / MB,
                        )
                    )
                else:
                    logger.info(
                        log_msg.format(
                            i,
                            n_iterations,
                            eta=eta_string,
                            meters=str(self),
                            time=str(iter_time),
                            data=str(data_time),
                        )
                    )
            i += 1
            end = time.time()
        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        s_it = total_time / n_iterations if n_iterations > 0 else 0
        logger.info("{} Total time: {} ({:.6f} s / it)".format(header, total_time_str, s_it))


class SmoothedValue:
    """Track a series of values and provide access to smoothed values over a
    window or the global series average.
    """

    def __init__(self, window_size=20, fmt=None):
        if fmt is None:
            fmt = "{median:.4f} ({global_avg:.4f})"
        self.deque = deque(maxlen=window_size)
        self.total = 0.0
        self.count = 0
        self.fmt = fmt

    def update(self, value, num=1):
        self.deque.append(value)
        self.count += num
        self.total += value * num

    def synchronize_between_processes(self):
        """
        Distributed synchronization of the metric
        Warning: does not synchronize the deque!
        """
        if not distributed.is_enabled():
            return
        t = torch.tensor([self.count, self.total], dtype=torch.float64, device="cuda")
        torch.distributed.barrier()
        torch.distributed.all_reduce(t)
        t = t.tolist()
        self.count = int(t[0])
        self.total = t[1]

    @property
    def median(self):
        d = torch.tensor(list(self.deque))
        return d.median().item()  # returns float("nan") when d is empty

    @property
    def avg(self):
        d = torch.tensor(list(self.deque), dtype=torch.float32)
        return d.mean().item()  # returns float("nan") when d is empty

    @property
    def global_avg(self):
        if self.count == 0:
            return float("nan")
        return self.total / self.count

    @property
    def max(self):
        if len(self.deque) == 0:
            return float("nan")
        return max(self.deque)

    @property
    def value(self):
        if len(self.deque) == 0:
            return float("nan")
        return self.deque[-1]

    def __str__(self):
        return self.fmt.format(
            median=self.median,
            avg=self.avg,
            global_avg=self.global_avg,
            max=self.max,
            value=self.value,
        )
'''

# ============================================================================
# SOURCE: dinov3.models
# ============================================================================
_SOURCES['dinov3.models'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import logging
from pathlib import Path

from typing import Union

import torch
import torch.nn as nn

from dinov3.layers.fp8_linear import convert_linears_to_fp8

from . import vision_transformer as vits
from . import convnext

logger = logging.getLogger("dinov3")


def init_fp8(model: nn.Module, args) -> nn.Module:
    if not args.fp8_enabled:
        logger.info("fp8 matmuls: OFF (disabled in config)")
        return model
    logger.info("fp8 matmuls: ON")
    # Multi-kernel makes Inductor auto-tune between a regular "streaming"-based
    # reduction kernel and a "persistent" reduction kernel. Since fp8 has some
    # multi-pass steps (e.g., first get amax, then scale), persistent kernels
    # should perform better.
    torch._inductor.config.triton.multi_kernel = 1
    return convert_linears_to_fp8(model, filter=args.fp8_filter)


def build_model(args, only_teacher=False, img_size=224, device=None):
    if "vit" in args.arch:
        vit_kwargs = dict(
            img_size=img_size,
            patch_size=args.patch_size,
            pos_embed_rope_base=args.pos_embed_rope_base,
            pos_embed_rope_min_period=args.pos_embed_rope_min_period,
            pos_embed_rope_max_period=args.pos_embed_rope_max_period,
            pos_embed_rope_normalize_coords=args.pos_embed_rope_normalize_coords,
            pos_embed_rope_shift_coords=args.pos_embed_rope_shift_coords,
            pos_embed_rope_jitter_coords=args.pos_embed_rope_jitter_coords,
            pos_embed_rope_rescale_coords=args.pos_embed_rope_rescale_coords,
            qkv_bias=args.qkv_bias,
            layerscale_init=args.layerscale,
            norm_layer=args.norm_layer,
            ffn_layer=args.ffn_layer,
            ffn_bias=args.ffn_bias,
            proj_bias=args.proj_bias,
            n_storage_tokens=args.n_storage_tokens,
            mask_k_bias=args.mask_k_bias,
            untie_cls_and_patch_norms=args.untie_cls_and_patch_norms,
            untie_global_and_local_cls_norm=args.untie_global_and_local_cls_norm,
            device=device,
        )
        teacher = vits.__dict__[args.arch](**vit_kwargs)
        teacher = init_fp8(teacher, args)
        if only_teacher:
            return teacher, teacher.embed_dim
        student = vits.__dict__[args.arch](
            **vit_kwargs,
            drop_path_rate=args.drop_path_rate,
        )
        embed_dim = student.embed_dim
    elif "convnext" in args.arch:
        convnext_cls = convnext.get_convnext_arch(args.arch)
        convnext_kwargs = dict(patch_size=args.patch_size)
        teacher = convnext_cls(**convnext_kwargs)
        if only_teacher:
            return teacher, teacher.embed_dim
        student = convnext_cls(**convnext_kwargs)
        embed_dim = student.embed_dim
    else:
        raise NotImplementedError(f"Unrecognized architecture {args.arch}")
    student = init_fp8(student, args)
    return student, teacher, embed_dim


def build_model_from_cfg(cfg, only_teacher: bool = False):
    outputs = build_model(
        cfg.student,
        only_teacher=only_teacher,
        img_size=cfg.crops.global_crops_size
        if isinstance(cfg.crops.global_crops_size, int)
        else max(cfg.crops.global_crops_size),
        device="meta",
    )
    if only_teacher:
        teacher, embed_dim = outputs
        return teacher, embed_dim
    else:
        student, teacher, embed_dim = outputs
        return student, teacher, embed_dim


def build_model_for_eval(
    config,
    pretrained_weights: Union[str, Path] | None,
    shard_unsharded_model: bool = False,  # If the model is not sharded, shard it. No effect if already sharded on disk
):
    model, _ = build_model_from_cfg(config, only_teacher=True)
    if pretrained_weights is None or pretrained_weights == "":
        logger.info("No pretrained weights")
        model.init_weights()
    elif Path(pretrained_weights).is_dir():
        logger.info("PyTorch DCP checkpoint")
        from dinov3.checkpointer import load_checkpoint
        from dinov3.fsdp.ac_compile_parallelize import ac_compile_parallelize

        moduledict = nn.ModuleDict({"backbone": model})
        # Wrap with FSDP
        ac_compile_parallelize(moduledict, inference_only_models=[], cfg=config)
        # Move to CUDA
        model.to_empty(device="cuda")
        # Load checkpoint
        load_checkpoint(pretrained_weights, model=moduledict, strict_loading=True)
        shard_unsharded_model = False
    else:
        logger.info("PyTorch consolidated checkpoint")
        from dinov3.checkpointer import init_model_from_checkpoint_for_evals

        # consolidated checkpoint codepath
        model.to_empty(device="cuda")
        init_model_from_checkpoint_for_evals(model, pretrained_weights, "teacher")
    if shard_unsharded_model:
        logger.info("Sharding model")
        moduledict = nn.ModuleDict({"backbone": model})
        ac_compile_parallelize(moduledict, inference_only_models=[], cfg=config)
    model.eval()
    return model
'''
_PACKAGES.add('dinov3.models')

# ============================================================================
# SOURCE: dinov3.models.convnext
# ============================================================================
_SOURCES['dinov3.models.convnext'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import logging
from functools import partial
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn.functional as F
import torch.nn.init
from torch import Tensor, nn


logger = logging.getLogger("dinov3")


def drop_path(x: Tensor, drop_prob: float = 0.0, training: bool = False) -> Tensor:
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # binarize
    output = x.div(keep_prob) * random_tensor
    return output


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks)."""

    def __init__(self, drop_prob=None) -> None:
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x: Tensor) -> Tensor:
        return drop_path(x, self.drop_prob, self.training)


class Block(nn.Module):
    r"""ConvNeXt Block. There are two equivalent implementations:
    (1) DwConv -> LayerNorm (channels_first) -> 1x1 Conv -> GELU -> 1x1 Conv; all in (N, C, H, W)
    (2) DwConv -> Permute to (N, H, W, C); LayerNorm (channels_last) -> Linear -> GELU -> Linear; Permute back
    We use (2) as we find it slightly faster in PyTorch

    Args:
        dim (int): Number of input channels.
        drop_path (float): Stochastic depth rate. Default: 0.0
        layer_scale_init_value (float): Init value for Layer Scale. Default: 1e-6.

    Source: https://github.com/facebookresearch/ConvNeXt/blob/main/models/convnext.py
    """

    def __init__(self, dim, drop_path=0.0, layer_scale_init_value=1e-6):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)  # depthwise conv
        self.norm = LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)  # pointwise/1x1 convs, implemented with linear layers
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.layer_scale_init_value = layer_scale_init_value
        self.gamma = (
            nn.Parameter(layer_scale_init_value * torch.ones((dim)), requires_grad=True)
            if layer_scale_init_value > 0
            else None
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x):
        input = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)  # (N, C, H, W) -> (N, H, W, C)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = x.permute(0, 3, 1, 2)  # (N, H, W, C) -> (N, C, H, W)

        x = input + self.drop_path(x)
        return x


class LayerNorm(nn.Module):
    r"""LayerNorm that supports two data formats: channels_last (default) or channels_first.
    The ordering of the dimensions in the inputs. channels_last corresponds to inputs with
    shape (batch_size, height, width, channels) while channels_first corresponds to inputs
    with shape (batch_size, channels, height, width).

    Source: https://github.com/facebookresearch/ConvNeXt/blob/main/models/convnext.py
    """

    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(normalized_shape))
        self.bias = nn.Parameter(torch.empty(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError
        self.normalized_shape = (normalized_shape,)

    def init_weights(self):
        nn.init.ones_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x


class ConvNeXt(nn.Module):
    r"""
    Code adapted from https://github.com/facebookresearch/ConvNeXt/blob/main/models/convnext.pyConvNeXt

    A PyTorch impl of : `A ConvNet for the 2020s`  -
        https://arxiv.org/pdf/2201.03545.pdf

    Args:
        in_chans (int): Number of input image channels. Default: 3
        num_classes (int): Number of classes for classification head. Default: 1000
        depths (tuple(int)): Number of blocks at each stage. Default: [3, 3, 9, 3]
        dims (int): Feature dimension at each stage. Default: [96, 192, 384, 768]
        drop_path_rate (float): Stochastic depth rate. Default: 0.
        layer_scale_init_value (float): Init value for Layer Scale. Default: 1e-6.
        patch_size (int | None): Pseudo patch size. Used to resize feature maps to those of a ViT with a given patch size. If None, no resizing is performed
    """

    def __init__(
        self,
        # original ConvNeXt arguments
        in_chans: int = 3,
        depths: List[int] = [3, 3, 9, 3],
        dims: List[int] = [96, 192, 384, 768],
        drop_path_rate: float = 0.0,
        layer_scale_init_value: float = 1e-6,
        # DINO arguments
        patch_size: int | None = None,
        **ignored_kwargs,
    ):
        super().__init__()
        if len(ignored_kwargs) > 0:
            logger.warning(f"Ignored kwargs: {ignored_kwargs}")
        del ignored_kwargs

        # ==== ConvNeXt's original init =====
        self.downsample_layers = nn.ModuleList()  # stem and 3 intermediate downsampling conv layers
        stem = nn.Sequential(
            nn.Conv2d(in_chans, dims[0], kernel_size=4, stride=4),
            LayerNorm(dims[0], eps=1e-6, data_format="channels_first"),
        )
        self.downsample_layers.append(stem)
        for i in range(3):
            downsample_layer = nn.Sequential(
                LayerNorm(dims[i], eps=1e-6, data_format="channels_first"),
                nn.Conv2d(dims[i], dims[i + 1], kernel_size=2, stride=2),
            )
            self.downsample_layers.append(downsample_layer)

        self.stages = nn.ModuleList()  # 4 feature resolution stages, each consisting of multiple residual blocks
        dp_rates = [x for x in np.linspace(0, drop_path_rate, sum(depths))]
        cur = 0
        for i in range(4):
            stage = nn.Sequential(
                *[
                    Block(dim=dims[i], drop_path=dp_rates[cur + j], layer_scale_init_value=layer_scale_init_value)
                    for j in range(depths[i])
                ]
            )
            self.stages.append(stage)
            cur += depths[i]

        self.norm = nn.LayerNorm(dims[-1], eps=1e-6)  # final norm layer
        # ==== End of ConvNeXt's original init =====

        # ==== DINO adaptation ====
        self.head = nn.Identity()  # remove classification head
        self.embed_dim = dims[-1]
        self.embed_dims = dims  # per layer dimensions
        self.n_blocks = len(self.downsample_layers)  # 4
        self.chunked_blocks = False
        self.n_storage_tokens = 0  # no registers

        self.norms = nn.ModuleList([nn.Identity() for i in range(3)])
        self.norms.append(self.norm)

        self.patch_size = patch_size
        self.input_pad_size = 4  # first convolution with kernel_size = 4, stride = 4

    def init_weights(self):
        self.apply(self._init_weights)
        for stage_id, stage in enumerate(self.stages):
            for block_id, block in enumerate(stage):
                if block.gamma is not None:
                    nn.init.constant_(self.stages[stage_id][block_id].gamma, block.layer_scale_init_value)

    def _init_weights(self, module):
        if isinstance(module, nn.LayerNorm):
            module.reset_parameters()
        if isinstance(module, LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward_features(self, x: Tensor | List[Tensor], masks: Optional[Tensor] = None) -> List[Dict[str, Tensor]]:
        if isinstance(x, torch.Tensor):
            return self.forward_features_list([x], [masks])[0]
        else:
            return self.forward_features_list(x, masks)

    def forward_features_list(self, x_list: List[Tensor], masks_list: List[Tensor]) -> List[Dict[str, Tensor]]:
        output = []
        for x, masks in zip(x_list, masks_list):
            h, w = x.shape[-2:]
            for i in range(4):
                x = self.downsample_layers[i](x)
                x = self.stages[i](x)
            x_pool = x.mean([-2, -1])  # global average pooling, (N, C, H, W) -> (N, C)
            x = torch.flatten(x, 2).transpose(1, 2)

            # concat [CLS] and patch tokens as (N, HW + 1, C), then normalize
            x_norm = self.norm(torch.cat([x_pool.unsqueeze(1), x], dim=1))
            output.append(
                {
                    "x_norm_clstoken": x_norm[:, 0],
                    "x_storage_tokens": x_norm[:, 1 : self.n_storage_tokens + 1],
                    "x_norm_patchtokens": x_norm[:, self.n_storage_tokens + 1 :],
                    "x_prenorm": x,
                    "masks": masks,
                }
            )

        return output

    def forward(self, *args, is_training=False, **kwargs):
        ret = self.forward_features(*args, **kwargs)
        if is_training:
            return ret
        else:
            return self.head(ret["x_norm_clstoken"])

    def _get_intermediate_layers(self, x, n=1):
        h, w = x.shape[-2:]
        output, total_block_len = [], len(self.downsample_layers)
        blocks_to_take = range(total_block_len - n, total_block_len) if isinstance(n, int) else n
        for i in range(total_block_len):
            x = self.downsample_layers[i](x)
            x = self.stages[i](x)
            if i in blocks_to_take:
                x_pool = x.mean([-2, -1])
                x_patches = x
                if self.patch_size is not None:
                    # Resize output feature maps to that of a ViT with given patch_size
                    x_patches = nn.functional.interpolate(
                        x,
                        size=(h // self.patch_size, w // self.patch_size),
                        mode="bilinear",
                        antialias=True,
                    )
                output.append(
                    [
                        x_pool,  # CLS (B x C)
                        x_patches,  # B x C x H x W
                    ]
                )
        assert len(output) == len(blocks_to_take), f"only {len(output)} / {len(blocks_to_take)} blocks found"
        return output

    def get_intermediate_layers(
        self,
        x,
        n: Union[int, Sequence] = 1,  # Layers or n last layers to take,
        reshape: bool = False,
        return_class_token: bool = False,
        norm: bool = True,
    ):
        outputs = self._get_intermediate_layers(x, n)

        if norm:
            nchw_shapes = [out[-1].shape for out in outputs]
            if isinstance(n, int):
                norms = self.norms[-n:]
            else:
                norms = [self.norms[i] for i in n]
            outputs = [
                (
                    norm(cls_token),  # N x C
                    norm(patches.flatten(-2, -1).permute(0, 2, 1)),  # N x HW x C
                )
                for (cls_token, patches), norm in zip(outputs, norms)
            ]
            if reshape:
                outputs = [
                    (cls_token, patches.permute(0, 2, 1).reshape(*nchw).contiguous())
                    for (cls_token, patches), nchw in zip(outputs, nchw_shapes)
                ]
        elif not reshape:
            # force B x N x C format for patch tokens
            outputs = [(cls_token, patches.flatten(-2, -1).permute(0, 2, 1)) for (cls_token, patches) in outputs]
        class_tokens = [out[0] for out in outputs]
        outputs = [out[1] for out in outputs]
        if return_class_token:
            return tuple(zip(outputs, class_tokens))
        return tuple(outputs)


convnext_sizes = {
    "tiny": dict(
        depths=[3, 3, 9, 3],
        dims=[96, 192, 384, 768],
    ),
    "small": dict(
        depths=[3, 3, 27, 3],
        dims=[96, 192, 384, 768],
    ),
    "base": dict(
        depths=[3, 3, 27, 3],
        dims=[128, 256, 512, 1024],
    ),
    "large": dict(
        depths=[3, 3, 27, 3],
        dims=[192, 384, 768, 1536],
    ),
}


def get_convnext_arch(arch_name):
    size_dict = None
    query_sizename = arch_name.split("_")[1]
    try:
        size_dict = convnext_sizes[query_sizename]
    except KeyError:
        raise NotImplementedError("didn't recognize vit size string")

    return partial(
        ConvNeXt,
        **size_dict,
    )
'''

# ============================================================================
# SOURCE: dinov3.models.vision_transformer
# ============================================================================
_SOURCES['dinov3.models.vision_transformer'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import logging
from functools import partial
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import torch
import torch.nn.init
from torch import Tensor, nn

from dinov3.layers import LayerScale, Mlp, PatchEmbed, RMSNorm, RopePositionEmbedding, SelfAttentionBlock, SwiGLUFFN
from dinov3.utils import named_apply

logger = logging.getLogger("dinov3")

ffn_layer_dict = {
    "mlp": Mlp,
    "swiglu": SwiGLUFFN,
    "swiglu32": partial(SwiGLUFFN, align_to=32),
    "swiglu64": partial(SwiGLUFFN, align_to=64),
    "swiglu128": partial(SwiGLUFFN, align_to=128),
}

norm_layer_dict = {
    "layernorm": partial(nn.LayerNorm, eps=1e-6),
    "layernormbf16": partial(nn.LayerNorm, eps=1e-5),
    "rmsnorm": RMSNorm,
}

dtype_dict = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


def init_weights_vit(module: nn.Module, name: str = ""):
    if isinstance(module, nn.Linear):
        torch.nn.init.trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
        if hasattr(module, "bias_mask") and module.bias_mask is not None:
            o = module.out_features
            module.bias_mask.fill_(1)
            module.bias_mask[o // 3 : 2 * o // 3].fill_(0)
    if isinstance(module, nn.LayerNorm):
        module.reset_parameters()
    if isinstance(module, LayerScale):
        module.reset_parameters()
    if isinstance(module, PatchEmbed):
        module.reset_parameters()
    if isinstance(module, RMSNorm):
        module.reset_parameters()


class DinoVisionTransformer(nn.Module):
    def __init__(
        self,
        *,
        img_size: int = 224,
        patch_size: int = 16,
        in_chans: int = 3,
        pos_embed_rope_base: float = 100.0,
        pos_embed_rope_min_period: float | None = None,
        pos_embed_rope_max_period: float | None = None,
        pos_embed_rope_normalize_coords: Literal["min", "max", "separate"] = "separate",
        pos_embed_rope_shift_coords: float | None = None,
        pos_embed_rope_jitter_coords: float | None = None,
        pos_embed_rope_rescale_coords: float | None = None,
        pos_embed_rope_dtype: str = "bf16",
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        ffn_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop_path_rate: float = 0.0,
        layerscale_init: float | None = None,
        norm_layer: str = "layernorm",
        ffn_layer: str = "mlp",
        ffn_bias: bool = True,
        proj_bias: bool = True,
        n_storage_tokens: int = 0,
        mask_k_bias: bool = False,
        untie_cls_and_patch_norms: bool = False,
        untie_global_and_local_cls_norm: bool = False,
        device: Any | None = None,
        **ignored_kwargs,
    ):
        super().__init__()
        if len(ignored_kwargs) > 0:
            logger.warning(f"Ignored kwargs: {ignored_kwargs}")
        del ignored_kwargs

        norm_layer_cls = norm_layer_dict[norm_layer]

        self.num_features = self.embed_dim = embed_dim  # num_features for consistency with other models
        self.n_blocks = depth
        self.num_heads = num_heads
        self.patch_size = patch_size

        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            flatten_embedding=False,
        )

        self.cls_token = nn.Parameter(torch.empty(1, 1, embed_dim, device=device))
        self.n_storage_tokens = n_storage_tokens
        if self.n_storage_tokens > 0:
            self.storage_tokens = nn.Parameter(torch.empty(1, n_storage_tokens, embed_dim, device=device))
        logger.info(f"using base={pos_embed_rope_base} for rope new")
        logger.info(f"using min_period={pos_embed_rope_min_period} for rope new")
        logger.info(f"using max_period={pos_embed_rope_max_period} for rope new")
        logger.info(f"using normalize_coords={pos_embed_rope_normalize_coords} for rope new")
        logger.info(f"using shift_coords={pos_embed_rope_shift_coords} for rope new")
        logger.info(f"using rescale_coords={pos_embed_rope_rescale_coords} for rope new")
        logger.info(f"using jitter_coords={pos_embed_rope_jitter_coords} for rope new")
        logger.info(f"using dtype={pos_embed_rope_dtype} for rope new")
        self.rope_embed = RopePositionEmbedding(
            embed_dim=embed_dim,
            num_heads=num_heads,
            base=pos_embed_rope_base,
            min_period=pos_embed_rope_min_period,
            max_period=pos_embed_rope_max_period,
            normalize_coords=pos_embed_rope_normalize_coords,
            shift_coords=pos_embed_rope_shift_coords,
            jitter_coords=pos_embed_rope_jitter_coords,
            rescale_coords=pos_embed_rope_rescale_coords,
            dtype=dtype_dict[pos_embed_rope_dtype],
            device=device,
        )
        logger.info(f"using {ffn_layer} layer as FFN")
        ffn_layer_cls = ffn_layer_dict[ffn_layer]
        ffn_ratio_sequence = [ffn_ratio] * depth
        blocks_list = [
            SelfAttentionBlock(
                dim=embed_dim,
                num_heads=num_heads,
                ffn_ratio=ffn_ratio_sequence[i],
                qkv_bias=qkv_bias,
                proj_bias=proj_bias,
                ffn_bias=ffn_bias,
                drop_path=drop_path_rate,
                norm_layer=norm_layer_cls,
                act_layer=nn.GELU,
                ffn_layer=ffn_layer_cls,
                init_values=layerscale_init,
                mask_k_bias=mask_k_bias,
                device=device,
            )
            for i in range(depth)
        ]

        self.chunked_blocks = False
        self.blocks = nn.ModuleList(blocks_list)

        # This norm is applied to everything, or when untying, to patch and mask tokens.
        self.norm = norm_layer_cls(embed_dim)

        self.untie_cls_and_patch_norms = untie_cls_and_patch_norms
        if untie_cls_and_patch_norms:
            # When untying, this norm is applied to CLS tokens and registers.
            self.cls_norm = norm_layer_cls(embed_dim)
        else:
            self.cls_norm = None

        self.untie_global_and_local_cls_norm = untie_global_and_local_cls_norm
        if untie_global_and_local_cls_norm:
            # When untying, this norm is applied to local CLS tokens and registers.
            # This norm is never used during eval.
            self.local_cls_norm = norm_layer_cls(embed_dim)
        else:
            self.local_cls_norm = None
        self.head = nn.Identity()
        self.mask_token = nn.Parameter(torch.empty(1, embed_dim, device=device))

    def init_weights(self):
        self.rope_embed._init_weights()
        nn.init.normal_(self.cls_token, std=0.02)
        if self.n_storage_tokens > 0:
            nn.init.normal_(self.storage_tokens, std=0.02)
        nn.init.zeros_(self.mask_token)
        named_apply(init_weights_vit, self)

    def prepare_tokens_with_masks(self, x: Tensor, masks=None) -> Tuple[Tensor, Tuple[int]]:
        x = self.patch_embed(x)
        B, H, W, _ = x.shape
        x = x.flatten(1, 2)

        if masks is not None:
            x = torch.where(masks.unsqueeze(-1), self.mask_token.to(x.dtype).unsqueeze(0), x)
            cls_token = self.cls_token
        else:
            cls_token = self.cls_token + 0 * self.mask_token
        if self.n_storage_tokens > 0:
            storage_tokens = self.storage_tokens
        else:
            storage_tokens = torch.empty(
                1,
                0,
                cls_token.shape[-1],
                dtype=cls_token.dtype,
                device=cls_token.device,
            )

        x = torch.cat(
            [
                cls_token.expand(B, -1, -1),
                storage_tokens.expand(B, -1, -1),
                x,
            ],
            dim=1,
        )

        return x, (H, W)

    def forward_features_list(self, x_list: List[Tensor], masks_list: List[Tensor]) -> List[Dict[str, Tensor]]:
        x = []
        rope = []
        for t_x, t_masks in zip(x_list, masks_list):
            t2_x, hw_tuple = self.prepare_tokens_with_masks(t_x, t_masks)
            x.append(t2_x)
            rope.append(hw_tuple)
        for _, blk in enumerate(self.blocks):
            if self.rope_embed is not None:
                rope_sincos = [self.rope_embed(H=H, W=W) for H, W in rope]
            else:
                rope_sincos = [None for r in rope]
            x = blk(x, rope_sincos)
        all_x = x
        output = []
        for idx, (x, masks) in enumerate(zip(all_x, masks_list)):
            if self.untie_cls_and_patch_norms or self.untie_global_and_local_cls_norm:
                if self.untie_global_and_local_cls_norm and self.training and idx == 1:
                    # Assume second entry of list corresponds to local crops.
                    # We only ever apply this during training.
                    x_norm_cls_reg = self.local_cls_norm(x[:, : self.n_storage_tokens + 1])
                elif self.untie_cls_and_patch_norms:
                    x_norm_cls_reg = self.cls_norm(x[:, : self.n_storage_tokens + 1])
                else:
                    x_norm_cls_reg = self.norm(x[:, : self.n_storage_tokens + 1])
                x_norm_patch = self.norm(x[:, self.n_storage_tokens + 1 :])
            else:
                x_norm = self.norm(x)
                x_norm_cls_reg = x_norm[:, : self.n_storage_tokens + 1]
                x_norm_patch = x_norm[:, self.n_storage_tokens + 1 :]
            output.append(
                {
                    "x_norm_clstoken": x_norm_cls_reg[:, 0],
                    "x_storage_tokens": x_norm_cls_reg[:, 1:],
                    "x_norm_patchtokens": x_norm_patch,
                    "x_prenorm": x,
                    "masks": masks,
                }
            )
        return output

    def forward_features(self, x: Tensor | List[Tensor], masks: Optional[Tensor] = None) -> List[Dict[str, Tensor]]:
        if isinstance(x, torch.Tensor):
            return self.forward_features_list([x], [masks])[0]
        else:
            return self.forward_features_list(x, masks)

    def _get_intermediate_layers_not_chunked(self, x: Tensor, n: int = 1) -> List[Tensor]:
        x, (H, W) = self.prepare_tokens_with_masks(x)
        # If n is an int, take the n last blocks. If it's a list, take them
        output, total_block_len = [], len(self.blocks)
        blocks_to_take = range(total_block_len - n, total_block_len) if isinstance(n, int) else n
        for i, blk in enumerate(self.blocks):
            if self.rope_embed is not None:
                rope_sincos = self.rope_embed(H=H, W=W)
            else:
                rope_sincos = None
            x = blk(x, rope_sincos)
            if i in blocks_to_take:
                output.append(x)
        assert len(output) == len(blocks_to_take), f"only {len(output)} / {len(blocks_to_take)} blocks found"
        return output

    def get_intermediate_layers(
        self,
        x: torch.Tensor,
        *,
        n: Union[int, Sequence] = 1,  # Layers or n last layers to take
        reshape: bool = False,
        return_class_token: bool = False,
        return_extra_tokens: bool = False,
        norm: bool = True,
    ) -> Tuple[Union[torch.Tensor, Tuple[torch.Tensor, ...]]]:
        outputs = self._get_intermediate_layers_not_chunked(x, n)
        if norm:
            outputs_normed = []
            for out in outputs:
                if self.untie_cls_and_patch_norms:
                    x_norm_cls_reg = self.cls_norm(out[:, : self.n_storage_tokens + 1])
                    x_norm_patch = self.norm(out[:, self.n_storage_tokens + 1 :])
                    outputs_normed.append(torch.cat((x_norm_cls_reg, x_norm_patch), dim=1))
                else:
                    outputs_normed.append(self.norm(out))
            outputs = outputs_normed
        class_tokens = [out[:, 0] for out in outputs]
        extra_tokens = [out[:, 1 : self.n_storage_tokens + 1] for out in outputs]
        outputs = [out[:, self.n_storage_tokens + 1 :] for out in outputs]
        if reshape:
            B, _, h, w = x.shape
            outputs = [
                out.reshape(B, h // self.patch_size, w // self.patch_size, -1).permute(0, 3, 1, 2).contiguous()
                for out in outputs
            ]
        if not return_class_token and not return_extra_tokens:
            return tuple(outputs)
        elif return_class_token and not return_extra_tokens:
            return tuple(zip(outputs, class_tokens))
        elif not return_class_token and return_extra_tokens:
            return tuple(zip(outputs, extra_tokens))
        elif return_class_token and return_extra_tokens:
            return tuple(zip(outputs, class_tokens, extra_tokens))

    def forward(self, *args, is_training: bool = False, **kwargs) -> List[Dict[str, Tensor]] | Tensor:
        ret = self.forward_features(*args, **kwargs)
        if is_training:
            return ret
        else:
            return self.head(ret["x_norm_clstoken"])


def vit_small(patch_size=16, **kwargs):
    model = DinoVisionTransformer(
        patch_size=patch_size,
        embed_dim=384,
        depth=12,
        num_heads=6,
        ffn_ratio=4,
        **kwargs,
    )
    return model


def vit_base(patch_size=16, **kwargs):
    model = DinoVisionTransformer(
        patch_size=patch_size,
        embed_dim=768,
        depth=12,
        num_heads=12,
        ffn_ratio=4,
        **kwargs,
    )
    return model


def vit_large(patch_size=16, **kwargs):
    model = DinoVisionTransformer(
        patch_size=patch_size,
        embed_dim=1024,
        depth=24,
        num_heads=16,
        ffn_ratio=4,
        **kwargs,
    )
    return model


def vit_so400m(patch_size=16, **kwargs):
    model = DinoVisionTransformer(
        patch_size=patch_size,
        embed_dim=1152,
        depth=27,
        num_heads=18,
        ffn_ratio=3.777777778,
        **kwargs,
    )
    return model


def vit_huge2(patch_size=16, **kwargs):
    model = DinoVisionTransformer(
        patch_size=patch_size,
        embed_dim=1280,
        depth=32,
        num_heads=20,
        ffn_ratio=4,
        **kwargs,
    )
    return model


def vit_giant2(patch_size=16, **kwargs):
    """
    Close to ViT-giant, with embed-dim 1536 and 24 heads => embed-dim per head 64
    """
    model = DinoVisionTransformer(
        patch_size=patch_size,
        embed_dim=1536,
        depth=40,
        num_heads=24,
        ffn_ratio=4,
        **kwargs,
    )
    return model


def vit_7b(patch_size=16, **kwargs):
    model = DinoVisionTransformer(
        patch_size=patch_size,
        embed_dim=4096,
        depth=40,
        num_heads=32,
        ffn_ratio=3,
        **kwargs,
    )
    return model
'''

# ============================================================================
# SOURCE: dinov3.utils
# ============================================================================
_SOURCES['dinov3.utils'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

from .dtype import as_torch_dtype
from .utils import (
    cat_keep_shapes,
    count_parameters,
    fix_random_seeds,
    get_conda_env,
    get_sha,
    named_apply,
    named_replace,
    uncat_with_shapes,
)
'''
_PACKAGES.add('dinov3.utils')

# ============================================================================
# SOURCE: dinov3.utils.dtype
# ============================================================================
_SOURCES['dinov3.utils.dtype'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

from typing import Dict, Union

import numpy as np
import torch

TypeSpec = Union[str, np.dtype, torch.dtype]


_NUMPY_TO_TORCH_DTYPE: Dict[np.dtype, torch.dtype] = {
    np.dtype("bool"): torch.bool,
    np.dtype("uint8"): torch.uint8,
    np.dtype("int8"): torch.int8,
    np.dtype("int16"): torch.int16,
    np.dtype("int32"): torch.int32,
    np.dtype("int64"): torch.int64,
    np.dtype("float16"): torch.float16,
    np.dtype("float32"): torch.float32,
    np.dtype("float64"): torch.float64,
    np.dtype("complex64"): torch.complex64,
    np.dtype("complex128"): torch.complex128,
}


def as_torch_dtype(dtype: TypeSpec) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    if isinstance(dtype, str):
        dtype = np.dtype(dtype)
    assert isinstance(dtype, np.dtype), f"Expected an instance of nunpy dtype, got {type(dtype)}"
    return _NUMPY_TO_TORCH_DTYPE[dtype]
'''

# ============================================================================
# SOURCE: dinov3.utils.utils
# ============================================================================
_SOURCES['dinov3.utils.utils'] = r'''# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import logging
import os
import random
import subprocess
from typing import Callable, List, Optional, Tuple

import numpy as np
import torch
from torch import Tensor, nn

logger = logging.getLogger("dinov3")


def cat_keep_shapes(x_list: List[Tensor]) -> Tuple[Tensor, List[Tuple[int]], List[int]]:
    shapes = [x.shape for x in x_list]
    num_tokens = [x.select(dim=-1, index=0).numel() for x in x_list]
    flattened = torch.cat([x.flatten(0, -2) for x in x_list])
    return flattened, shapes, num_tokens


def uncat_with_shapes(flattened: Tensor, shapes: List[Tuple[int]], num_tokens: List[int]) -> List[Tensor]:
    outputs_splitted = torch.split_with_sizes(flattened, num_tokens, dim=0)
    shapes_adjusted = [shape[:-1] + torch.Size([flattened.shape[-1]]) for shape in shapes]
    outputs_reshaped = [o.reshape(shape) for o, shape in zip(outputs_splitted, shapes_adjusted)]
    return outputs_reshaped


def named_replace(
    fn: Callable,
    module: nn.Module,
    name: str = "",
    depth_first: bool = True,
    include_root: bool = False,
) -> nn.Module:
    if not depth_first and include_root:
        module = fn(module=module, name=name)
    for child_name_o, child_module in list(module.named_children()):
        child_name = ".".join((name, child_name_o)) if name else child_name_o
        new_child = named_replace(
            fn=fn,
            module=child_module,
            name=child_name,
            depth_first=depth_first,
            include_root=True,
        )
        setattr(module, child_name_o, new_child)

    if depth_first and include_root:
        module = fn(module=module, name=name)
    return module


def named_apply(
    fn: Callable,
    module: nn.Module,
    name: str = "",
    depth_first: bool = True,
    include_root: bool = False,
) -> nn.Module:
    if not depth_first and include_root:
        fn(module=module, name=name)
    for child_name, child_module in module.named_children():
        child_name = ".".join((name, child_name)) if name else child_name
        named_apply(
            fn=fn,
            module=child_module,
            name=child_name,
            depth_first=depth_first,
            include_root=True,
        )
    if depth_first and include_root:
        fn(module=module, name=name)
    return module


def fix_random_seeds(seed: int = 31):
    """
    Fix random seeds.
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def get_sha() -> str:
    cwd = os.path.dirname(os.path.abspath(__file__))

    def _run(command):
        return subprocess.check_output(command, cwd=cwd).decode("ascii").strip()

    sha = "N/A"
    diff = "clean"
    branch = "N/A"
    try:
        sha = _run(["git", "rev-parse", "HEAD"])
        subprocess.check_output(["git", "diff"], cwd=cwd)
        diff = _run(["git", "diff-index", "HEAD"])
        diff = "has uncommited changes" if diff else "clean"
        branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"])
    except Exception:
        pass
    message = f"sha: {sha}, status: {diff}, branch: {branch}"
    return message


def get_conda_env() -> Tuple[Optional[str], Optional[str]]:
    conda_env_name = os.environ.get("CONDA_DEFAULT_ENV")
    conda_env_path = os.environ.get("CONDA_PREFIX")
    return conda_env_name, conda_env_path


def count_parameters(module: nn.Module) -> int:
    c = 0
    for m in module.parameters():
        c += m.nelement()
    return c


def has_batchnorms(model: nn.Module) -> bool:
    bn_types = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)
    for _, module in model.named_modules():
        if isinstance(module, bn_types):
            return True
    return False
'''

# ============================================================================
# 单文件加载器与命令行。下面的适配只处理文件组织，不改网络/损失/优化算法。
# ============================================================================
class _SourceBundle(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in _SOURCES:
            return importlib.util.spec_from_loader(fullname, self, is_package=fullname in _PACKAGES)
        if fullname == 'dinov3' or fullname.startswith(('dinov3.', 'aic_dual_m2f.')):
            raise ModuleNotFoundError('Module outside this single-DINO bundle: '+fullname)
        return None

    def create_module(self, spec):
        return None

    def get_filename(self, fullname):
        return str(_BUNDLE_FILE)+'::'+fullname.replace('.', '/')+'.py'

    def get_source(self, fullname):
        return _SOURCES[fullname]

    def is_package(self, fullname):
        return fullname in _PACKAGES

    def exec_module(self, module):
        name = module.__name__
        source = _SOURCES[name]
        filename = self.get_filename(name)
        module.__file__ = filename
        if name in _PACKAGES:
            module.__path__ = []
        linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
        exec(compile(source, filename, 'exec'), module.__dict__)


def install_bundle():
    """Fail rather than silently mixing a pre-imported project with this version."""
    if any(isinstance(f, _SourceBundle) for f in sys.meta_path):
        return
    existing = [n for n in sys.modules if n in _SOURCES]
    if existing:
        raise RuntimeError('Run this file in a fresh Python process; already imported: '+str(existing[:4]))
    sys.meta_path.insert(0, _SourceBundle())


def bind_sample_lists(config):
    """Use exact embedded lists; preserve original checkpoint signatures/paths."""
    from aic_dual_m2f.data import dataset
    from aic_dual_m2f.engine import checkpoint
    texts = {str(config['data'][key]): text for key, text in EMBEDDED_LISTS.items()}
    original_read = dataset.read_names
    original_hash = checkpoint.sha256

    def read_names(path):
        text = texts.get(str(path))
        if text is None:
            return original_read(path)
        return [n.strip() for n in text.splitlines() if n.strip()]

    def sha256(path):
        text = texts.get(str(path))
        return hashlib.sha256(text.encode('utf-8')).hexdigest() if text is not None else original_hash(path)

    dataset.read_names = read_names
    checkpoint.sha256 = sha256


def save_single_source_snapshot(output):
    from aic_dual_m2f.train import write_json
    write_json(Path(output)/'source_hashes.json', {
        str(_BUNDLE_FILE): hashlib.sha256(_BUNDLE_FILE.read_bytes()).hexdigest(),
        'embedded_sources': {n:hashlib.sha256(s.encode()).hexdigest() for n,s in _SOURCES.items()},
    })


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--output', type=Path, help='New run directory; default ./outputs/dino_full_single')
    p.add_argument('--dino-weights', type=Path, help='DINOv3 ViT-L/16 pretrained .pth')
    p.add_argument('--images', type=Path, help='Original RGB images directory')
    p.add_argument('--masks', type=Path, help='Original official-ID masks directory')
    p.add_argument('--trainadd', type=Path, help='1024 degraded RGB images; reuse original masks')
    p.add_argument('--resume', type=Path, help='Resume optimizer/scheduler/RNG from this run last.pth')
    p.add_argument('--stop-after-epoch', type=int, help='Stop at epoch end; preserve full LR schedule')
    p.add_argument('--epochs', type=int, help='Total LR schedule length (original: 35)')
    p.add_argument('--workers', type=int, help='DataLoader workers (original: 4)')
    p.add_argument('--device', default='cuda')
    p.add_argument('--data-check', action='store_true', help='Check all input pairs and print plan; no GPU')
    p.add_argument('--check-only', action='store_true', help='Build model and check data; do not train')
    p.add_argument('--smoke-test', action='store_true', help='8 records x 2 epochs; keep full image/model sizes')
    args = p.parse_args()
    os.environ.setdefault('OMP_NUM_THREADS', '4')
    os.environ.setdefault('MKL_NUM_THREADS', '4')
    install_bundle()
    import torch
    config = deepcopy(DEFAULT_CONFIG)
    if args.resume:
        checkpoint = torch.load(args.resume, map_location='cpu', weights_only=False)
        config = checkpoint['config']
        del checkpoint
        config['training']['output_dir'] = str(args.resume.resolve().parent)
    for arg, group, key in [
        (args.output,'training','output_dir'), (args.dino_weights,'model','dino_weights'),
        (args.images,'data','images_dir'), (args.masks,'data','masks_dir'),
        (args.trainadd,'data','hard_images_dir')]:
        if arg is not None:
            config[group][key] = str(arg.resolve())
    config['training']['output_dir'] = str(Path(config['training']['output_dir']).resolve())
    if args.epochs is not None:
        config['training']['max_epochs'] = args.epochs
    if args.workers is not None:
        config['training']['num_workers'] = args.workers
    if args.smoke_test:
        if not args.output and not args.resume:
            p.error('--smoke-test requires a separate --output directory')
        config['diagnostics']['train_limit'] = 8
        config['training'].update(max_epochs=2, warmup_epochs=0, log_every_steps=1)
    t = config['training']
    if not 0 <= t['warmup_epochs'] < t['max_epochs']:
        p.error('Total epochs must exceed warmup epochs (3 in the original run)')
    if t['num_workers'] < 0:
        p.error('--workers must be nonnegative')
    if not Path(config['model']['dino_weights']).is_file():
        p.error('Missing pretrained weights; specify --dino-weights /path/to/model.pth')
    bind_sample_lists(config)
    from aic_dual_m2f import train_full
    train_full.validate_full_config(config)
    if args.data_check:
        from collections import Counter
        import math
        records, val = train_full.prepare_records(config)
        print(json.dumps({'records':len(records),'sources':dict(Counter(r[2] for r in records)),
            'validation_records':len(val),'epochs':t['max_epochs'],
            'steps_per_epoch':math.ceil(len(records)/t['target_effective_batch']),
            'output':t['output_dir'],'sample_lists':'embedded','versions':VERIFIED_ENV}))
        return
    # The full-data training loop is the original one, with an in-memory config.
    train_full.load_config = lambda _: config
    train_full.source_snapshot = save_single_source_snapshot
    argv = ['train_full','--config','<embedded>','--device',args.device]
    if args.resume:
        argv += ['--resume', str(args.resume.resolve())]
    if args.stop_after_epoch is not None:
        argv += ['--stop-after-epoch', str(args.stop_after_epoch)]
    if args.check_only:
        argv += ['--check-only']
    old_argv = sys.argv
    try:
        sys.argv = argv
        train_full.main()
    finally:
        sys.argv = old_argv


if __name__ == '__main__':
    main()
