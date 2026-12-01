# Codex Task — SAM3 LoRA Baseline v1（目标：显著减少训练时间）

## 0. 任务目标

现在在 AIC 项目中实现并运行第一版：

```text
SAM3 LoRA Baseline v1
```

本实验的首要目标不是追求最高 mIoU，而是：

> **在尽量保持 SAM3 对 AIC 的适配能力的同时，相比 Full Fine-tuning v1 显著减少训练时间和训练显存。**

Full-FT 已经完成工程 benchmark，当前最佳可运行配置 C 为：

```text
physical batch = 1
gradient accumulation = 4
effective batch = 4

Vision activation checkpointing = ON
Decoder activation checkpointing = OFF
Pixel decoder activation checkpointing = OFF

mean = 0.972931 sec/image
median = 0.972823 sec/image

peak allocated VRAM ≈ 29.18 GB
peak reserved VRAM ≈ 30.45 GB
```

Full-FT batch=2 已确认 OOM。

因此本 LoRA v1 必须输出与上述 Full-FT C **可直接比较的**：

```text
sec/image
sec/optimizer-update
peak allocated VRAM
peak reserved VRAM
Fold0 mIoU
```

---

# 1. 工作目录：所有本轮新内容只能写入 lora_v1

首先新建：

```text
/root/autodl-tmp/aic/code2/lora_v1/
```

本轮所有新生成内容都必须位于该目录内，包括：

- Python 代码
- LoRA implementation
- config
- tests
- cache
- virtual env（如果需要）
- logs
- benchmark
- parameter census
- gradient census
- overfit test
- checkpoints
- adapter weights
- final Fold0 results
- visualizations
- reports

建议结构：

```text
/root/autodl-tmp/aic/code2/lora_v1/
├── src/
├── configs/
├── scripts/
├── tests/
├── .cache/
├── outputs/
└── README.md
```

以下目录只允许读取：

```text
/root/autodl-tmp/aic/code2/baseline_v1
/root/autodl-tmp/aic/code2/models
/root/autodl-tmp/aic/code2/zero
/root/autodl-tmp/aic/code
/root/autodl-tmp/aic/train
/root/autodl-tmp/aic/splits
/root/autodl-tmp/aic/test_1
```

不要修改 Full-FT baseline_v1。

---

# 2. 模型、数据、Prompt、Loss 都保持不变

为了让 LoRA v1 与 Full-FT v1 可解释地比较，以下内容必须与 baseline_v1 保持一致：

## Pretrained model

继续使用：

```text
/root/autodl-tmp/aic/code2/models/sam3_justin331_main
```

模型来源仍然只能是：

```text
Justin331/sam3
```

不得下载其他 SAM3 权重。

## Official implementation

继续以现有：

```text
/root/autodl-tmp/aic/code2/models/sam3-main
```

以及 baseline_v1 已验证适配为依据。

## Train / Val

```text
Train = Fold1-4 = 5597
Val   = Fold0   = 1399
```

不得重新 split。

## Input

```text
AIC 1024×1024
→ deterministic resize to SAM3 1008×1008
```

不做 native-1024 架构修改。

## Fixed prompts

保持：

```text
background
building
road
water
barren land
vegetation
agricultural land
vehicle
```

不得做 prompt engineering。

## Data adapter

继续：

```text
1 image
+ 8 FindQuery
+ 8 binary semantic_target
+ valid_pixel_mask for GT=0 Ignore
```

## Ignore

继续使用 baseline_v1 已通过测试的：

```text
GT == 0 → valid_pixel_mask=False
```

不得把 Ignore 变成 Background。

## Loss

继续使用 baseline_v1 已验证的：

```text
SAM3 official semantic loss
+ AIC Ignore valid-mask adaptation
```

不得新增：

```text
class weight
Barren weight
Vehicle weight
extra Focal experiment
Tversky
boundary loss
额外 CE
```

## Augmentation

仍然：

```text
NO RANDOM AUGMENTATION
```

---

# 3. LoRA v1 的核心参数更新策略

本轮不是“全模型所有 Linear 都 LoRA”。

使用以下明确策略：

```text
Vision Backbone
├── early ViT blocks:
│     base weights = FROZEN
│     no LoRA
│
└── last 6 ViT blocks:
      base weights = FROZEN
      Attention qkv = LoRA
      Attention output projection = LoRA
      MLP = FROZEN

Text / Language Tower
└── completely FROZEN

Vision Neck / Projection
└── FULL TRAIN

Fusion Encoder
└── FULL TRAIN

Transformer Decoder
└── FULL TRAIN

Pixel / Segmentation Decoder
└── FULL TRAIN

Semantic / Mask Head
└── FULL TRAIN

Presence Head / Presence-related task modules
└── FULL TRAIN
```

原则：

> **大视觉 backbone 只做少量 LoRA 域适配；语言塔完全冻结；负责 AIC taxonomy / mask / fusion 的任务相关层正常全参训练。**

---

# 4. 在真正注入 LoRA 前必须枚举真实模块名

禁止凭经验硬编码：

```text
attn.qkv
attn.proj
```

先从当前真实 SAM3 model：

```python
for name, module in model.named_modules():
    ...
```

枚举：

```text
Vision backbone block 数量
每个 ViT block 的 Attention 类
Q/K/V projection 的真实 module name
Attention output projection 的真实 module name
MLP module name
Vision neck
Fusion encoder
Decoder
Pixel decoder
Semantic head
Presence head
```

生成：

```text
/root/autodl-tmp/aic/code2/lora_v1/outputs/preflight/model_module_map.txt
```

只有确认真实结构后才注入 LoRA。

---

# 5. Last 6 blocks 的定义必须动态获取

不要假定 ViT 一定是 32 blocks。

运行时：

```text
num_blocks = 实际 ViT block 数
target_blocks = 最后 6 个 block
```

记录：

```text
num_blocks
target block indices
```

例如如果真实 block 数为 N：

```text
N-6 ... N-1
```

只在这些 block 的 Attention projection 上注入 LoRA。

---

# 6. LoRA v1 超参数固定

本轮固定：

```text
rank r       = 8
alpha        = 16
dropout      = 0.0
scaling      = alpha / r
```

不要在本轮搜索：

```text
r=4/16/32
alpha
dropout
```

这些属于 LoRA v2 以后的 ablation。

---

# 7. LoRA 注入目标

第一版只针对：

```text
last 6 ViT blocks
→ Attention QKV projection
→ Attention output projection
```

如果官方实现：

```text
Q/K/V = 一个合并 nn.Linear
```

则对该完整 QKV Linear 做 LoRA。

如果 Q/K/V 是分开的：

对实际 Q/K/V Linear 分别做 LoRA。

第一版不要给：

```text
Vision MLP
Text Tower
Fusion
Decoder
Pixel Decoder
```

加 LoRA。

后四者按本 Prompt要求正常 full-train。

---

# 8. LoRA 实现方式

先搜索官方 SAM3 source 和当前环境是否已有：

```text
LoRA
PEFT
adapter
```

如果官方代码没有成熟、明确兼容的 LoRA 路径：

不要强行套 Hugging Face `get_peft_model()`。

优先在：

```text
code2/lora_v1/src/
```

实现一个最小、透明、可测试的：

```python
LoRALinear
```

要求：

```text
base nn.Linear.weight frozen
base bias 保持原定义
LoRA A/B trainable
forward = base(x) + scaling * B(A(x))
```

LoRA A/B 初始化应遵循常见稳定方式，确保：

```text
初始 LoRA delta ≈ 0
```

从而模型注入 LoRA 后、训练前的输出应与原 pretrained SAM3 基本一致。

必须做数值等价 smoke：

```text
同一输入
注入 LoRA 前 output
注入 LoRA 后但未训练 output
```

比较 max/mean absolute difference。

如果初始化设计正确：

差异应接近浮点容差。

---

# 9. Frozen Vision Prefix 必须真正停止反向图

LoRA 只在最后 6 个 ViT blocks。

因此前面的 frozen ViT prefix 不应继续保存完整 backward graph。

如果 SAM3 ViT forward 结构允许安全拆分：

```text
early frozen blocks
→ no_grad / detached feature
→ last 6 LoRA blocks
```

这样才能真正减少训练时间。

但不得为了 no_grad 错误破坏：

```text
position information
feature shape
residual connection
RoPE
window attention
neck input
```

必须根据真实 ViT forward 安全实现。

如果官方 forward 无法简单分段：

优先实现正确性，再报告 frozen prefix 仍然产生了多少 autograd graph。

不能为了速度改变模型数学语义。

---

# 10. Text Tower 完全冻结

固定 8 prompts：

```text
background
building
road
water
barren land
vegetation
agricultural land
vehicle
```

因此本轮：

```text
Text / Language Tower:
requires_grad = False
not in optimizer
```

如果官方 pipeline 支持安全缓存固定 prompt 的 frozen text embeddings：

可以实现 **可选工程优化**：

```text
8 fixed prompts
→ frozen text encoder
→ cache embeddings once
```

但必须：

1. 与逐次 text-forward 做数值等价测试；
2. 输出差异在合理浮点容差内；
3. 不改变 tokenization/prompt；
4. 如果实现复杂或有状态依赖，则不要强行缓存。

缓存只是速度优化，不是本轮必须条件。

---

# 11. 全参训练的任务相关层

以下模块保持：

```text
requires_grad = True
```

并进入 optimizer：

```text
Vision neck / projection
Fusion encoder
Transformer decoder
Pixel / segmentation decoder
Semantic / mask head
Presence-related task modules
```

不要把这些层也冻结，否则实验会变成“LoRA-only”，与当前设计不同。

---

# 12. Optimizer parameter groups

使用：

```text
AdamW
```

构造 optimizer 时：

**只传 trainable parameters。**

禁止把 frozen 840M 参数全部塞入 optimizer。

建议 parameter groups：

## Group A — LoRA A/B

```text
LR = 1e-4
weight_decay = 0
```

## Group B — Task-layer normal weights

包括：

```text
Vision neck
Fusion
Decoder
Pixel decoder
Semantic head
Presence head
```

使用：

```text
LR = 8e-5
weight_decay = 0.1
```

## Group C — bias / LayerNorm

只针对 trainable task layers：

```text
LR = 8e-5
weight_decay = 0
```

Text 和 frozen Vision base：

```text
not in optimizer
```

---

# 13. Scheduler / Clip / Precision

为了减少实验变量，继续沿用 baseline_v1 的：

```text
official inverse-square-root scheduler
gradient clip max norm = 0.1
BF16 = ON
```

不要换 cosine。

不要换 FP16/FP32。

如果 BF16 当前 GPU不可用：

停止并报告。

---

# 14. LoRA 参数与冻结参数 Census

LoRA 注入完成后，在任何训练前输出：

```text
Total model parameters
Frozen parameters
Trainable parameters
Trainable ratio

LoRA parameters
Full-train task-layer parameters
```

并按模块列出：

```text
Vision early blocks          FROZEN
Vision last6 base weights    FROZEN
Vision last6 LoRA A/B        TRAINABLE
Vision MLP                   FROZEN
Text tower                   FROZEN
Vision neck                  TRAINABLE
Fusion encoder               TRAINABLE
Transformer decoder          TRAINABLE
Pixel decoder                TRAINABLE
Semantic head                TRAINABLE
Presence head                TRAINABLE
```

生成：

```text
outputs/preflight/trainable_parameter_census.json
outputs/preflight/TRAINABLE_PARAMETER_CENSUS.md
```

---

# 15. LoRA Target Report

生成：

```text
outputs/preflight/lora_targets.txt
```

列出每一个实际注入的 module full name。

同时记录：

```text
target_count
LoRA params per target
total LoRA params
```

如果：

```text
target_count == 0
```

立即停止。

---

# 16. One-batch Gradient Census

用原始 pretrained checkpoint + 新 LoRA 初始化。

固定一个 batch：

```text
forward
loss
backward
```

不 optimizer step。

必须确认：

```text
Frozen early Vision base:
grad = None

Last6 Vision base:
grad = None

LoRA A/B:
grad != None

Text:
grad = None

Vision neck:
grad != None

Fusion:
grad != None

Decoder:
grad != None

Pixel decoder:
grad != None

Semantic head:
grad != None

Presence-related trainable modules:
grad != None
```

同时检查：

```text
NaN = none
Inf = none
```

生成：

```text
outputs/preflight/gradient_census.json
```

如果 LoRA A/B 大量 `grad=None`：

停止，不得进入正式 benchmark。

---

# 17. Activation Checkpointing：LoRA v1 不照搬 Full-FT

因为 LoRA + Freeze 后显存条件完全改变。

初始 benchmark 配置：

```text
Frozen early Vision:
CP OFF

Last 6 LoRA Vision blocks:
CP OFF

Decoder:
CP OFF

Pixel Decoder:
CP OFF
```

目的：

> 使用 LoRA 省出的显存换回训练速度。

如果 OOM，再按以下顺序逐步开启：

```text
1. Pixel Decoder CP ON
2. Decoder CP ON
3. Last 6 LoRA Vision blocks CP ON
```

不要给 frozen early Vision 开 activation checkpointing。

---

# 18. Batch Benchmark：目标是训练速度

本 LoRA v1 的首要目标是减少训练时间。

必须重新 benchmark：

```text
A: batch=4, accumulation=1
B: batch=2, accumulation=2
C: batch=1, accumulation=4
```

都保持：

```text
effective batch = 4
```

测试顺序：

```text
4 → 2 → 1
```

每个可运行配置：

```text
warmup = 5 optimizer updates
measure = 50 optimizer updates
```

由于 effective batch=4，因此每个正式测量配置都处理：

```text
50 × 4 = 200 images
```

保证公平。

每个 benchmark 必须真的执行：

```text
forward
loss
backward
gradient clip
AdamW optimizer.step
zero_grad
scheduler step（按正式逻辑）
```

确保 optimizer state 已真实分配。

---

# 19. Benchmark 记录指标

每个配置输出：

```text
batch
accumulation
effective batch

LoRA CP
Decoder CP
Pixel Decoder CP

mean sec/image
median sec/image
mean sec/optimizer-update
median sec/optimizer-update

peak allocated VRAM
peak reserved VRAM

mean GPU util
median GPU util

OOM yes/no
```

保存：

```text
outputs/preflight/lora_speed_benchmark.json
outputs/preflight/LORA_SPEED_BENCHMARK.md
```

---

# 20. 与 Full-FT C 的速度对照

Full-FT 当前工程基线：

```text
mean sec/image = 0.972931
median sec/image = 0.972823
```

计算：

```text
speedup_percent
throughput_images_per_sec
estimated_epoch_train_time
```

例如：

```text
speedup = (0.972931 - LoRA_sec_per_image) / 0.972931
```

本轮目标是明显提速。

---

# 21. Speed Gate

因为用户做 LoRA v1 的首要目的就是减少训练时间：

如果最佳稳定 LoRA 配置相对 Full-FT C：

```text
speedup < 15%
```

则：

**不要自动开始长时间正式训练。**

先停止并向用户汇报：

```text
LoRA speedup insufficient for stated objective
```

同时提供：

```text
trainable param reduction
VRAM reduction
best measured speedup
```

如果：

```text
speedup >= 15%
```

并且其他 sanity checks 通过：

继续正式训练。

如果速度提升非常大：

仍然不要改变其他实验变量。

---

# 22. Batch 选择规则

在所有稳定、不 OOM 的配置中：

优先选择：

```text
sec/image 最低
```

作为 formal training 配置。

如果两组：

```text
sec/image 差异 < 3%
```

优先选择：

```text
显存更安全
```

的一组。

建议保留至少约：

```text
2 GiB
```

显存安全余量。

---

# 23. LoRA Overfit32

速度 benchmark 通过以后：

从原始 pretrained SAM3 + fresh LoRA 初始化重新开始。

固定同 baseline_v1 的 32 个 Train 样本。

使用选定：

```text
batch / accumulation
LoRA config
CP config
optimizer
loss
```

最多：

```text
20 epochs
```

要求：

```text
no NaN
no Inf
loss 明显下降
主要 present classes 的训练指标改善
```

如果完全学不动：

停止 formal training。

Overfit32 权重不得用于正式训练初始化。

---

# 24. Formal Training：重新从原始 SAM3 初始化

正式训练必须重新：

```text
load original pretrained SAM3
inject fresh LoRA
load no overfit weights
```

固定：

```text
Train = 5597
Val = Fold0 1399
```

所有协议冻结。

---

# 25. Epoch / Early Stopping

为了与 Full-FT baseline 对照：

```text
max_epochs = 40
patience = 8
min_delta = 1e-4
```

唯一 early-stop / best 指标：

```text
Fold0 AIC official-style 8-class mIoU
```

不要按：

```text
train loss
presence accuracy
COCO AP
SAM3 internal metric
```

选 best。

---

# 26. 每 Epoch 完整 Fold0 Validation

每个 epoch：

```text
1399 images
```

固定：

```text
8 prompts
one visual pass if current pipeline supports
8-class score maps
continuous resize back to 1024
argmax
internal 0..7 → official 1..8
GT=0 Ignore excluded
```

输出：

```text
Background IoU
Building IoU
Road IoU
Water IoU
Barren IoU
Vegetation IoU
Agricultural IoU
Vehicle IoU

mIoU
Pixel Accuracy
```

---

# 27. 不改变 Background 协议

仍然：

```text
"background"
```

作为显式第 1 个 prompt。

不要在 LoRA v1 中改成：

```text
7 foreground + complement
```

否则和 Zero-shot / Full-FT 不可直接比较。

---

# 28. 正式训练日志

保存：

```text
epoch
train total loss
semantic loss
dice loss
presence loss
LoRA LR
task-layer LR
train sec/image
train epoch time
val time

8 class IoUs
mIoU
Pixel Accuracy

peak VRAM
best mIoU
patience counter
```

---

# 29. Checkpoint 策略：保存 Adapter + Task Layers

LoRA v1 不需要每次复制完整 6.5G base model。

Canonical best checkpoint：

```text
outputs/sam3_lora_v1/weights/best_adapter.pt
```

至少保存：

```text
LoRA A/B state_dict
Vision neck trainable state
Fusion encoder trainable state
Decoder trainable state
Pixel decoder trainable state
Semantic head trainable state
Presence-related trainable state

epoch
mIoU
LoRA config
target module list
base checkpoint SHA
prompt hash
split hash
training config hash
```

推理恢复：

```text
base SAM3
+ inject same LoRA modules
+ load best_adapter.pt
```

---

# 30. Last Resume Checkpoint

另保存：

```text
outputs/sam3_lora_v1/checkpoints/last.pt
```

包含：

```text
trainable model state
optimizer state
scheduler state
epoch / global step
AMP/scaler state（若有）
config hashes
```

确保 resume。

不要每 epoch 留一个完整 checkpoint。

---

# 31. 可选 Merge 只作为导出，不作为 canonical

训练结束后如确有需要：

可以生成：

```text
merged_model
```

用于测试部署。

但：

```text
best_adapter.pt
+ base checkpoint SHA
```

必须始终作为 canonical 可复现版本。

不要只保留 merge 后模型。

---

# 32. 最终 Best Fold0 独立复算

训练结束后：

```text
original base SAM3
+ fresh LoRA injection
+ load best_adapter.pt
```

重新完整跑：

```text
Fold0 = 1399
```

保存最终：

```text
predictions/
official_summary.json
per_class_iou.csv
confusion_matrix.csv
confusion_matrix.png
per_image_metrics.csv
```

验证最终结果与 best epoch 日志一致。

---

# 33. 最终必须对比四条路线

从真实 artifact 读取：

```text
SAM3 Zero-shot
SAM3 Full-FT v1（若正式结果已产生）
SAM3 LoRA v1
YOLO26l-sem Fine-tuned
```

表格：

```text
Method
Trainable parameters
Trainable ratio
Physical batch
Accumulation
Peak VRAM
sec/image training
estimated / actual epoch time
Best Fold0 mIoU
```

以及逐类：

```text
Background
Building
Road
Water
Barren
Vegetation
Agricultural
Vehicle
```

---

# 34. LoRA v1 的最终成功标准

不要只看 mIoU。

至少同时评价：

## Efficiency

```text
训练 sec/image 比 Full-FT C 快多少
Peak VRAM 少多少
Trainable params 少多少
```

## Accuracy

```text
Fold0 mIoU
各类 IoU
```

最终报告回答：

> LoRA v1 是否在明显减少训练时间的同时保留了足够的 AIC segmentation 能力？

---

# 35. 正式输出目录

所有结果：

```text
/root/autodl-tmp/aic/code2/lora_v1/outputs/sam3_lora_v1/
```

建议：

```text
sam3_lora_v1/
├── README.md
├── resolved_config.yaml
├── lora_config.json
├── base_model_provenance.json
├── environment.txt
├── config_hashes.json
│
├── preflight/
│   ├── model_module_map.txt
│   ├── lora_targets.txt
│   ├── trainable_parameter_census.json
│   ├── gradient_census.json
│   ├── lora_speed_benchmark.json
│   ├── LORA_SPEED_BENCHMARK.md
│   └── overfit32/
│
├── logs/
│   ├── train.log
│   ├── train_history.csv
│   └── train_history.jsonl
│
├── weights/
│   └── best_adapter.pt
│
├── checkpoints/
│   └── last.pt
│
├── final_fold0/
│   ├── predictions/
│   ├── official_summary.json
│   ├── per_class_iou.csv
│   ├── per_image_metrics.csv
│   ├── confusion_matrix.csv
│   ├── confusion_matrix.png
│   └── visualizations/
│
└── comparison/
    └── efficiency_accuracy_comparison.csv
```

---

# 36. 不允许为了速度偷偷改变的问题

禁止：

```text
降低1008输入
改变8 prompts
删掉 background
修改 loss
使用 class weight
添加增强
减少 Train 数据
跳过 Fold0 完整验证
使用其他权重
使用 Test1
量化训练
FP8
TensorRT training
```

如果 LoRA v1 仍不够快：

如实报告。

不要通过改变任务定义获得“假提速”。

---

# 37. 最终向用户汇报

终端最终高密度汇报：

```text
SAM3 LoRA Baseline v1

LoRA
----
Vision blocks:
Target last N blocks:
Target modules:
Rank:
Alpha:
Dropout:

Parameters
----------
Total:
Frozen:
Trainable:
LoRA:
Full-train task layers:
Trainable ratio:

Benchmark
---------
Full-FT C sec/image: 0.972931
LoRA selected batch:
LoRA accumulation:
LoRA effective batch:
LoRA sec/image:
Speedup:
Full-FT peak VRAM:
LoRA peak VRAM:
VRAM reduction:

Preflight
---------
LoRA injection: PASS/FAIL
Output equivalence before training: PASS/FAIL
Gradient census: PASS/FAIL
Overfit32: PASS/FAIL

Training
--------
Epochs completed:
Best epoch:
Early stop:
Total training time:
Mean epoch time:

Fold0 Best
----------
Background IoU:
Building IoU:
Road IoU:
Water IoU:
Barren IoU:
Vegetation IoU:
Agricultural IoU:
Vehicle IoU:

mIoU:
Pixel Accuracy:

Conclusion
----------
LoRA speed objective achieved: YES/NO
Accuracy vs Full-FT:
Accuracy vs Zero-shot:
Recommended next step:
```

并给出：

```text
Result directory:
/root/autodl-tmp/aic/code2/lora_v1/outputs/sam3_lora_v1

Best adapter:
...

README:
...
```

---

# 38. 最重要的实验定义

相对于 Full-FT v1，本轮主要变化只有：

```text
Vision:
  大部分冻结
  最后6个block Attention使用LoRA

Text:
  冻结

Task layers:
  全参训练
```

以下全部保持一致：

```text
AIC data
Train/Val
1008
8 prompts
Ignore
semantic loss
no augmentation
evaluator
effective batch target
epoch/patience
```

本轮最重要的评价不是“LoRA是否用了更少参数”，而是：

> **是否真正让 SAM3 的训练 sec/image 和每 epoch 时间显著下降。**

现在开始执行。
