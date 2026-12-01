# Codex Task — SAM3 Full Fine-tuning Baseline v1

## 0. 任务性质

现在开始实现并运行 AIC 项目的第一版 **SAM3 Full Fine-tuning Baseline v1**。

这不是新的 zero-shot 实验，也不是 prompt engineering 实验。

本实验只回答一个核心问题：

> 在保持同一套 8 个文本概念、尽量沿用 SAM3 官方 semantic training 路径、不使用 LoRA/冻结/类别重采样/类别权重/随机数据增强/额外自定义 loss 的情况下，使用 AIC 官方 Train supervision 对完整 SAM3 做 Full Fine-tuning，固定 Fold0 上能达到多少 8-class mIoU？

本任务允许正式训练。

---

# 1. 在开始编码前必须重新阅读的本地证据

先读取以下本地文件：

```text
D:\aic\SAM3_TRAINING_CODE_REVIEW.md
D:\aic\SAM3_BASELINE_DESIGN_HANDOFF.md
D:\aic\sam3-main
```

其中：

```text
D:\aic\sam3-main
```

是已经下载好的 SAM3 官方训练代码。

不要重新下载 GitHub 官方代码。

这些文件中已经确认的事实是本任务设计依据，包括：

- 官方训练入口与 Trainer；
- `Datapoint` / `FindQuery`；
- direct `semantic_target`；
- negative/empty query；
- `SemanticSegCriterion`；
- Ignore 缺少原生 pixel-level masking；
- full-FT recipe；
- 1008 模型路径；
- official optimizer/scheduler/precision 参考；
- checkpoint/resume；
- current zero-shot baseline。

如果服务器真实代码与报告有冲突：

**以服务器上与本地官方源码实际代码为准，并记录差异。**

---

# 2. 核心实验协议：本轮必须冻结

实验名：

```text
sam3_full_ft_baseline_v1
```

固定原则：

```text
Initialization:
  existing pretrained SAM3 from Justin331/sam3 only

Fine-tuning:
  FULL

Freeze:
  NONE

LoRA:
  NONE

Prompt tuning:
  NONE

Random augmentation:
  NONE

Class weighting:
  NONE

Class-aware sampling:
  NONE

Oversampling:
  NONE

Pseudo labels:
  NONE

Extra custom task loss:
  NONE

Test1:
  NOT USED
```

唯一允许对官方 semantic loss 做的功能性改动：

> 增加 AIC `GT=0 Ignore` 所必需的 `valid_pixel_mask` 支持。

这不是新的上分 loss，不允许借此引入任何 class-specific weight、额外 regularizer 或新损失项。

---

# 3. 服务器根目录与禁止修改范围

AIC 根目录：

```text
/root/autodl-tmp/aic
```

SAM3 工作目录：

```text
/root/autodl-tmp/aic/code2
```

当前已有：

```text
code2/models/
code2/zero/
```

本轮首先新建且仅使用以下 Baseline 工作目录：

```text
/root/autodl-tmp/aic/code2/baseline_v1/
```

本轮所有新生成的代码、配置、环境、缓存、日志、测试产物、checkpoint、权重和最终输出都必须位于该目录内部。

建议：

```text
code2/baseline_v1/
├── configs/
├── data/
├── src/
├── scripts/
├── tests/
└── outputs/
```

禁止修改：

```text
/root/autodl-tmp/aic/code/                     # YOLO 项目
/root/autodl-tmp/aic/train/images
/root/autodl-tmp/aic/train/masks
/root/autodl-tmp/aic/splits/v1
/root/autodl-tmp/aic/test_1
/root/autodl-tmp/aic/code2/models/sam3-main    # 官方训练代码镜像，保持只读
/root/autodl-tmp/aic/code2/models/sam3_justin331_main  # 原始模型 snapshot，保持只读
```

AIC-specific adapter / masked criterion / evaluator / config 全部放到：

```text
code2/baseline_v1/
```

不要直接 patch 官方镜像。

---

# 4. 唯一模型权重来源

模型必须只来自现有：

```text
/root/autodl-tmp/aic/code2/models/sam3_justin331_main
```

其来源必须仍然是：

```text
https://huggingface.co/Justin331/sam3/tree/main
```

禁止下载：

- facebook/sam3 权重；
- 其他 SAM3 权重；
- 其他 checkpoint；
- 额外训练数据。

正式训练前再次计算关键 checkpoint SHA-256，并与 zero-shot provenance 对账。

如果该本地 snapshot 无法供官方 training builder 初始化：

停止并报告。

不要换权重来源。

---

# 5. 官方训练代码来源

服务器优先使用已有：

```text
/root/autodl-tmp/aic/code2/models/sam3-main
```

作为训练 implementation source。

本地：

```text
D:\aic\sam3-main
```

作为源码核对依据。

如果两边代码有差异：

生成：

```text
code2/baseline_v1/outputs/sam3_full_ft_baseline_v1/source_diff_report.txt
```

说明差异。

不要联网更新仓库。

---

# 6. 第一版 Baseline 明确使用官方 1008 模型路径

本轮 **不要修改 SAM3 架构以强行原生 1024**。

源码审阅已经确认：

- ViT builder 使用 1008；
- patch size/stride = 14；
- decoder resolution 也存在 1008 路径；
- 1024 不是 14 的整数倍；
- 单纯改 transform resolution 不等于原生支持 1024。

因此本轮固定：

```text
AIC source image: 1024×1024
        ↓
deterministic resize
        ↓
SAM3 input: 1008×1008
```

这是 deterministic preprocessing，不算随机数据增强。

Validation：

```text
SAM3 score maps at model resolution
        ↓
按正确连续插值恢复到 1024×1024
        ↓
8-class argmax
        ↓
AIC evaluator
```

不要将最终离散 class-id mask 用 bilinear resize。

推荐：

```text
continuous logits / probabilities → bilinear resize to 1024
then argmax
```

具体 post-process 应尽可能复用当前已通过验收的 zero-shot batched pipeline 和官方 SAM3 processor/post-process 逻辑。

---

# 7. 数据划分必须固定

Train：

```text
Fold1 + Fold2 + Fold3 + Fold4
= 5597 images
```

Validation：

```text
Fold0
= 1399 images
```

使用现有：

```text
/root/autodl-tmp/aic/splits/v1
```

不要重新 split。

不要复制/移动官方数据。

使用 manifest/path list。

正式训练前确认：

```text
train_count == 5597
val_count == 1399
intersection == 0
```

记录 split SHA。

不要重新做完整 Dataset Audit；此前数据已通过验收。

---

# 8. 固定 8 个 Prompt

本轮必须与 SAM3 zero-shot v1 完全保持一致：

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

内部顺序：

```text
0 Background
1 Building
2 Road
3 Water
4 Barren
5 Vegetation
6 Agricultural
7 Vehicle
```

AIC Official ID：

```text
1 Background
2 Building
3 Road
4 Water
5 Barren
6 Vegetation
7 Agricultural
8 Vehicle
```

Validation prediction：

```python
official_id = internal_argmax + 1
```

GT：

```text
0 = Ignore
```

不要把 GT=0 当 Background。

不要改变 prompt wording。

---

# 9. AIC Data Adapter：一张图就是一个 datapoint

不要把一张图复制成 8 张。

每张 AIC image 应构造成一个 SAM3 datapoint，并携带 8 个固定 `FindQuery`。

逻辑结构：

```text
image
├── "background"        → (GT == 1)
├── "building"          → (GT == 2)
├── "road"              → (GT == 3)
├── "water"             → (GT == 4)
├── "barren land"       → (GT == 5)
├── "vegetation"        → (GT == 6)
├── "agricultural land" → (GT == 7)
└── "vehicle"           → (GT == 8)
```

每个：

```text
semantic_target
```

都是 binary semantic mask。

同一类别中所有 disconnected regions 都属于同一 semantic target。

禁止：

- connected-components → fake instances；
- fake bbox；
- pseudo instance IDs；
- 为了匹配 detection pipeline 人工制造 box supervision。

官方 direct semantic route 已经支持 semantic target。

---

# 10. Absent class 必须保留为 negative query

每张图始终保留 8 个 query。

例如图中无 Vehicle：

```text
query_text = "vehicle"
semantic_target = all zeros
presence_target = false
```

不要删除 absent-class query。

必须检查：

```text
FilterEmptyTargets
FilterNonExhaustiveFindQueries
```

或其他 transform 是否会误删这类 query。

如果会：

在 AIC pipeline 中禁用/绕过对应行为。

正式训练前统计：

```text
每个类别：
positive-query images
negative-query images
```

仅用于验收，不做 sampling reweight。

---

# 11. Ignore=0：必须做最小正确适配

AIC：

```text
GT == 0
```

是 Ignore。

构造：

```python
valid_pixel_mask = (gt != 0)
```

要求：

```text
Ignore 不参与任何 pixel-level semantic loss
Ignore 不变成 Background
Ignore 不变成 negative pixel
```

---

# 12. Masked Semantic Criterion 的实现原则

尽量继承/包装官方：

```text
SemanticSegCriterion
```

不要改官方 loss 的任务定义。

只增加：

```text
valid_pixel_mask
```

传播与 masked reduction。

需要正确处理：

## 12.1 semantic BCE / focal

只在：

```text
valid_pixel_mask == True
```

区域累计。

## 12.2 semantic Dice

Ignore pixels 必须完全从：

```text
intersection
prediction mass
target mass
```

中排除。

不能仅把 Ignore target 置零，否则 prediction mass 仍会受到惩罚。

## 12.3 semantic presence

对某 query：

```python
presence_target = ((semantic_target == 1) & valid_pixel_mask).any()
```

正常 absent class：

```text
presence_target = false
```

## 12.4 all-ignore image

如果：

```text
valid_pixel_mask.sum() == 0
```

则该 image 的：

```text
semantic BCE/focal
Dice
presence
```

全部不应产生 supervision。

应跳过其 loss contribution，并记录计数。

不要把它解释为“八类都不存在”。

先扫描 Train/Val 中是否实际存在 all-ignore image；只报告数量，不改数据。

---

# 13. Ignore 适配必须有单元测试

至少实现以下测试：

### Test A

只改变 Ignore 区域 prediction：

```text
masked loss 应保持不变（浮点容差内）
```

### Test B

改变 valid 区域 prediction：

```text
masked loss 应发生变化
```

### Test C

absent query：

```text
presence_target == false
semantic mask loss 遵循官方 negative-query behavior
```

### Test D

all-ignore synthetic sample：

```text
no NaN
no Inf
no false negative presence supervision
loss contribution skipped
```

这些测试通过后才允许 formal training。

---

# 14. Data Transform：No Random Augmentation

本轮关闭所有随机数据增强。

禁止：

```text
RandomResize
RandomCrop
RandomHorizontalFlip
RandomVerticalFlip
ColorJitter
bbox jitter
RandomizeInputBbox
random scale
mosaic
mixup
cutmix
copy-paste
```

只保留 deterministic preprocessing。

建议：

## Image

```text
RGB 1024×1024
→ deterministic resize 1008×1008
→ tensor
→ official SAM3 normalization
```

根据源码审阅，normalization 预计：

```text
mean = [0.5, 0.5, 0.5]
std  = [0.5, 0.5, 0.5]
```

但必须以实际官方 config/code 再确认。

## Semantic target

```text
nearest-neighbor resize 1024→1008
```

## valid_pixel_mask

```text
nearest-neighbor resize 1024→1008
```

不能让 Ignore 边界被 bilinear 污染。

---

# 15. 数据 Adapter 验收

正式训练前固定选一张多类别 Train image。

输出：

```text
filename
original GT unique IDs
Ignore pixel count
8 query texts
8 semantic_target positive pixel counts
which queries are absent
```

保存可视化：

```text
image
original official mask
8 binary targets
valid pixel mask
```

必须验证：

> 在 resize 之前，8 个 binary targets + valid mask 能在所有 valid pixels 上 100% 还原官方 GT 1~8。

同时经过 transform/collator 后检查：

```text
8 queries still exist
semantic_targets shape correct
valid masks shape correct
query/image ids correct
absent queries still retained
```

---

# 16. Full Fine-tuning 定义

本轮：

```text
freeze_text_tower = False
freeze_image_tower = NoFreeze
```

所有官方 full-FT recipe 中应保持 trainable 的模块都保持 trainable。

包括但不限于：

```text
vision backbone
text/language tower
fusion encoder
transformer
decoder
semantic/mask head
presence-related trainable components
```

不要使用：

```text
LoRA
adapter tuning
partial freeze
last-N-block tuning
```

但必须理解：

> `requires_grad=True` 不保证 semantic-only forward 的每个参数都有 grad。

不要为了让所有模块都有 grad 而伪造 bbox/instance supervision。

---

# 17. 官方 Semantic Loss：不额外发明新 Loss

使用官方 SAM3：

```text
SemanticSegCriterion
```

及其原生 semantic loss 组成。

根据官方源码解析并在 resolved config 中明确记录实际启用：

```text
semantic BCE / focal
semantic Dice
semantic presence BCE
```

以及：

```text
exact weights
exact reduction
presence-head behavior
negative-query behavior
```

如果官方 criterion 的默认参数/权重来自代码默认而不是某个现成 semantic YAML：

使用官方源码中的真实默认/官方 semantic path 所需设置。

不要：

- 自定义新的 Focal 参数实验；
- 加 class weights；
- 加 Barren weight；
- 加 Vehicle weight；
- 加 boundary loss；
- 加 Tversky；
- 加额外 CE；
- 随意改 Dice weight。

唯一修改仍然只是 Ignore masking。

生成：

```text
code2/baseline_v1/outputs/sam3_full_ft_baseline_v1/loss_contract.json
```

记录最终 loss contract。

---

# 18. Optimizer：以官方 recipe 为 baseline

优先复用官方训练代码已有 optimizer parameter-group 逻辑。

正式 baseline 使用：

```text
Optimizer:
AdamW
```

官方参考 resolved LR：

```text
Transformer / main:
8e-5

Vision:
2.5e-5

Language:
5e-6
```

Vision layer decay：

```text
0.9
```

Weight decay：

```text
0.1
```

bias / LayerNorm：

```text
no weight decay
```

Gradient clip：

```text
max norm = 0.1
```

Scheduler：

```text
official inverse-square-root schedule
```

不要自行替换为 cosine/one-cycle。

如果官方 schedule helper 包含 warmup：

严格使用官方 config/helper 实际 resolved warmup。

如果没有：

不要自行增加。

将完整 resolved optimizer/scheduler 写入：

```text
resolved_training_config.yaml
```

---

# 19. Precision 与工程显存策略

本轮：

```text
BF16 = ON
activation checkpointing = ON
```

这两个是工程/显存策略，不算冻结或参数高效微调。

不要启用：

```text
FP8
quantized training
QLoRA
```

正式训练前确认当前 GPU 支持 BF16。

若不支持：

停止并报告，不要静默换实验协议。

---

# 20. Seed 与可复现性

固定：

```text
seed = 42
```

设置并记录：

```text
Python random
NumPy
PyTorch CPU
PyTorch CUDA
DataLoader seed/generator
```

记录：

```text
cudnn deterministic
cudnn benchmark
TF32
```

实际值。

不要为了绝对 deterministic 破坏官方训练路径；如果某 CUDA op 无法完全确定性，记录即可。

---

# 21. DataLoader

初始建议：

```text
workers = 8
pin_memory = True
persistent_workers = True
```

但可根据服务器 CPU/RAM 做纯工程调整。

这不属于模型实验变量。

不要使用 class-balanced sampler。

只使用普通 shuffle：

```text
Train shuffle = True
Val shuffle = False
```

---

# 22. Batch Probe：先确定物理 Batch

正式训练之前做独立 batch probe。

候选只测试：

```text
physical batch = 2
physical batch = 1
```

顺序：

```text
先 2
若 OOM / 显存余量过低 → 1
```

要让 probe 真实反映 Full-FT + AdamW 显存：

至少在临时模型上执行一次：

```text
forward
loss
backward
optimizer step
zero_grad
```

因为 AdamW state 在第一次 step 后才会真正分配。

Probe 是临时实验。

Probe 完成后：

```text
销毁临时模型
重新从原始 pretrained checkpoint 加载正式模型
```

正式训练绝不能接着 probe 后的权重开始。

记录：

```text
batch
peak VRAM
step time
OOM
free VRAM after step
```

如果 batch=2 成功但显存安全余量非常小（建议至少保留约 2 GiB）：

优先选择 batch=1。

如果 batch=1 仍 OOM：

**停止。**

不要：

- freeze；
- LoRA；
- 降到640；
- 换模型。

这些属于后续实验，不允许污染 baseline。

---

# 23. Effective Batch 固定目标

目标：

```text
effective batch ≈ 4 images
```

若：

```text
physical batch = 2
```

使用：

```text
gradient accumulation = 2
```

若：

```text
physical batch = 1
```

使用：

```text
gradient accumulation = 4
```

不要根据类别做动态 accumulation。

---

# 24. Gradient Census：正式训练前必须做

从原始 pretrained checkpoint 重新加载。

固定 1 batch：

```text
forward
loss
backward
```

不 optimizer step。

按模块统计：

```text
total parameters
requires_grad parameters
grad != None parameters
nonzero-grad parameters
zero-grad parameters
grad=None parameters
```

至少分：

```text
vision
language/text
fusion encoder
transformer
decoder
semantic/mask head
presence head
other
```

生成：

```text
gradient_census.json
GRADIENT_CENSUS.md
```

如果出现大规模本应参与 semantic path 的核心模块完全 `grad=None`：

停止 formal run，先定位原因。

如果只是纯 bbox/detection/unused branch 无梯度：

记录，不要伪造 supervision。

---

# 25. Overfit32：正式训练前必须做

从原始 pretrained checkpoint 重新加载。

固定取：

```text
Train manifest 排序后的前 32 张
```

不要按类别挑选，不做平衡采样。

使用与 formal training 完全一致的：

```text
8 prompts
1008 preprocessing
masked semantic criterion
optimizer
LR groups
BF16
full FT
```

允许对这 32 张做临时训练。

建议：

```text
最多 20 epochs
```

保存：

```text
loss history
train semantic mIoU
per-class train IoU
presence accuracy/related diagnostic
```

通过条件不是要求达到某个人为 90% mIoU，而是：

```text
no NaN/Inf
no persistent OOM
loss 具有明确下降趋势
last-20% loss median < first-20% loss median
至少主要 present classes 的拟合指标有可见改善
```

如果 32 张都完全学不动：

停止正式 5597 training，并报告。

Overfit32 后再次：

```text
丢弃临时权重
重新加载原始 pretrained checkpoint
```

---

# 26. Formal Training：从原始 checkpoint 重新初始化

正式训练前再次确认：

```text
checkpoint SHA
prompt config SHA
split SHA
loss contract SHA
training config SHA
```

打印：

```text
FORMAL BASELINE CONFIG FROZEN
```

然后才启动正式训练。

---

# 27. Epoch / Early Stopping

本轮固定上限：

```text
max_epochs = 40
```

Early stopping：

```text
patience = 8 epochs
```

唯一监控指标：

```text
Fold0 official-style 8-class mIoU
```

建议：

```text
min_delta = 1e-4
```

只有：

```text
val_mIoU > best_mIoU + min_delta
```

才视为新 best / 重置 patience。

如果官方 Trainer 更适合用等价逻辑：

可以实现等价 callback。

---

# 28. Runtime Gate：避免盲目启动极端昂贵 run

在 batch probe / Overfit32 后估算：

```text
train seconds/image
optimizer steps/epoch
estimated train time/epoch
full Fold0 validation time/epoch
estimated minimum runtime for ~9 epochs
```

如果预计：

```text
单 epoch > 4 小时
```

或：

```text
至少 9 epoch 的 projected runtime > 36 小时
```

不要静默烧算力。

停止 formal training，保留已经生成的代码/配置/benchmark，并明确向用户报告预计成本。

如果未触发该 gate：

直接继续 formal training，无需额外询问。

---

# 29. 每个 Epoch 必须完整 Fold0 Validation

每个 epoch 结束：

```text
Fold0 1399
```

全部评估。

Validation 必须：

```python
model.eval()
torch.inference_mode()
```

保持固定 8 prompts：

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

优先复用已验证 zero-shot batched 方法：

```text
one visual pass
+ batched 8 text prompts
```

若 fine-tuned training model API 与 zero-shot helper 不同：

保证 score semantics 与 8-class fusion 明确一致。

---

# 30. Validation Fusion

每张 Fold0 image：

```text
1024 source
→ deterministic 1008 preprocess
→ SAM3
→ 8 class score maps
→ continuous maps restore to 1024
→ pixel-wise argmax
→ internal 0..7
→ +1
→ Official 1..8
```

Background 保持显式 prompt。

不要在 fine-tuning baseline 中改成 complement background。

不要加 class thresholds。

不要加 class weights。

不要 prompt ensemble。

---

# 31. AIC Official-style Evaluator

必须复用/严格对齐此前已验收的 AIC official-style evaluator。

GT：

```text
0 Ignore
1 Background
2 Building
3 Road
4 Water
5 Barren
6 Vegetation
7 Agricultural
8 Vehicle
```

Metric：

```text
valid = GT != 0
```

每类：

```text
IoU = TP / (TP + FP + FN)
```

最终：

```text
mIoU = mean(IoU of class 1..8)
```

同时输出：

```text
Pixel Accuracy
8×8 confusion matrix
```

SAM3 trainer 自己的 COCO/detection metric 不作为 best checkpoint 标准。

---

# 32. 每 Epoch 日志

写入：

```text
train_history.csv
train_history.jsonl
```

至少包含：

```text
epoch
train_total_loss
train_semantic_loss
train_dice_loss
train_presence_loss
learning rates per group
train_time
val_time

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

best_mIoU
patience_counter
peak_VRAM
```

如果 criterion 实际 loss 命名不同：

保留官方真实名称，同时在 README 映射解释。

---

# 33. Checkpoint 策略：控制磁盘

SAM3 很大。

不要每个 epoch 保存完整 checkpoint。

只保留：

## best weights

```text
weights/best.pt
```

用途：

```text
inference/evaluation
```

至少包含：

```text
model state
epoch
mIoU
prompt config/hash
training config/hash
source checkpoint SHA
```

尽量不包含 optimizer state，以节省空间。

## last resume checkpoint

```text
checkpoints/last.pt
```

必须支持 resume，并包含官方 Trainer 所需：

```text
model
optimizer
loss state（若有）
epoch/global step
scheduler state（若框架需要）
AMP scaler state（若存在）
```

如果框架 checkpoint 结构不同：

使用官方 Trainer 的真实 resume contract。

不要长期保留：

```text
epoch_01.pt
epoch_02.pt
...
```

---

# 34. Checkpoint 前必须检查磁盘

正式训练前估算：

```text
pretrained model size
best weight-only size
last full-resume checkpoint size
optimizer state size
logs/predictions
remaining disk
```

执行：

```bash
df -h /root/autodl-tmp
du -sh /root/autodl-tmp/aic/code2/*
```

如果无法安全保存：

```text
best + last + 必要结果
```

则在 formal training 前停止并报告。

不要让数据盘被 checkpoint 打满。

---

# 35. Resume

如果正式训练因：

```text
SSH断开
进程终止
服务器中断
```

重新启动时：

只允许从：

```text
checkpoints/last.pt
```

resume。

Resume 前核对：

```text
model source SHA
split SHA
prompt SHA
loss contract SHA
training config SHA
```

不一致：

禁止 resume 混跑。

---

# 36. 最终 Best Checkpoint 复算

训练结束/early stop 后：

重新加载：

```text
weights/best.pt
```

独立运行一次完整 Fold0 1399。

这次正式保存：

```text
predictions/
```

每张：

```text
1024×1024
single-channel
uint8
Official IDs 1..8
```

并重新生成：

```text
official_summary.json
per_class_iou.csv
confusion_matrix.csv
confusion_matrix.png
per_image_metrics.csv
```

独立复算结果必须与训练过程中 best epoch 指标在合理数值容差内一致。

若明显不一致：

停止最终结论，排查。

---

# 37. 可视化

最终 Best checkpoint 固定选择：

```text
32 张 Fold0
```

使用与 zero-shot v1 相同的固定抽样规则，若可以直接复用相同 32 个 filename 则优先复用。

每张：

```text
Original
GT
Prediction
Overlay
```

不要人工挑最好/最差样本。

---

# 38. 与 Zero-shot 和 YOLO Baseline 对照

从服务器真实 artifact 读取：

## SAM3 zero-shot

```text
/root/autodl-tmp/aic/code2/zero/outputs/sam3_zero_v1_batched/
```

当前已知参考：

```text
mIoU ≈ 0.415286
```

但最终报告从真实 artifact 读取，不手抄。

## YOLO26l-sem fine-tuned baseline

从：

```text
/root/autodl-tmp/aic/code/
```

读取真实 best metrics。

生成：

```text
Class
SAM3 Zero-shot
SAM3 Full-FT v1
YOLO26l-sem Fine-tuned
```

逐类：

```text
Background
Building
Road
Water
Barren
Vegetation
Agricultural
Vehicle
mIoU
Pixel Accuracy
```

报告中必须说明：

> SAM3 zero-shot 与 fine-tuned 是同一 SAM3 路线的 adaptation 增益比较；YOLO 是另一个已 fine-tuned closed-set baseline，不代表完全公平的架构对照。

---

# 39. 输出目录

所有本轮结果：

```text
/root/autodl-tmp/aic/code2/baseline_v1/outputs/sam3_full_ft_baseline_v1/
```

建议：

```text
sam3_full_ft_baseline_v1/
├── README.md
├── resolved_training_config.yaml
├── prompt_config.yaml
├── loss_contract.json
├── source_provenance.json
├── environment.txt
├── pip_freeze.txt
├── split_manifest.json
├── config_hashes.json
│
├── preflight/
│   ├── data_adapter_report.md
│   ├── loss_mask_tests.txt
│   ├── batch_probe.json
│   ├── gradient_census.json
│   ├── GRADIENT_CENSUS.md
│   └── overfit32/
│
├── logs/
│   ├── train.log
│   ├── train_history.csv
│   └── train_history.jsonl
│
├── weights/
│   └── best.pt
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
    └── baseline_comparison.csv
```

---

# 40. 环境处理

开始时先检查当前 GPU/Python。

如果已有 zero-shot 使用过的可用 Python 环境仍存在：

优先复用同一 interpreter / compatible environment。

如果不存在：

可以在：

```text
/root/autodl-tmp/aic/code2/baseline_v1/.venv_sam3
```

创建独立环境。若需要新建 Hugging Face / pip / torch 等缓存，也必须放在：

```text
/root/autodl-tmp/aic/code2/baseline_v1/.cache/
```

不要在 `code2/baseline_v1/` 之外创建本轮实验的新环境、缓存、代码或输出。

依赖依据：

```text
/root/autodl-tmp/aic/code2/models/sam3-main
```

官方 requirements/pyproject，以及 zero-shot provenance。

不要无意义重新安装 CUDA。

如果当前 PyTorch 已与 CUDA/GPU 正确匹配：

优先复用。

允许从 PyPI 安装必要依赖。

禁止下载其他模型/数据。

---

# 41. GPU Gate

正式训练必须有可见 CUDA GPU。

至少检查：

```text
nvidia-smi
torch.cuda.is_available()
torch.cuda.get_device_name()
total VRAM
BF16 support
```

如果没有 GPU：

不要 CPU 训练。

完成代码/config/preflight 静态部分后停止，并报告：

```text
GPU NOT AVAILABLE
```

如果 GPU 可用：

继续执行本 Prompt 的全部训练流程。

---

# 42. 训练过程异常处理

出现：

```text
NaN/Inf loss
all semantic gradients missing
batch1 OOM
loss-mask unit test failure
data adapter mismatch
Fold0 count != 1399
Train count != 5597
prediction ID outside 1..8
checkpoint hash mismatch
```

任何一项：

停止 formal run。

不要通过：

- freeze；
- LoRA；
- 降分辨率；
- 改 prompt；
- class weight；
- random augmentation；
- 换 checkpoint

来“救”第一版 baseline。

保存日志并报告根因。

---

# 43. 最终 README 必须明确实验定义

`README.md` 顶部写：

```text
Experiment: SAM3 Full Fine-tuning Baseline v1

Pretrained source: Justin331/sam3
Training: Full fine-tuning
Train: Fold1-4 = 5597
Validation: Fold0 = 1399
Input: deterministic 1024→1008
Prompts: fixed 8
Freeze: none
LoRA: none
Random augmentation: none
Class weighting: none
Special sampling: none
Extra custom task loss: none
Ignore adaptation: valid-pixel masking only
Test1: not run
Best criterion: Fold0 AIC 8-class mIoU
```

---

# 44. 最终向用户汇报

完成后终端只给高密度总结，不要贴完整日志。

格式：

```text
SAM3 Full Fine-tuning Baseline v1

Preflight
---------
Data adapter: PASS/FAIL
Ignore-mask tests: PASS/FAIL
Batch selected:
Gradient accumulation:
Effective batch:
Gradient census: PASS/FAIL
Overfit32: PASS/FAIL

Environment
-----------
GPU:
VRAM:
Python:
PyTorch:
CUDA:
BF16:
Peak training VRAM:

Training
--------
Epochs completed:
Best epoch:
Early stopped: YES/NO
Total training time:
Mean epoch time:
Best checkpoint:
Last checkpoint:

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

Comparison
----------
SAM3 zero-shot mIoU:
SAM3 full-FT v1 mIoU:
Delta:
YOLO26l-sem fine-tuned mIoU:

Safety
------
Random augmentation used: NO
LoRA used: NO
Frozen modules by experiment design: NO
Class weighting used: NO
Special sampling used: NO
Extra custom task loss used: NO
Test1 used: NO
Other SAM3 weights used: NO
```

同时给出：

```text
Result directory:
/root/autodl-tmp/aic/code2/baseline_v1/outputs/sam3_full_ft_baseline_v1

Best checkpoint:
...

README:
...
```

---

# 45. 最后再次强调本轮唯一实验变量

相对于 SAM3 zero-shot v1：

```text
保持：
- 同一个 pretrained SAM3
- 同样 8 prompts
- 同样 1008 model path / 1024 evaluation
- 同样 Fold0
- 同样 8-class fusion
- 同样 AIC evaluator

新增：
- 使用 Fold1-4 的 AIC supervision 进行 Full Fine-tuning
```

第一版不要顺手加入其他优化。

这就是本实验的意义。

执行前再确认一次工作空间边界：

```text
/root/autodl-tmp/aic/code2/baseline_v1/
```

**本轮所有新建内容都只能写入该目录；`code2/models`、`code2/zero`、`code/`、数据与 split 只允许读取。**

现在开始执行。
