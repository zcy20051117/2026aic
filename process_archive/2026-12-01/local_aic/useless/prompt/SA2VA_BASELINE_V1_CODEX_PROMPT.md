# Codex Prompt — Sa2VA-Qwen3-VL-4B-SAM3 Baseline V1

你现在需要在一台 AutoDL Linux 服务器上，为“无人机低空航拍图像语义分割”比赛实现并训练：

**Sa2VA-Qwen3-VL-4B-SAM3 Baseline V1**

本阶段的核心目标不是追求排行榜最高分，而是验证：

> **Qwen3-VL 的图像+语言语义理解能力 + SAM3 的像素级 grounding 能力，在只使用赛事官方训练集、固定 Prompt 和参数高效微调的条件下，能否适应 UAV 语义分割任务。**

因此，本阶段必须保持方案简单、干净、可解释，不加入额外上分技巧。

---

## 1. 当前服务器项目结构

项目根目录：

```text
/root/autodl-tmp/aic
```

当前主要目录：

```text
/root/autodl-tmp/aic/
├── backups/
├── code/
├── code2/
├── splits/
├── test_1/
└── train/
```

目录用途：

- `train/`：官方训练集
- `test_1/`：官方测试集 1
- `splits/`：已经冻结的 5-fold 划分结果
- `code/`：已经成功训练 YOLO 的代码，仅允许只读参考
- `code2/`：本次 Sa2VA 实验唯一允许工作的代码目录
- `backups/`：只读，不要修改

---

## 2. 写权限约束

在 `/root/autodl-tmp/aic/` 下：

### 允许新增、修改

仅允许：

```text
/root/autodl-tmp/aic/code2/
```

建议创建：

```text
/root/autodl-tmp/aic/code2/sa2va_qwen3vl4b_sam3_v1/
```

### 严禁修改

```text
/root/autodl-tmp/aic/train
/root/autodl-tmp/aic/test_1
/root/autodl-tmp/aic/splits
/root/autodl-tmp/aic/code
/root/autodl-tmp/aic/backups
```

这些目录只能只读访问。

不要：

- 修改原图
- 修改 mask
- 修改 split
- 删除文件
- 移动文件
- 重命名文件
- resize 后覆盖原图
- 在 train/test_1 中生成派生标签
- 修改 code 中已有 YOLO 代码

---

## 3. 存储策略：注意 AutoDL 盘的用途

当前：

```text
系统盘 /root/
约 30GB

高速数据盘 /root/autodl-tmp/
当前约 50GB，可扩容
适合训练时高频 I/O

大文件存储 /root/autodl-fs/
约 200GB
适合归档/备份，不适合作为训练高频 I/O 位置
```

因此：

### 活跃训练相关文件

以下内容优先放在：

```text
/root/autodl-tmp/aic/code2/sa2va_qwen3vl4b_sam3_v1/
```

包括：

- Sa2VA 源码
- Hugging Face cache
- 模型运行时需要高频读取的权重
- 训练日志
- 当前实验 checkpoint
- optimizer/scheduler resume 状态
- 预测结果
- 可视化结果

### `/root/autodl-fs` 的用途

只用于：

- 训练结束后的归档
- 大 checkpoint 备份
- 不需要高频随机访问的文件

不要默认把 HF cache、活跃 checkpoint、训练权重放到 `/root/autodl-fs`。

如果 `/root/autodl-tmp` 空间不足：

先报告实际占用和预计需求。

不要擅自搬到 `/root/autodl-fs` 作为高频训练盘。

---

## 4. 当前环境和数据已经验证，不要重复做完整 Audit

当前服务器已经成功完成 YOLO 训练。

因此：

- GPU
- CUDA
- PyTorch
- 数据读取
- 训练集完整性
- split 完整性
- 基本训练环境

已经被实际训练验证。

不要再次执行耗时的：

- 全数据完整性扫描
- 6996 张 mask 重新 audit
- Train/Test1 RGB 分布分析
- 重做 5-fold
- 重装 CUDA
- 重装 PyTorch
- 大规模系统环境排查

### 只需要做 Sa2VA 特有检查

进入服务器后，只检查：

- 当前 Python
- 当前 PyTorch/CUDA
- `torch.cuda.is_available()`
- BF16 是否可用
- Transformers 版本
- FlashAttention2 是否可用
- Sa2VA 当前依赖
- Qwen3-VL/SAM3 特有依赖

如果现有环境无法满足 Sa2VA：

优先建立 Sa2VA 独立环境。

不要破坏当前已经能训练 YOLO 的环境。

---

## 5. 固定数据划分

只读使用：

```text
/root/autodl-tmp/aic/splits/
```

找到现有冻结 split v1：

```text
fold_assignment.csv
train.txt
val.txt
split_config.json
SPLIT_REPORT.md
```

固定：

```text
Train = Fold 1~4 = 5597 images
Validation = Fold 0 = 1399 images
```

绝对不要重新 random split。

不要重新生成 split。

不要修改 split。

所有 Sa2VA 实验与已有 YOLO 实验使用同一个 Fold0。

---

## 6. Test1 本阶段完全禁止使用

```text
/root/autodl-tmp/aic/test_1
```

本阶段：

- 不训练
- 不验证
- 不做 pseudo label
- 不用来选 threshold
- 不用来选 checkpoint
- 不根据 Test1 调 Prompt
- 不根据 Test1 调参数

本阶段唯一模型选择标准：

```text
Fold0 Validation mIoU
```

---

## 7. 官方模型和代码

目标模型：

```text
Sa2VA-Qwen3-VL-4B-SAM3
```

优先使用：

```text
ByteDance/Sa2VA-Qwen3-VL-4B-SAM3
```

官方代码：

```text
https://github.com/bytedance/Sa2VA
```

优先基于官方最新实际代码工作。

重点检查：

```text
projects/sa2va/configs/sa2va_qwenvl3/
```

特别是：

```text
sa2va_qwen3_4b_sam3.py
```

不要基于旧版 SAM2 配置自己重写整套训练器。

---

## 8. 先阅读官方训练路径，再改代码

重点确认官方代码中的：

```text
Qwen3-VL
[SEG] token
text_hidden_fcs
SAM3 grounding encoder
SAM3 mask decoder
mask loss
Dice loss
LoRA
freeze_llm
freeze_visual_encoder
gradient checkpointing
FlashAttention2
```

重点查看：

```text
projects/sa2va/models/sa2va.py
projects/sa2va/models/mllm/qwen3vl.py
projects/sa2va/configs/sa2va_qwenvl3/sa2va_qwen3_4b_sam3.py
projects/sa2va/datasets/
projects/sa2va/docs/finetune.md
```

所有修改尽量基于官方代码做最小适配。

---

## 9. 禁止使用任何额外训练数据

比赛只允许使用官方赛事训练数据进行监督训练。

Sa2VA 官方配置可能引用：

- RefCOCO
- RefCOCO+
- RefCOCOg
- SA-V
- LLaVA
- GCG
- 其他 referring/video 数据

本实验全部禁止加载。

不要下载这些训练数据。

本次唯一允许用于监督微调的数据：

```text
/root/autodl-tmp/aic/train
```

公开预训练 checkpoint 可以使用。

---

## 10. 类别定义

官方标签：

```text
0 = Ignore
1 = Background
2 = Building
3 = Road
4 = Water
5 = Barren
6 = Vegetation
7 = Agricultural
8 = Vehicle
```

其中：

### Prompt Target

仅 7 个 foreground 类作为 Prompt target：

```text
2 Building
3 Road
4 Water
5 Barren
6 Vegetation
7 Agricultural
8 Vehicle
```

### Background

```text
1 Background
```

**Background 不作为独立 Prompt target。**

但 Background 必须正常参与训练和官方 mIoU。

### Ignore

```text
0 Ignore
```

Ignore：

- 不作为 Prompt target
- 不作为模型预测类别
- 不参与 mask loss
- 不作为 foreground negative
- 不参与官方 mIoU

---

## 11. Background 的正确处理

非常重要：

> **Background 不作为 Prompt target ≠ Background 不参与训练。**

例如当前 target 是 Building：

```text
GT == 2 Building
→ binary target = 1

GT == 1 Background
→ binary target = 0

GT == 3~8 其他有效类别
→ binary target = 0

GT == 0 Ignore
→ invalid，不参与 loss
```

因此 Background 会作为所有 foreground Prompt 的有效 negative 像素参与训练。

推理阶段：

7 个 foreground Prompt 都完成后：

如果某个像素所有 foreground score 都低于统一 threshold：

```text
prediction = Background = ID 1
```

所以 Background 是：

```text
有效语义类别
+
foreground residual class
```

---

## 12. Ignore 的正确处理

Ignore 是赛事“不参与评分”的区域，不是需要模型学会识别的语义类别。

训练：

```text
valid_mask = semantic_gt != 0
```

对于 GT==0：

- 不参与 BCE / Sigmoid CE
- 不参与 Dice
- 不参与 point sampling
- 不作为 positive
- 不作为 negative

Validation：

```text
GT == 0
```

直接从 confusion matrix 排除。

Test 推理：

模型**不预测 Ignore=0**。

最终 prediction 只需要输出：

```text
1~8
```

如果测试 GT 某个位置真实为 Ignore=0：

模型即使预测成：

```text
Background / Building / Road / ...
```

也无所谓，因为官方评测在 GT==0 的位置应完全忽略该像素。

不要设计 Ignore prompt。

不要训练模型主动预测 Ignore。

---

## 13. 第一阶段 Prompt V1

本阶段使用固定、稍详细的 Prompt，但不要做 Prompt ensemble、随机 paraphrase 或复杂 prompt engineering。

统一写入：

```text
prompts_v1.json
```

训练和 Validation 必须读取同一份 Prompt 文件。

### Building

```text
This is an aerial image, typically captured from a UAV. Segment all building regions across the entire image, including small residential buildings, large building roofs, and buildings viewed from top-down or oblique angles. Include all disconnected building regions. Do not include roads, bare ground, water, or vegetation. If no building is present, indicate that no target is present and do not produce a segmentation mask.
```

### Road

```text
This is an aerial image, typically captured from a UAV. Segment all visible road surfaces across the entire image, including wide roads and narrow road corridors. Preserve thin and elongated road regions. Do not include building roofs, bare ground, water, or vegetation. If no road is present, indicate that no target is present and do not produce a segmentation mask.
```

### Water

```text
This is an aerial image, typically captured from a UAV. Segment all visible water regions across the entire image, including ponds, rivers, canals, and other continuous water surfaces. Include both large water bodies and narrow waterways. Do not confuse dark shadows, roads, or vegetation with water. If no water region is present, indicate that no target is present and do not produce a segmentation mask.
```

### Barren

```text
This is an aerial image, typically captured from a UAV. Segment all barren or exposed bare-ground regions across the entire image, including visible soil and sparsely covered uncultivated ground. Do not include cultivated agricultural land, roads, buildings, water, or densely vegetated regions. If no barren land is present, indicate that no target is present and do not produce a segmentation mask.
```

### Vegetation

```text
This is an aerial image, typically captured from a UAV. Segment all vegetation regions across the entire image, including trees, forest canopy, shrubs, and other continuous natural vegetation. Include vegetation seen from top-down or oblique views. Do not include cultivated agricultural land, buildings, roads, water, or bare ground. If no vegetation is present, indicate that no target is present and do not produce a segmentation mask.
```

### Agricultural

```text
This is an aerial image, typically captured from a UAV. Segment all agricultural land across the entire image, including cultivated fields and farmland showing field parcels, crop patterns, or cultivation structure. Agricultural regions may appear green or brown. Do not include natural forest or tree canopy, uncultivated barren land, roads, buildings, or water. If no agricultural land is present, indicate that no target is present and do not produce a segmentation mask.
```

### Vehicle

```text
This is an aerial image, typically captured from a UAV. Segment all visible ground vehicles across the entire image, including very small vehicles viewed from above or at oblique angles. Pay particular attention to small vehicles on roads and parking-like surfaces. Include every disconnected vehicle region. Do not confuse road markings, shadows, building details, or other small objects with vehicles. If no vehicle is present, indicate that no target is present and do not produce a segmentation mask.
```

不要在 V1 继续扩展类别 ontology。

---

## 14. 第一阶段训练策略

目标是测试大模型预训练能力，而不是重训 5B 模型。

优先沿用官方 Qwen3-VL-4B + SAM3 recipe。

目标状态：

```text
Qwen3-VL language base:
Frozen

Qwen language LoRA:
Trainable

Qwen3-VL vision encoder:
Frozen

SAM3 main grounding/image encoder:
Frozen

SAM3 mask decoder:
Trainable

text_hidden_fcs / [SEG] bridge:
Trainable
```

不要：

- 全参数微调 Qwen
- 全解冻 Vision Encoder
- 全解冻 SAM3
- 添加新 FPN
- 添加 ASPP
- 添加自定义 attention
- 添加新 decoder

如果官方 config 实际行为与上面不同：

优先遵循官方实际实现，并报告差异。

---

## 15. LoRA

Baseline V1 优先沿用官方：

```text
r = 128
lora_alpha = 256
lora_dropout = 0.05
bias = none
```

如果官方 `target_modules=None` 会自动选官方定义的 Linear modules：

沿用官方实现。

不要一开始主动改成 r=16。

当前 GPU 显存约 32GB。

先实测。

只有真实 OOM 时：

```text
128 → 64
```

再测试。

不要第一版加入：

- QLoRA
- DoRA
- RS-LoRA
- Vision LoRA

---

## 16. 精度和显存

优先：

```text
BF16
```

模型加载显式使用：

```text
torch_dtype=torch.bfloat16
```

不要使用：

```text
torch_dtype="auto"
```

如果官方代码已经支持：

```text
FlashAttention2
Gradient Checkpointing
```

沿用。

这些属于模型原生工程配置，不算额外“注意力机制上分”。

初始：

```text
batch_size = 1
gradient_accumulation = 8
effective_batch = 8
```

不要擅自因为显存富余就改变 baseline 配置。

---

## 17. 数据 Adapter：直接读取 semantic PNG

官方 Sa2VA fine-tune 数据可能使用 polygon referring segmentation annotation。

本比赛已经有：

```text
1024×1024 单通道 semantic PNG
```

不要：

```text
PNG → contour → polygon → rasterize
```

这会损失：

- 细 Road
- 小 Vehicle
- 复杂 Water 边界

实现：

```text
AICSemanticRefSegDataset
```

直接读取：

```text
image
semantic mask PNG
```

运行时动态生成：

```text
binary_target_mask
valid_mask
prompt
```

不要在磁盘生成新 binary mask 文件。

---

## 18. Positive Prompt 样本

假设当前类别为 Vehicle：

```text
GT == 8
→ foreground = 1

GT == 1~7 且 !=8
→ foreground = 0

GT == 0
→ invalid
```

如果当前图真实存在 Vehicle：

模型应该：

```text
输出 [SEG]
+
产生 Vehicle mask
```

---

## 19. Negative / Absent-class 样本

由于真实 Validation/Test 时不知道一张图中有哪些类别：

模型必须学会：

```text
目标类别不存在时，不产生 foreground mask
```

这属于任务适配本身，不算 hard-negative mining。

如果当前图不存在 Water，但 Prompt 为 Water：

模型正确目标应是：

```text
No water region is present.
```

并且：

```text
不要输出有效 [SEG] mask
```

优先使用 Sa2VA 官方已有的语言/segmentation conversation 机制实现。

不要强行把 absent class 变成一个全零 SAM3 mask，除非官方训练路径本身明确采用这种方式。

---

## 20. 第一阶段 Prompt 采样

每个 epoch 每张训练图仍然只产生一个 query。

不要把 5597 张直接展开成 5597×7。

使用 deterministic schedule。

建议：

```text
约 75% positive query
约 25% absent-class query
```

必须：

- seed=42
- 可复现
- 根据 filename + epoch 确定
- 每 epoch 记录 7 类 positive query 数量
- 每 epoch 记录 7 类 negative query 数量

这不是 class-balanced sampling。

不要人为对 Barren/Vehicle 额外加权。

---

## 21. 不做数据增强

Baseline V1：

```text
NO augmentation
```

明确关闭：

- horizontal flip
- vertical flip
- random rotate
- random crop
- color jitter
- brightness augmentation
- contrast augmentation
- scale jitter
- blur
- noise
- mosaic
- mixup
- copy-paste
- CutMix
- 其他随机增强

模型自身必须执行的：

```text
Qwen/SAM3 resize
normalization
tokenization
```

属于必要 preprocessing，可以保留。

---

## 22. 不添加任何额外上分技巧

本阶段禁止：

- 新 attention module
- 对抗训练
- FPN
- ASPP
- TTA
- multi-scale inference
- pseudo label
- class-specific threshold
- prompt ensemble
- prompt paraphrasing
- EMA
- hard-negative mining
- class reweighting
- oversampling
- loss redesign
- Focal
- Tversky
- Lovasz
- Boundary loss

---

## 23. Loss

优先沿用官方 Qwen3-VL-4B + SAM3 配置。

预计：

```text
Sigmoid CrossEntropy mask loss
weight = 2.0

Dice loss
weight = 0.5
```

如果官方实际代码不同：

以当前官方代码为准。

唯一允许对 loss 路径做的必要修改：

```text
正确排除 GT==0 Ignore
```

---

## 24. Ignore valid-mask 支持

必须让 Dataset 返回：

```text
binary_target_mask
valid_mask = semantic_gt != 0
```

确保：

```text
GT==0
```

不参与：

- point sampling
- CE/BCE
- Dice

如果官方 Sa2VA loss 当前没有 valid-mask：

做最小修改。

同时写测试验证：

```text
改变 Ignore 区域 target 值
不应该改变最终 mask loss
```

---

## 25. 检查 segmentation loss 是否真的生效

正式训练前必须用一个有 GT mask 的 batch 验证：

```text
loss_mask > 0
loss_dice > 0
```

执行 backward 后确认：

```text
LoRA:
gradient != 0

text_hidden_fcs:
gradient != 0

SAM3 mask decoder:
gradient != 0
```

同时确认：

```text
Frozen Qwen base:
无 gradient

Frozen Vision Encoder:
无 gradient

Frozen SAM3 encoder:
无 gradient
```

重点搜索官方：

```text
seg_valid
loss_mask
loss_dice
pred_masks
gt_masks
text_hidden_fcs
```

如果发现 segmentation loss 被错误缩放为 0：

不要继续训练。

进行最小修复。

记录到：

```text
PATCH_NOTES.md
```

---

## 26. Optimizer

优先沿官方 recipe：

```text
AdamW
lr = 4e-5
betas = (0.9, 0.999)
weight_decay = 0.05
gradient_clip = 1.0

warmup_ratio = 0.05

linear warmup
+
cosine decay
```

第一版不做 LR sweep。

---

## 27. Epoch 和 Early Stopping

设置：

```text
max_epochs = 8
```

每一个 epoch 完成后：

```text
必须完整跑一次 Fold0 Validation
```

Early stopping：

```text
monitor = Fold0 official 8-class mIoU
mode = max

patience = 2
min_delta = 0.001
```

即：

连续 2 个完整 epoch，没有比历史 best mIoU 至少提高 0.001：

停止训练。

---

## 28. 每 Epoch 必须跑完整 Fold0

Fold0：

```text
1399 images
```

每一个 epoch 后：

对全部 1399 张执行完整 Validation。

不能只抽样。

不能使用 GT class presence 跳过 Prompt。

对每张 Validation image：

必须运行全部 7 个 foreground Prompt：

```text
Building
Road
Water
Barren
Vegetation
Agricultural
Vehicle
```

这是为了模拟真实测试场景。

---

## 29. Validation 中不能利用 GT Presence

例如某张 GT 中不存在 Vehicle：

Validation 时仍必须运行：

```text
Vehicle Prompt
```

不能因为知道 GT 没 Vehicle 而跳过。

否则属于 Validation 信息泄漏。

---

## 30. Semantic Fusion

对于每张 Validation image：

得到 7 个 foreground 类的连续 mask score / logits。

优先获取：

```text
raw mask logits
```

而不是只用 boolean mask。

最终得到：

```text
Building score map
Road score map
Water score map
Barren score map
Vegetation score map
Agricultural score map
Vehicle score map
```

统一 foreground threshold：

```text
0.5
```

不要 class-specific threshold。

每个像素：

如果所有 foreground score < 0.5：

```text
prediction = Background = 1
```

否则：

```text
prediction = foreground score 最大的类别
```

输出：

```text
1~8
```

**永远不主动预测 Ignore=0。**

---

## 31. Ignore 在 Validation/Test 中的处理

Validation：

```text
valid_eval = GT != 0
```

GT==0 的像素全部从 confusion matrix 排除。

因此即使模型在这些位置预测成 1~8 任意类别：

不计入 mIoU。

Test：

因为看不到 GT Ignore 区域，所以正常让模型输出 1~8。

不要设计 Ignore detector。

---

## 32. 官方 Metric

实现独立：

```text
competition_metric.py
```

不要只依赖 Sa2VA 内置指标。

评分类：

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

排除：

```text
GT==0
```

建立：

```text
8×8 confusion matrix
```

每 epoch 输出：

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
```

并检查：

```text
confusion matrix 总有效像素数
==
Fold0 所有 GT 中 GT!=0 的像素数
```

---

## 33. Prompt-specific Diagnostic

除了正式 mIoU，同时记录：

```text
7 类 Prompt binary IoU
```

以及：

```text
absent-class hallucination rate
```

定义：

某类 GT 完全不存在，但模型对该 Prompt 输出了非空 foreground mask：记为 hallucination。

分别记录：

```text
Building
Road
Water
Barren
Vegetation
Agricultural
Vehicle
```

Baseline V1 只记录，不据此调 threshold。

---

## 34. Zero-shot Gate

正式微调之前：

从 Fold0 用 seed=42 固定选择 32 张 Validation 图片。

不根据 GT 挑“容易样本”。

原始 pretrained 模型运行全部 7 Prompt。

保存：

```text
zero_shot/
├── predictions/
├── overlays/
├── metrics.json
└── report.md
```

记录：

- mIoU
- 8 类 IoU
- 7 类 binary IoU
- hallucination rate
- 单图/单 Prompt 推理耗时
- peak VRAM

不要根据 Zero-shot 结果修改 Prompt V1。

---

## 35. Dataset Sanity Gate

从 Train 固定抽取至少 16 张。

可视化：

```text
image
semantic GT
selected class
binary target
valid mask / Ignore mask
```

确认：

- class ID 映射正确
- Background 是有效 negative
- Ignore 完全被排除
- Prompt 与 target class 对应
- 没有 resize/mask 对齐问题

---

## 36. Tiny-overfit Gate

正式训练前：

固定选择 32~64 张 Train。

尽量覆盖：

```text
Building
Road
Water
Barren
Vegetation
Agricultural
Vehicle
```

使用与正式训练相同：

- Prompt
- Dataset Adapter
- LoRA
- SAM3 decoder
- loss
- BF16
- optimizer

必须确认：

```text
loss_mask > 0
loss_dice > 0
total loss 下降
train binary IoU 明显上升
LoRA gradient 非零
text_hidden_fcs gradient 非零
SAM3 mask decoder gradient 非零
Frozen modules 无 gradient
无 NaN/Inf
```

如果 Tiny-overfit 无法明显学习：

**禁止自动进入 5597 张正式训练。**

先定位问题并报告。

---

## 37. Full Baseline V1

只有 Tiny-overfit PASS：

才启动：

```text
Train = 5597
Val = 1399
max_epochs = 8
```

每个 epoch：

```text
Train
→ full Fold0 Validation
→ 输出 mIoU/per-class IoU
→ 保存 best/last
→ early stopping
```

---

## 38. 每 Epoch 输出格式

终端至少打印：

```text
Epoch X / 8

Train:
total_loss
llm_loss
mask_loss
dice_loss
learning_rate

Validation:
Background IoU
Building IoU
Road IoU
Water IoU
Barren IoU
Vegetation IoU
Agricultural IoU
Vehicle IoU
mIoU

Diagnostics:
7 class binary IoU
7 class hallucination rate

Run:
best_mIoU
best_epoch
epoch_time
validation_time
peak_GPU_memory
early_stop_counter
```

---

## 39. Checkpoint

必须至少保存：

```text
best
last
```

不要每 epoch 保存完整 5B base model。

优先只保存：

```text
LoRA adapter
text_hidden_fcs
SAM3 trainable mask decoder
必要的 trainable parameters
optimizer/scheduler resume state
config
metadata
```

保证能够从：

```text
公开 base checkpoint
+
best/last trainable checkpoint
```

恢复完整模型。

---

## 40. Resume

必须支持：

```text
resume
```

能够恢复：

- epoch
- optimizer
- scheduler
- LoRA
- mask decoder
- best mIoU
- best epoch
- early stopping counter

服务器中断后不能强制从 epoch 0 开始。

---

## 41. 与 YOLO 项目规范保持一致

只读查看：

```text
/root/autodl-tmp/aic/code/
```

里面已经成功训练过 YOLO。

不要修改。

除模型结构本身不同外，尽量参考它已有的：

- 实验目录组织
- seed
- split 使用
- best/last
- resume
- metrics.csv/jsonl
- README
- 环境记录
- mIoU/per-class IoU
- checkpoint 规范
- 终端 summary
- SHA256
- 日志格式

如果 YOLO 特有设置与 Sa2VA 不适用：

不要硬套。

---

## 42. 输出目录

所有 Sa2VA 项目文件都放：

```text
/root/autodl-tmp/aic/code2/sa2va_qwen3vl4b_sam3_v1/
```

建议结构：

```text
sa2va_qwen3vl4b_sam3_v1/
├── Sa2VA/
├── configs/
├── prompts/
│   └── prompts_v1.json
├── scripts/
├── metrics/
├── zero_shot/
├── sanity_check/
├── tiny_overfit/
├── checkpoints/
├── runs/
├── reports/
├── PATCH_NOTES.md
├── README.md
└── run_config.json
```

可以根据官方框架适当调整，但不能写到其他项目目录。

---

## 43. 日志和复现信息

至少生成：

```text
train.log
metrics.csv
metrics.jsonl
run_config.json
prompts_v1.json
environment_report.json
PATCH_NOTES.md
README.md
```

记录：

- GPU
- VRAM
- Python
- PyTorch
- CUDA
- Transformers
- Sa2VA Git commit
- HF model revision
- split SHA
- Prompt version
- LoRA config
- trainable parameter count
- total parameter count
- trainable %
- best checkpoint SHA
- last checkpoint SHA

---

## 44. 不要重复做已经完成的数据 Audit

本项目的数据完整性、类别分布、Train/Test1 统计、5-fold 划分已经完成。

不要重复扫描 6996 张做 Dataset Audit。

只做当前 Dataset Adapter 必须的少量 sanity check。

---

## 45. 不要因为出错擅自换模型

如果出现：

- OOM
- dtype mismatch
- FlashAttention 问题
- HF remote code mismatch
- SAM3 weight mismatch
- Qwen3-VL dependency conflict
- shape mismatch
- 1008/1024 对齐错误
- mask loss=0
- NaN
- gradient 不通

不要擅自：

- 换 SAM2
- 换 Qwen
- 换 Sa2VA 版本
- 改成其他模型
- 把图片缩到 448
- 全模型量化 4-bit
- 大范围 downgrade

先定位根因。

采用最小修复。

记录：

```text
PATCH_NOTES.md
```

---

## 46. Baseline V1 明确禁止的内容

不要加入：

```text
数据增强
视觉注意力改造
对抗训练
FPN
ASPP
TTA
multi-scale
pseudo label
EMA
prompt ensemble
随机 prompt 改写
class-specific thresholds
class-balanced sampler
oversampling
hard-negative mining
Focal Loss
Tversky Loss
Lovasz Loss
Boundary Loss
Vision LoRA
Vision unfreeze
SAM3 encoder unfreeze
Test1 tuning
```

---

## 47. 最终 Summary

无论：

- 正常完成
- early stop
- 异常停止

最终都输出：

1. 实际 Sa2VA 工作目录
2. 实际数据路径
3. Train / Val 数量
4. Sa2VA Git commit
5. HF model revision
6. GPU / peak VRAM
7. Trainable parameters / total parameters / %
8. Qwen 哪些部分 frozen
9. LoRA 实际 target modules
10. SAM3 哪些部分 trainable
11. Ignore 具体如何排除
12. Background 具体如何训练/推理
13. Positive/Negative Prompt sampling 实际比例
14. Zero-shot mIoU
15. Tiny-overfit 是否 PASS
16. 每 epoch Validation mIoU
17. best epoch
18. best mIoU
19. best 8 类 IoU
20. 7 类 hallucination rate
21. 是否 early stop
22. 完整训练时间
23. 每次 Fold0 Validation 时间
24. best checkpoint 路径
25. last checkpoint 路径
26. 是否修改官方源码
27. 所有修改的文件和原因
28. train/test_1/splits/code/backups 是否保持未修改

---

## 48. 最终执行顺序

严格按：

```text
进入服务器
↓
只检查 Sa2VA 特有环境
↓
阅读官方 Qwen3-VL-4B + SAM3 训练代码
↓
在 code2 创建独立 Sa2VA V1 项目
↓
准备 pretrained model / cache
↓
Zero-shot Gate
↓
实现 AIC semantic PNG Dataset Adapter
↓
实现 Background / Ignore 正确监督逻辑
↓
验证 mask loss 和梯度路径
↓
Dataset Sanity Gate
↓
Tiny-overfit Gate
↓
PASS 后启动 5597 Train
↓
每 Epoch 完整 Fold0 1399 Validation
↓
输出 8 类 IoU + mIoU
↓
Early Stopping
↓
保存 best / last
↓
生成最终报告
```

不要跳步骤。

本阶段唯一目标：

> **在不加入额外上分技巧的条件下，验证 Sa2VA-Qwen3-VL-4B-SAM3 利用 Qwen3-VL 的语言语义理解和 SAM3 的像素级 grounding，在 UAV 语义分割任务上的基础微调能力。**
