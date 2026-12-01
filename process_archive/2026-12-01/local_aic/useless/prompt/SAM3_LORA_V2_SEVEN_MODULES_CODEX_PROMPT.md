# Codex Task — SAM3 LoRA v2：冻结 Vision Backbone，其余模块全部 LoRA-only

## 0. 实验背景与核心目标

上一版 `SAM3 LoRA v1` 的实际训练策略为：

```text
Vision Backbone:
  前部冻结
  最后 6 个 ViT blocks 的 Attention 使用 LoRA

Text Encoder:
  冻结

Vision Neck
Fusion Encoder
Transformer Decoder
Pixel Decoder
Semantic Head
Presence Head:
  Full Fine-tuning
```

该方案训练约 15 个 epoch 后：

```text
Fold0 mIoU ≈ 0.683
```

但训练耗时仍然很高，当前约：

```text
Train ≈ 4000 sec / epoch
Validation ≈ 600 sec / epoch
```

本轮创建新的独立实验：

```text
SAM3 LoRA v2
```

本轮的严格模型更新策略是：

```text
Vision Backbone:
  完全冻结
  不加 LoRA
  不做 backward

Vision Neck:
  base frozen + LoRA

Text Encoder:
  base frozen + LoRA

Fusion Encoder:
  base frozen + LoRA

Transformer Decoder:
  base frozen + LoRA

Pixel Decoder:
  base frozen + LoRA / Conv-LoRA

Semantic Head:
  base frozen + LoRA / Conv-LoRA

Presence Head:
  base frozen + LoRA
```

optimizer 只能更新新增的 LoRA / Conv-LoRA 参数。

本轮第一目标：

> **相对 LoRA v1 显著缩短训练时间。**

第二目标：

> **在明显提速的情况下，观察能够保留多少 Fold0 mIoU。**

---

# 1. 唯一写入工作目录

首先创建：

```text
/root/autodl-tmp/aic/code2/lora_v2/
```

本轮所有新生成内容都必须位于该目录内部，包括：

```text
代码
配置
LoRA wrapper
测试
缓存
日志
benchmark
feature cache
参数统计
梯度统计
overfit32
checkpoint
adapter weights
Fold0 结果
报告
```

建议结构：

```text
/root/autodl-tmp/aic/code2/lora_v2/
├── src/
├── configs/
├── scripts/
├── tests/
├── .cache/
├── outputs/
└── README.md
```

以下目录全部只允许读取：

```text
/root/autodl-tmp/aic/code2/lora_v1
/root/autodl-tmp/aic/code2/baseline_v1
/root/autodl-tmp/aic/code2/models
/root/autodl-tmp/aic/code2/zero
/root/autodl-tmp/aic/code
/root/autodl-tmp/aic/train
/root/autodl-tmp/aic/splits
/root/autodl-tmp/aic/test_1
```

禁止修改、覆盖或向上述目录写入本轮文件。

---

# 2. SSH 与安全

如果 Codex 需要从本地连接 AutoDL：

- 复用此前已经验证过的安全 SSH 方式；
- 不打印 SSH 密码；
- 不把密码写入 Python、Shell、README、日志或配置；
- 不上传 SSH txt；
- 不把 credential 保存到服务器；
- 如果无法安全登录，停止并报告。

---

# 3. 除参数更新策略外，其他实验协议全部保持一致

## 3.1 Pretrained Model

继续使用已有：

```text
/root/autodl-tmp/aic/code2/models/sam3_justin331_main
```

其唯一模型来源仍然是：

```text
Justin331/sam3
```

禁止下载或替换为其他 SAM3 权重。

训练前重新记录：

```text
base checkpoint path
model.safetensors SHA-256
sam3.pt SHA-256
```

---

## 3.2 Official Implementation

继续以现有：

```text
/root/autodl-tmp/aic/code2/models/sam3-main
```

为 SAM3 实现来源。

继续复用已经通过验收的：

```text
AIC data adapter
Ignore-mask support
SAM3 semantic loss
Fold0 official-style evaluator
zero-shot/fine-tuning prompt fusion
```

官方实现目录保持只读。

---

## 3.3 Dataset / Split

固定：

```text
Train = Fold1-4 = 5597 images
Val   = Fold0   = 1399 images
```

使用：

```text
/root/autodl-tmp/aic/splits/v1
```

不得重新划分。

正式运行前检查：

```text
train_count == 5597
val_count == 1399
train ∩ val == 0
split SHA 与历史记录一致
```

---

## 3.4 Input Resolution

保持：

```text
AIC source = 1024×1024
→ deterministic resize
→ SAM3 input = 1008×1008
```

不做 native-1024 架构改造。

---

## 3.5 Fixed Prompts

保持与 zero-shot、Full-FT、LoRA v1 相同：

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

不得：

```text
改写 prompt
加入同义词
做 prompt ensemble
删除 background
```

---

## 3.6 AIC Data Adapter

继续采用：

```text
1 image
+ 8 FindQuery
+ 8 binary semantic_target
+ valid_pixel_mask
```

AIC Official IDs：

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

SAM3 internal class index：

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

Validation prediction：

```python
official_prediction = internal_argmax + 1
```

---

## 3.7 Ignore

继续：

```text
GT == 0
→ valid_pixel_mask=False
```

Ignore 不得：

```text
变成 Background
变成 negative pixel
参与 BCE / focal
参与 Dice
参与 AIC mIoU
```

---

## 3.8 Loss

继续使用已经验证过的：

```text
SAM3 official semantic loss
+ AIC valid-pixel Ignore masking
```

不得新增：

```text
class weighting
Barren weighting
Vehicle weighting
额外 Focal 实验
Tversky
boundary loss
额外 CE
其他 regularizer
```

---

## 3.9 Augmentation

保持：

```text
NO RANDOM AUGMENTATION
```

只允许确定性的：

```text
1024→1008 resize
tensor conversion
SAM3 normalization
mask/valid-mask nearest resize
```

---

# 4. 本轮最核心的参数更新协议

必须严格满足：

```text
Vision Backbone:
  所有 base parameters frozen
  LoRA target count = 0
  not in optimizer
  eval mode
  no_grad forward
  detached outputs

Backbone 之外:
  所有 base parameters frozen
  eligible weight layers receive LoRA / Conv-LoRA
  optimizer updates adapters only
```

任何原始 SAM3 参数都不允许普通 Full Fine-tuning。

---

# 5. Vision Backbone：完全冻结且无 LoRA

先从真实模型结构中识别 Vision Backbone 的完整边界，包括：

```text
Patch Embedding
所有 ViT blocks
Attention Q/K/V
Attention output projection
ViT MLP
ViT LayerNorm
Backbone positional parameters
Backbone output feature structure
```

然后：

```python
for p in vision_backbone.parameters():
    p.requires_grad = False
```

并确认：

```text
Vision Backbone LoRA target count = 0
Vision Backbone params in optimizer = 0
```

---

# 6. Vision Backbone 必须锁定 eval mode

整个模型调用：

```python
model.train()
```

时可能把 frozen Backbone 切回 train mode。

需要显式保证：

```python
vision_backbone.eval()
```

在整个训练过程中始终成立。

如有必要：

- override `train()`；
- 或在每次进入 train epoch 后重新调用 `vision_backbone.eval()`。

目的：

```text
关闭 Backbone 内 Dropout / DropPath 等训练随机性
保证冻结特征稳定
保证 feature cache 可复用
```

生成：

```text
outputs/preflight/backbone_freeze_report.md
```

记录：

```text
Backbone module path
Backbone parameter count
requires_grad=False count
LoRA target count
eval mode check
DropPath/dropout status
```

---

# 7. Vision Backbone forward 不得构建反向图

仅仅 `requires_grad=False` 仍不足以保证最大提速。

优先实现：

```python
with torch.no_grad():
    backbone_features = vision_backbone(images)
```

随后递归 detach：

```python
backbone_features = detach_nested(backbone_features)
```

`detach_nested` 必须支持：

```text
Tensor
list
tuple
dict
nested combinations
```

不得改变：

```text
shape
dtype
device
key/order
feature semantics
```

---

# 8. Backbone no_grad 数值等价测试

固定 8 张图比较：

```text
普通 frozen Backbone forward
vs
eval + no_grad + detached Backbone forward
```

对所有输出 tensor 记录：

```text
shape
dtype
max_abs_diff
mean_abs_diff
```

还要比较相同未训练下游模型最终输出：

```text
8 class score maps
argmax prediction
```

要求：

```text
shape identical
argmax agreement ≈ 100%
score difference 仅为合理 BF16 浮点误差
```

如果无法保持等价：

停止，不得假装 Backbone 已安全切断。

---

# 9. Backbone 之外的七个模块必须全部进入 LoRA 适配范围

顶层目标模块：

```text
1. Vision Neck
2. Text Encoder
3. Fusion Encoder
4. Transformer Decoder
5. Pixel Decoder
6. Semantic Head
7. Presence Head
```

每一个模块都必须：

```text
base parameters frozen
至少存在一个真实参与 forward/backward 的 LoRA target
```

如果某个顶层模块最终匹配到 0 个有效 adapter：

```text
视为协议不满足
停止正式训练
报告真实结构和原因
```

---

# 10. 在注入前完整扫描真实模块

运行：

```python
for name, module in model.named_modules():
    ...
```

枚举 Backbone 之外的：

```text
nn.Linear
nn.Conv2d
Attention Q/K/V
Attention output projection
MLP / FFN
self-attention
cross-attention
text projection
vision projection
feature projection
mask projection
semantic projection
presence projection
```

生成：

```text
outputs/preflight/non_backbone_module_map.csv
```

字段至少：

```text
major_module
full_module_name
module_type
input_features_or_channels
output_features_or_channels
kernel_size
stride
padding
dilation
groups
base_param_count
lora_eligible
selected_for_lora
reason_if_not_selected
```

禁止凭经验硬编码模块名后假设已经覆盖。

---

# 11. “全部加入 LoRA”的准确含义

本轮“七个模块全部 LoRA”指：

> 每个顶层模块都必须包含有效的低秩适配器；所有适合低秩化的主要矩阵/投影层都加入 LoRA；所有原始权重保持冻结。

它不意味着：

```text
LayerNorm 也强行 LoRA
bias 也 LoRA
embedding 也 LoRA
所有特殊卷积都强行 LoRA
```

默认冻结：

```text
LayerNorm
bias
embedding/base token
running statistics
所有 base weights
```

不得引入：

```text
BitFit
LayerNorm tuning
bias tuning
```

---

# 12. Linear LoRA

对于所有选中的 `nn.Linear`：

原始：

```text
y = Wx + b
```

改为：

```text
y = Wx + b + scaling * B(A(x))
```

其中：

```text
W/b frozen
A/B trainable
```

LoRA wrapper 必须保留原 Linear 的：

```text
input/output shape
dtype
device
bias semantics
```

---

# 13. Conv-LoRA 的安全规则

Pixel Decoder、Vision Neck、Semantic Head 中可能存在 Conv2d。

## 13.1 标准 groups=1 Conv2d

对于：

```text
groups == 1
```

可以实现低秩卷积增量：

```text
A: 1×1 Conv, in_channels → r
B: k×k Conv, r → out_channels
```

其中 B 保留原层的：

```text
kernel_size
stride
padding
dilation
```

输出：

```text
base_conv(x) + scaling * B(A(x))
```

初始 B 为 0，保证初始 delta=0。

## 13.2 默认不强行适配

对于：

```text
depthwise Conv
grouped Conv
deformable Conv
custom CUDA Conv
动态卷积
```

如果没有已验证的低秩实现：

```text
base frozen
不注入
记录原因
```

但该顶层模块必须仍有其他有效 LoRA target，否则协议不满足。

---

# 14. 各模块具体 LoRA 目标

## 14.1 Vision Neck

优先覆盖：

```text
Linear projection
1×1 Conv projection
standard channel projection
eligible groups=1 Conv
```

Base 全冻结。

---

## 14.2 Text Encoder

优先覆盖：

```text
self-attention Q/K/V
attention output projection
MLP / FFN Linear
text projection
```

Text base 全冻结。

由于 Text LoRA 会更新：

```text
禁止缓存最终 text embedding
```

允许缓存：

```text
tokenizer input_ids
attention_mask
固定 prompt tokenization
```

---

## 14.3 Fusion Encoder

覆盖：

```text
self-attention Q/K/V
cross-attention Q/K/V
attention output projection
MLP / FFN
feature projection
```

Base 全冻结。

---

## 14.4 Transformer Decoder

覆盖：

```text
self-attention Q/K/V
cross-attention Q/K/V
attention output projection
MLP / FFN
query projection
output projection
```

Base 全冻结。

---

## 14.5 Pixel Decoder

覆盖：

```text
Linear projection
1×1 Conv
eligible standard Conv
```

Base 全冻结。

必须确认 Pixel Decoder 至少有一个真实 adapter 参与 mask 输出路径。

---

## 14.6 Semantic Head

覆盖：

```text
Linear
MLP
projection
eligible Conv
```

Base 全冻结。

即使最终层 output dimension 很小，也要使用有效 rank 适配，而不是跳过整个 Semantic Head。

---

## 14.7 Presence Head

覆盖：

```text
Linear
MLP
projection
```

Base 全冻结。

Presence Head 必须有真实 adapter 参与：

```text
present / absent
```

预测路径。

---

# 15. LoRA Rank 与小层处理

名义配置：

```text
rank r = 8
alpha = 16
dropout = 0
scaling = 2
```

如果目标层维度小于 8：

```python
r_eff = min(8, input_dim, output_dim)
```

为了保持 scaling 恒定为 2：

```python
alpha_eff = 2 * r_eff
```

因此：

```text
scaling = alpha_eff / r_eff = 2
```

Conv 层使用：

```python
r_eff = min(8, in_channels, out_channels)
alpha_eff = 2 * r_eff
```

不得因 output dimension=1 就完全跳过 Semantic/Presence 最终层。

---

# 16. LoRA 初始化

使用：

```text
A = 小随机初始化
B = 全零初始化
```

或等价保证：

```text
initial ΔW = 0
```

注入后、训练前，模型输出应与 base pretrained 模型基本一致。

---

# 17. 全模型注入等价测试

固定 8 张样本，比较：

```text
Base SAM3
vs
Frozen Backbone + seven-module LoRA model before training
```

记录：

```text
每类 score map shape
max_abs_diff
mean_abs_diff
pixel argmax agreement
presence output difference
```

如果差异超出合理 BF16 数值误差：

停止。

---

# 18. LoRA Coverage Report

生成：

```text
outputs/preflight/lora_coverage.csv
```

字段：

```text
major_module
module_name
module_type
base_param_count
eligible
injected
r_eff
alpha_eff
lora_param_count
reason_if_not_injected
```

按七个顶层模块汇总：

```text
eligible layer count
injected layer count
coverage %
base parameters covered
LoRA parameters
```

必须明确确认：

```text
Vision Neck         >0 active LoRA targets
Text Encoder        >0 active LoRA targets
Fusion Encoder      >0 active LoRA targets
Transformer Decoder >0 active LoRA targets
Pixel Decoder       >0 active LoRA targets
Semantic Head       >0 active LoRA targets
Presence Head       >0 active LoRA targets
```

---

# 19. Trainable Parameter Census

生成：

```text
outputs/preflight/trainable_parameter_census.json
outputs/preflight/TRAINABLE_PARAMETER_CENSUS.md
```

至少包含：

```text
Total model params
Vision Backbone params
Non-backbone base params
Frozen params
Linear LoRA params
Conv-LoRA params
Total trainable params
Trainable ratio
```

按模块拆分：

```text
Vision Backbone
Vision Neck
Text Encoder
Fusion Encoder
Transformer Decoder
Pixel Decoder
Semantic Head
Presence Head
Other
```

---

# 20. Optimizer 只能包含 LoRA 参数

使用：

```text
AdamW
```

optimizer 参数集合必须严格等于：

```text
所有 LoRA / Conv-LoRA trainable parameters
```

正式训练前执行硬断言：

```text
optimizer 中不存在 base SAM3 parameter
optimizer param ids == adapter trainable param ids
```

设置：

```text
LoRA LR = 1e-4
weight decay = 0
gradient clip = 0.1
BF16 = ON
official inverse-square-root scheduler
```

不要更换 scheduler。

---

# 21. One-batch Gradient Census

固定 1 batch：

```text
forward
loss
backward
```

不 optimizer step。

必须确认：

```text
Vision Backbone base: grad=None
所有非 Backbone base: grad=None
所有有效 LoRA A/B: grad!=None
```

按七个模块分别报告：

```text
LoRA params total
grad!=None
nonzero grad
zero grad
grad=None
NaN/Inf grad
```

输出：

```text
outputs/preflight/gradient_census.json
outputs/preflight/GRADIENT_CENSUS.md
```

如果任何 base parameter 有 gradient：

停止。

如果任一顶层模块的所有 LoRA 都 `grad=None`：

停止。

---

# 22. Activation Checkpointing

初始全部关闭：

```text
Vision Backbone CP = OFF
Vision Neck CP = OFF
Text CP = OFF
Fusion CP = OFF
Decoder CP = OFF
Pixel Decoder CP = OFF
```

Backbone frozen + no_grad，禁止 Backbone CP。

只有 OOM 时按顺序恢复：

```text
1. Pixel Decoder CP
2. Transformer Decoder CP
3. Fusion Encoder CP
4. Text Encoder CP
5. Vision Neck CP
```

记录每一步。

---

# 23. Frozen Backbone Feature Cache：必须先评估

由于：

```text
Backbone 完全冻结
No random augmentation
输入预处理固定
```

每张图片在每个 epoch 的 Backbone 特征完全相同。

因此需要评估预计算 feature cache。

注意：

> Cache 必须位于 Vision Backbone 输出、Vision Neck 输入之前。

因为 Vision Neck 有 LoRA，不能缓存 Neck 输出。

---

# 24. Feature Cache 空间估算

对 1 张图提取完整 Backbone 输出结构。

统计：

```text
每个 tensor shape
dtype
bytes
一张图总 bytes
5597 Train 预计 bytes
1399 Val 预计 bytes
总预计 bytes
```

缓存只能保存：

```text
BF16 或 FP16
```

不得 INT8/量化。

检查数据盘：

```bash
df -h /root/autodl-tmp
```

启用条件：

```text
缓存完成后至少保留 15 GiB 空闲
```

否则不启用 cache，使用在线 Backbone no_grad。

缓存目录只能是：

```text
/root/autodl-tmp/aic/code2/lora_v2/.cache/backbone_features/
```

---

# 25. Feature Cache Fingerprint

生成：

```text
feature_cache_manifest.json
```

绑定：

```text
base model SHA
official code identity
Backbone config
processor config
input resolution
normalization
dtype
split SHA
filename
feature tensor schema
```

任何 fingerprint 不一致：

禁止复用。

---

# 26. Feature Cache 等价测试

固定 8 张图比较：

```text
online frozen-backbone features
vs
cached/reloaded features
```

并比较最终：

```text
8 class score maps
argmax prediction
```

记录：

```text
max_abs_diff
mean_abs_diff
argmax agreement
```

等价测试不通过：

禁用 cache。

---

# 27. Cache 构建成本与盈亏平衡

记录：

```text
cache build total time
online epoch backbone time
cached epoch feature-load time
estimated seconds saved/epoch
break-even epoch count
```

计算：

```text
break_even_epochs =
cache_build_time / (online_epoch_time - cached_epoch_time)
```

如果预计在本次训练 epoch 范围内无法回本：

可以不启用 cache。

---

# 28. Speed Benchmark

分别测试：

```text
Mode A:
online frozen Backbone + no_grad

Mode B:
cached Backbone features（仅 cache gate PASS 时）
```

每个可用 mode 至少测试：

```text
batch=4, accumulation=1
batch=2, accumulation=2
batch=1, accumulation=4
```

保持：

```text
effective batch = 4
```

---

# 29. Benchmark 必须是真实 optimizer updates

每组：

```text
warmup = 5 optimizer updates
measure = 50 optimizer updates
```

包含：

```text
image/feature load
text forward
Vision Neck LoRA
Fusion LoRA
Decoder LoRA
Pixel Decoder LoRA
Semantic/Presence LoRA
loss
backward
gradient clip
optimizer.step
zero_grad
scheduler.step
```

记录：

```text
mean sec/image
median sec/image
mean sec/update
median sec/update
images/sec
peak allocated VRAM
peak reserved VRAM
GPU utilization
CPU RAM
data/cache load time
forward time
backward time
optimizer time
OOM
```

---

# 30. 速度基线

优先从真实 artifact 读取。

已知参考：

## Full-FT 最佳工程配置

```text
≈ 0.972931 sec/image
```

## LoRA v1

当前用户观察：

```text
Train ≈ 4000 sec/epoch
Val ≈ 600 sec/epoch
15 epochs 后 best mIoU ≈ 0.683
```

必须从：

```text
/root/autodl-tmp/aic/code2/lora_v1/
```

日志中核验真实值。

输出：

```text
LoRA v2 speedup vs Full-FT
LoRA v2 speedup vs LoRA v1
estimated train sec/epoch
estimated val sec/epoch
estimated total sec/epoch
```

---

# 31. Speed Gate

本轮主要目的就是提速。

如果最佳稳定 LoRA v2 相比 LoRA v1：

```text
Train sec/epoch 改善 < 20%
```

则不要自动开始长期正式训练。

先报告：

```text
speedup insufficient
```

并给出：

```text
trainable params
VRAM
online/cache benchmark
remaining bottleneck
```

如果改善 ≥20%，继续。

---

# 32. Overfit32

正式训练前：

```text
fresh base SAM3
+ fresh seven-module LoRA
```

使用与历史实验相同的固定 32 Train samples。

最多：

```text
20 epochs
```

检查：

```text
no NaN/Inf
loss 明显下降
主要 present classes 的拟合指标改善
```

如果无法拟合：

停止正式训练。

禁止为了过测试解冻任何 base parameter。

---

# 33. Formal Training

正式训练重新初始化：

```text
original pretrained SAM3
+ fresh LoRA v2
```

不得继承：

```text
LoRA v1 adapter
Full-FT checkpoint
Overfit32 checkpoint
```

固定：

```text
Train = 5597
Val = 1399
```

如果 feature cache 启用：

仅复用通过 fingerprint 和等价测试的 cache。

---

# 34. Epoch / Early Stop

保持与历史方案一致：

```text
max_epochs = 40
patience = 8
min_delta = 1e-4
```

Best / early-stop 唯一指标：

```text
Fold0 AIC official-style 8-class mIoU
```

---

# 35. 每 Epoch 完整 Validation

每轮：

```text
Fold0 = 1399
```

保持：

```text
8 fixed prompts
1008 model protocol
continuous score maps restore to 1024
pixel-wise argmax
internal 0..7 → Official 1..8
GT=0 Ignore excluded
```

不得调 prompt、threshold 或 fusion。

如果 feature cache PASS：

Validation 也使用相同 Backbone cache。

---

# 36. 时间拆分记录

每轮记录：

```text
Train data/cache loading
Train forward
Train backward
Optimizer
Total train epoch

Validation backbone/cache
Validation downstream
Validation evaluator
Total validation

Total epoch
```

明确识别新瓶颈。

---

# 37. Checkpoint

Best adapter：

```text
/root/autodl-tmp/aic/code2/lora_v2/outputs/sam3_lora_v2/weights/best_adapter.pt
```

保存：

```text
全部 LoRA / Conv-LoRA state
LoRA config
module target list
best epoch
best mIoU
base checkpoint SHA
prompt hash
split hash
training config hash
coverage metadata
feature-cache fingerprint（如使用）
```

不保存重复 base model。

Last resume：

```text
checkpoints/last.pt
```

包含：

```text
adapter state
optimizer state
scheduler state
epoch/global step
RNG states
config hashes
```

---

# 38. Adapter 恢复验收

训练前先实现并测试：

```text
base SAM3
→ inject exact same LoRA structure
→ load adapter state
```

保存一个临时 adapter，再在 fresh model 中恢复。

比较：

```text
LoRA parameter equality
score maps
argmax prediction
```

如果 adapter 无法可靠恢复：

不得正式训练。

---

# 39. Final Fold0

训练结束：

```text
base pretrained SAM3
+ same LoRA structure
+ best_adapter.pt
```

独立完整复跑 Fold0。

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
confusion matrix
per-image metrics
```

---

# 40. 最终比较

生成：

```text
Method
Trainable params
Trainable ratio
Backbone mode
Feature cache
Physical batch
Accumulation
Train sec/image
Train sec/epoch
Val sec/epoch
Total sec/epoch
Peak VRAM
Best Fold0 mIoU
```

至少比较：

```text
SAM3 Zero-shot
SAM3 Full-FT v1
SAM3 LoRA v1
SAM3 LoRA v2
YOLO26l-sem baseline
```

---

# 41. 输出目录

```text
/root/autodl-tmp/aic/code2/lora_v2/outputs/sam3_lora_v2/
```

建议：

```text
sam3_lora_v2/
├── README.md
├── resolved_config.yaml
├── lora_config.json
├── environment.txt
├── base_model_provenance.json
├── config_hashes.json
│
├── preflight/
│   ├── backbone_freeze_report.md
│   ├── non_backbone_module_map.csv
│   ├── lora_coverage.csv
│   ├── trainable_parameter_census.json
│   ├── gradient_census.json
│   ├── output_equivalence.json
│   ├── adapter_reload_test.json
│   ├── feature_cache_estimate.json
│   ├── feature_cache_manifest.json
│   ├── speed_benchmark.json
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
└── comparison/
```

---

# 42. 严禁改变的变量

禁止：

```text
降低输入分辨率
改变 prompts
删除 background
修改 loss
增加 class weight
加入随机增强
改 split
使用 Test1
使用其他 pretrained checkpoint
TensorRT training
FP8 / quantized training
解冻任何 base SAM3 parameter
```

---

# 43. 最终汇报格式

```text
SAM3 LoRA v2 — Frozen Backbone + Seven-module LoRA-only

Workspace
---------
All new files under code2/lora_v2:

Backbone
--------
Fully frozen:
LoRA target count:
Eval locked:
No-grad:
Detached output:
Feature cache:
Cache size:
Cache break-even epochs:

LoRA Coverage
-------------
Vision Neck:
Text Encoder:
Fusion Encoder:
Transformer Decoder:
Pixel Decoder:
Semantic Head:
Presence Head:

Parameters
----------
Total:
Frozen:
Linear LoRA:
Conv-LoRA:
Total trainable:
Trainable ratio:

Benchmark
---------
Selected mode:
Selected batch:
Accumulation:
Effective batch:
sec/image:
sec/update:
Peak VRAM:
Train sec/epoch estimate:
Val sec/epoch estimate:
Speedup vs Full-FT:
Speedup vs LoRA v1:

Preflight
---------
Backbone equivalence:
LoRA injection equivalence:
Coverage:
Gradient census:
Adapter reload:
Overfit32:

Training
--------
Train sec/epoch:
Val sec/epoch:
Total sec/epoch:
Epochs completed:
Best epoch:
Early stopped:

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
Training-speed objective achieved:
Accuracy vs LoRA v1:
New bottleneck:
Recommended next step:
```

---

# 44. 核心定义再次确认

本轮必须严格是：

```text
Vision Backbone:
  完全冻结
  无 LoRA
  eval + no_grad + detach
  可选经过验证的 feature cache

Vision Neck:
  base frozen + LoRA

Text Encoder:
  base frozen + LoRA

Fusion Encoder:
  base frozen + LoRA

Transformer Decoder:
  base frozen + LoRA

Pixel Decoder:
  base frozen + LoRA / Conv-LoRA

Semantic Head:
  base frozen + LoRA / Conv-LoRA

Presence Head:
  base frozen + LoRA

Optimizer:
  只更新 adapter 参数
```

如果任一列出的顶层模块没有真实参与 forward/backward 的 LoRA 参数：

```text
不得称为本方案完成
停止并报告
```

现在开始执行。
