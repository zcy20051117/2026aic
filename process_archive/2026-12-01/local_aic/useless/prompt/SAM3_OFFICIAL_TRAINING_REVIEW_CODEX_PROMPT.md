# Codex Task — SAM3 官方训练代码审阅 + 服务器验收（仅研究，不训练）

你现在需要为 AIC 无人机低空航拍语义分割项目做一次 **SAM3 训练基线设计前的证据化审阅与验收**。

这次任务的目的不是直接开始训练，而是：

1. 系统读取本地已经下载好的 **SAM3 官方训练代码**；
2. 只读检查 AutoDL 服务器上当前 `code2`、SAM3 模型、zero-shot 结果、AIC 数据和 split；
3. 明确官方 SAM3 到底是如何训练、如何组织 query/mask、如何计算 loss、如何处理 semantic segmentation、negative query、ignore、resize、checkpoint 和 validation；
4. 特别验证：**AIC 原始 1024×1024 图像是否可以原生直接进入 SAM3 训练，而不主动缩放到 1008 或其他尺寸**；
5. 不做任何训练、不改模型、不改数据；
6. 最终生成两份 Markdown：
   - 一份完整技术审阅报告；
   - 一份高度浓缩、可以直接交给 ChatGPT 用来设计下一步 SAM3 Full Fine-tuning Baseline 的 handoff/prompt 总结。

请以 **本地官方代码和服务器真实状态为第一事实来源**，不要凭一般 SAM/SAM3 常识猜。

---

## 一、严格边界

本任务：

```text
NO TRAINING
NO FINE-TUNING
NO BACKWARD
NO OPTIMIZER STEP
NO WEIGHT UPDATE
NO TEST1 FULL INFERENCE
NO SUBMISSION
NO DATA MODIFICATION
NO SPLIT MODIFICATION
```

允许：

```text
读取代码
读取配置
grep/search
静态分析
import/load test
只读环境检查
打印模型结构
检查 tensor shape
极小规模不含训练的 forward / processor shape smoke（仅当验证1024兼容性确有必要）
```

如果为了判断 1024 是否支持必须做一次最小 forward：

- 只能用现有 Validation 中固定 1 张图；
- `model.eval()`
- `torch.inference_mode()`
- 不访问 GT 做调参；
- 不保存正式预测；
- 不属于训练。

---

## 二、本地官方 SAM3 代码位置

Windows 本地已经下载好官方 SAM3 仓库：

```text
D:\aic\sam3-main
```

请直接读取这里的代码。

**不要重新下载 SAM3 GitHub 仓库。**

先记录：

```text
实际目录是否存在
git commit / revision（如果 .git 存在）
git status
仓库主要目录结构
README / TRAIN README / configs / train code 实际位置
```

如果没有 `.git` 导致 commit 无法恢复：

如实记录：

```text
revision unavailable
```

不要联网猜版本。

---

## 三、服务器项目现状

AutoDL AIC 项目根目录：

```text
/root/autodl-tmp/aic
```

重点只读检查：

```text
/root/autodl-tmp/aic/code2
/root/autodl-tmp/aic/code2/zero
/root/autodl-tmp/aic/code2/models
/root/autodl-tmp/aic/train
/root/autodl-tmp/aic/splits/v1
```

当前服务器中已经有：

- SAM3 指定 Hugging Face 镜像模型；
- SAM3 zero-shot 代码和结果；
- 固定 Fold0；
- AIC Train/Val；
- Python/PyTorch/CUDA 环境。

请根据服务器真实目录确认，不要假设路径。

---

## 四、SSH 安全

本地 AIC 项目根目录已有 SSH 登录信息和此前可用的安全辅助方式。

请复用已有安全连接方式。

禁止：

```text
打印密码
把密码写入脚本
把密码写入日志
上传 SSH txt
把 credential 持久化进服务器
```

如果无法安全连接：

停止并报告。

---

## 五、先输出一份“代码地图”

对：

```text
D:\aic\sam3-main
```

做静态代码导航。

不要只读 README。

必须找到并记录实际对应以下功能的源码/配置文件：

### 5.1 训练入口

找到：

```text
main train entry
Hydra / argparse entry
trainer class
training loop
distributed launcher
```

回答：

- 官方如何启动训练？
- 单 GPU 是否原生支持？
- multi-GPU 是否只是可选？
- config 是如何加载/覆盖的？

### 5.2 模型构建

找到：

```text
build model
vision encoder
text/language encoder
prompt/query components
transformer/decoder
mask/semantic heads
presence/objectness heads
```

回答：

- full fine-tune 时哪些模块默认 `requires_grad=True`？
- 是否有默认冻结项？
- 哪些模块即使 requires_grad=True，但在 semantic-only forward 中可能没有梯度？
- 是否有配置化 freeze/partial fine-tune 支持？

不要根据模块名字猜。

引用具体：

```text
文件路径
类名
函数名
关键配置项
```

---

## 六、重点审阅官方数据格式

### 6.1 一个训练 datapoint 的真实结构

回答：

- 一张 image 能否同时带多个 text query？
- query 结构是什么？
- target/mask 结构是什么？
- bbox 是否必须？
- instance ID 是否必须？
- semantic-only 是否允许？
- segmentation target 是否支持一条 query 对应多个 disconnected regions？
- 是否有 `InstanceToSemantic` 或等价转换？

### 6.2 AIC 一张图多类别应该如何适配

AIC 一张 mask：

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

拟议训练 query：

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

请依据官方代码判断：

> 一张 AIC image 是否应该作为一个 datapoint，同时拥有 8 个 query，每个 query 对应一个 binary semantic mask？

不要先接受这个设计。

请从官方代码验证它是否天然匹配 SAM3 的 dataset representation。

### 6.3 不存在类别 / negative query

例如某张图没有 Vehicle：

```text
query = "vehicle"
target = empty mask
```

请检查官方代码：

- 是否允许 query 存在但 positive target 为空？
- empty query target 如何表示？
- 是否有 `FilterEmptyTargets` 或类似 transform？
- 这个 transform 会不会把 AIC 想保留的 absent-class negative query 删除？
- presence loss / objectness 是否会从这种 negative query 学习？

请引用具体代码证据。

---

## 七、Ignore=0 必须专项审阅

AIC：

```text
GT 0 = Ignore
```

赛事 loss/metric 都不应该把 Ignore 当 Background。

请检查 SAM3 官方 semantic training loss：

```text
SemanticSegCriterion
semantic loss
dice loss
presence loss
mask loss
```

或实际对应实现。

明确回答：

1. 官方是否原生支持 `ignore_index`？
2. 是否支持 per-pixel valid mask？
3. 是否支持 masked loss？
4. `is_pixel_exhaustive` 到底表示什么？
5. 它能不能替代 AIC 的像素级 Ignore？
6. 如果官方没有原生 ignore mask，AIC 需要在哪里加最小适配才最正确？
7. 这个适配应该影响哪些 loss：
   - BCE/CE
   - Dice
   - semantic presence
   - 其他 mask loss

禁止把 Ignore 直接：

```text
映射成 Background
```

也禁止在没有代码证据前把它简单当 negative pixel。

---

## 八、官方 Loss 必须完整拆解

用户希望第一个 SAM3 baseline：

> 不自定义新 loss，尽量使用 SAM3 官方训练 loss。

因此必须把官方训练 loss 具体查清楚。

输出表格：

```text
Loss name
源码类/函数
作用对象
默认权重
是否 semantic path 使用
是否需要 bbox/instance
是否适合 AIC semantic-only
```

特别检查：

```text
semantic segmentation loss
semantic Dice loss
presence loss
classification loss
box loss
instance mask loss
matching loss
```

不要笼统写：

```text
“官方 loss”
```

必须明确：

> AIC semantic-only baseline 真正会激活哪些 loss。

如果某些官方 loss 因 AIC 没有 instance/bbox GT 无法使用：

明确指出。

不要建议伪造 instance/bbox 监督，除非官方代码明确要求且没有 semantic-only 路径。

---

## 九、Full Fine-tuning 必须验证“实际梯度覆盖”

用户当前想做：

```text
Full Fine-tuning
No Freeze
No LoRA
```

请从官方代码确认：

- 默认模型构建是否会冻结 vision encoder？
- 默认是否会冻结 text encoder？
- 是否有 `requires_grad=False` 的模块？
- 哪些 module 通过 config 控制 freeze？

然后说明：

> 即使所有参数 `requires_grad=True`，semantic-only forward 中是否可能存在 `grad=None` 模块？

如果正式训练前要验证 full-FT：

建议之后用 1 个 batch backward 统计：

```text
total parameters
requires_grad parameters
parameters with nonzero grad
parameters with zero grad
parameters with grad=None
```

但本次不执行 backward，只给出未来验收方案。

---

## 十、1024×1024 原图兼容性专项验证

用户明确希望：

> **第一版不要主动把 1024×1024 缩放成 1008，优先直接使用原图 1024。**

请不要自行改成 1008。

你的任务是先验证官方代码是否真正支持原生 1024。

### 10.1 Vision Encoder

搜索：

```text
image_size
img_size
1008
1024
patch_size
stride
window size
positional embedding
absolute position
relative position
rope
grid size
interpolate pos embed
```

回答：

- 是否硬编码 1008？
- 是否要求 image size 可被 patch size 整除？
- 1024 是否满足？
- feature map shape 会如何变化？
- positional embedding 是否动态插值？
- text/mask decoder 是否假设固定 grid？

### 10.2 Processor / Transform

检查：

- 官方 image processor 是否强制 resize 到固定 size；
- training transform 是否固定 1008；
- validation transform 是否固定 1008；
- 是否只是官方 recipe 的配置选择，而不是模型结构限制。

区分：

```text
“官方默认训练 recipe 使用1008”
```

和：

```text
“模型只能接受1008”
```

不要混为一谈。

### 10.3 Semantic / Mask 输出

检查：

- 1024 输入后 mask logits 的 shape；
- post-process 是否依赖固定 original_size；
- output 是否可以正确恢复/保持 1024；
- 是否存在 hard-coded 1008 crop/pad。

### 10.4 结论必须分三级

最终报告明确写：

```text
A. 1024 原生支持：代码结构上无修改即可使用
B. 1024 基本支持：只需配置改动，不改模型逻辑
C. 1024 不支持：存在具体硬编码/结构限制
```

如果是 B/C：

必须引用具体源码位置。

本次不要修改代码解决，只做结论。

---

## 十一、官方数据增强 / Transforms

请读取官方 full fine-tuning / text-only / semantic 相关配置。

列出官方训练 transform。

例如实际存在的：

```text
RandomResize
RandomHorizontalFlip
ColorJitter
bbox jitter
RandomizeInputBbox
pad
normalize
```

以真实代码为准。

对每项标记：

```text
deterministic preprocessing
或
random augmentation
```

用户第一版 baseline 目标是：

```text
No Random Augmentation
```

因此最终建议中要指出：

> 哪些官方 transforms 必须关闭，哪些必须保留才能正常输入模型。

如果 1024 原生可用：

明确给出“无随机增强”的最小 deterministic transform 方案。

---

## 十二、Optimizer / Scheduler / Precision

从官方训练 config 查清：

```text
optimizer type
base LR
parameter-group LR
weight decay
scheduler
warmup
gradient clipping
gradient accumulation
BF16 / FP16
activation checkpointing
torch compile
distributed
```

特别回答：

- full fine-tune 官方默认学习率是多少？
- vision/text/heads 是否不同 LR？
- 单 GPU full-FT 是否有官方示例？
- activation checkpointing 是否只是工程显存策略？
- BF16 是否官方支持？

不要直接替用户确定最终超参数。

只做官方代码事实整理。

---

## 十三、Checkpoint 与 Resume

查清官方：

```text
checkpoint saving
best checkpoint
last checkpoint
resume
optimizer state
scheduler state
AMP/scaler state
```

回答：

- 官方是否按训练 loss 保存？
- 是否按 validation metric 保存？
- 是否只保存 periodic checkpoint？
- 是否支持 resume？
- best model selection 如何实现？

这对后续 AIC：

```text
每 epoch Fold0
8-class mIoU
best.pt
early stopping
```

适配非常重要。

---

## 十四、官方 Validation / Evaluation

查清 SAM3 官方 training framework：

- 每个 epoch 是否自动 validation；
- validation dataset 如何定义；
- 计算什么 metric；
- semantic segmentation 用什么 metric；
- text query evaluation 输出什么；
- 是否支持 mIoU；
- 是否支持自定义 evaluator hook。

然后判断：

> AIC 是否应该把自己的 official-style evaluator 作为独立 validation callback/hook 接入，而不修改 SAM3 loss。

只做设计建议，不实现。

---

## 十五、服务器 SAM3 Zero-shot 结果验收

只读检查：

```text
/root/autodl-tmp/aic/code2/zero
```

找到当前完成的正式：

```text
sam3_zero_v1_batched
```

或真实等价目录。

确认：

```text
Val = 1399
Training = NO
mIoU
8 class IoU
runtime
VRAM
prompt config
fusion protocol
model SHA
```

重点记录：

```text
Background IoU
Barren IoU
Building IoU
Water IoU
Vegetation IoU
Agricultural IoU
Vehicle IoU
Road IoU
```

但不要重新跑 full Fold0。

如果有 prompt score diagnostics 尚未做：

只记录当前缺失，不执行新分析，除非本任务确有必要验证 API。

---

## 十六、服务器模型和环境验收

只读检查：

```text
code2/models
code2/.venv_sam3
```

记录：

```text
SAM3 local model path
HF source
model SHA
parameter count
Python
PyTorch
CUDA
GPU
VRAM
Transformers
相关依赖
```

确认：

> 服务器训练环境是否已经具备启动 full fine-tuning 的基础条件。

但不要安装大量新库或开始训练。

如果存在缺失依赖：

列出即可。

---

## 十七、AIC 数据转 SAM3 的候选设计

在阅读官方代码后，给出一个**基于源码证据**的数据适配草案。

至少回答：

### 一张 AIC 图如何表示？

候选：

```text
1 image
+
8 fixed text queries
+
8 binary semantic targets
+
1 valid_pixel_mask for Ignore
```

请明确：

- 官方代码是否支持这种 datapoint；
- 是否需要 COCO/RLE；
- 是否必须 bbox；
- 是否需要伪 instance；
- target 应放在哪个字段；
- empty negative query 如何保存。

---

## 十八、本次不要生成完整训练实现

本次任务停在：

```text
代码审阅
环境验收
数据适配设计
1024兼容性判断
训练方案所需事实提取
```

不要直接：

- 写正式 full-FT trainer
- 转换全部 5597 annotations
- 启动 overfit
- 启动训练

后续由 ChatGPT 根据本次总结再设计 Baseline v1。

---

## 十九、输出 1：完整技术报告

在本地 AIC 项目中创建：

```text
D:\aic\SAM3_TRAINING_CODE_REVIEW.md
```

如果你认为放到其他清晰 docs/research 目录更合理也可以，但最终必须告诉我路径。

报告结构至少包括：

```text
# SAM3 Official Training Code Review

## 1. Source Identity
## 2. Training Entry Points
## 3. Model Components and Trainability
## 4. Official Dataset Representation
## 5. Text Query Representation
## 6. Semantic Mask Path
## 7. Negative / Empty Queries
## 8. Ignore Pixel Support
## 9. Official Losses
## 10. Full Fine-tuning Behavior
## 11. 1024×1024 Compatibility
## 12. Official Transforms / Augmentations
## 13. Optimizer / Scheduler / Precision
## 14. Checkpoint / Resume
## 15. Validation / Metrics
## 16. Server Environment
## 17. Existing SAM3 Zero-shot Baseline
## 18. Proposed AIC Data Adapter
## 19. Blocking Issues
## 20. Facts Needed for Baseline Design
```

所有重要结论都尽量引用：

```text
文件路径
类/函数
配置字段
必要的代码片段位置
```

不要只写主观总结。

---

## 二十、输出 2：交给 ChatGPT 的基线设计 Handoff Prompt

另外创建：

```text
D:\aic\SAM3_BASELINE_DESIGN_HANDOFF.md
```

这个文件不是长篇代码审阅，而是给 ChatGPT 的高密度总结。

开头明确：

```text
“下面内容来自 Codex 对 D:\aic\sam3-main 官方源码和 AutoDL 服务器真实环境的验收，请基于这些事实设计 SAM3 Full Fine-tuning Baseline v1。”
```

至少包含：

### A. 官方训练事实

```text
训练入口
主要 config
数据格式
query 格式
semantic target
negative query
Ignore 支持
官方 loss
full-FT trainable modules
optimizer
scheduler
precision
checkpoint
validation
```

### B. 1024 结论

明确写：

```text
原生 1024 是否支持
证据
需要改配置还是改模型代码
```

### C. AIC 数据适配结论

明确写：

```text
一图多 query 是否可行
8 binary targets 是否可行
empty query 如何处理
Ignore 如何处理
是否需要 bbox
是否需要 instance
是否需要 RLE
```

### D. 服务器现实约束

```text
GPU
VRAM
Python
PyTorch
CUDA
SAM3 参数量
当前模型路径
当前环境
```

### E. Zero-shot 当前结果

记录当前真实：

```text
mIoU
8类IoU
runtime
VRAM
prompt方案
```

### F. 仍未解决的问题

只列真实 unresolved items。

### G. 让 ChatGPT 下一步回答

文件结尾直接写：

```text
请根据以上事实，为我设计一个 SAM3 Full Fine-tuning Baseline v1。

我的实验原则：
1. 使用现有 pretrained SAM3；
2. Full fine-tuning，不冻结；
3. 不使用 LoRA；
4. 不做小样本特殊 sampling；
5. 不加额外 class weighting；
6. 不主动加入额外自定义 loss，优先沿用 SAM3 官方 semantic loss；
7. 第一版不做随机数据增强；
8. 优先保持 AIC 原始 1024×1024 输入，只要官方代码验证支持；
9. Train=Fold1~4 5597，Val=Fold0 1399；
10. 每个 epoch 用固定 8 prompts 在完整 Fold0 上计算官方 8-class mIoU；
11. best checkpoint 按 AIC mIoU；
12. Test1 暂不参与。

请重点设计：
- 数据 adapter；
- Ignore；
- absent-class query；
- full-FT 梯度范围；
- batch/gradient accumulation；
- optimizer/LR；
- epoch/patience；
- 每 epoch validation；
- checkpoint；
- smoke/overfit/gradient sanity；
- 显存与速度；
- 复现方案。
```

---

## 二十一、最终向用户汇报

完成后不要贴几千行源码。

最终终端简洁汇报：

```text
Local SAM3 code reviewed: YES/NO
Official training entry:
Key training config:
1024 native support: YES / CONFIG-ONLY / NO
Ignore native support: YES / PARTIAL / NO
8 queries per image supported: YES/NO
Negative empty queries supported: YES/NO
Semantic-only training supported: YES/NO
Full-FT behavior verified: YES/NO
Server environment ready: YES/PARTIAL/NO
Blocking issues:
```

并给出：

```text
Full report:
D:\aic\SAM3_TRAINING_CODE_REVIEW.md

ChatGPT handoff:
D:\aic\SAM3_BASELINE_DESIGN_HANDOFF.md
```

---

## 二十二、最重要的原则

1. **本地 `D:\aic\sam3-main` 是本次官方训练代码事实来源，不重新下载 GitHub。**
2. **服务器当前 code2 / model / zero-shot 结果只读验收。**
3. **不要假定 1008 是模型硬限制；必须通过源码判断 1024 能否原生使用。**
4. **不要因为要“Full Fine-tune”就伪造 bbox 或 instance supervision。**
5. **AIC Ignore=0 必须从官方 loss 代码层面确认正确处理方案。**
6. **本次不训练。**
7. **最终必须生成 `SAM3_TRAINING_CODE_REVIEW.md` 和 `SAM3_BASELINE_DESIGN_HANDOFF.md` 两个文件。**

现在开始。
