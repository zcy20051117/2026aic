# SAM3 Fold0 零样本评估任务 v2

在 AutoDL 服务器的：

```text
/root/autodl-tmp/aic/code2
```

中完成本任务。

开始前先检查现有项目结构、固定 Fold0 验证集位置、AIC 项目中已经独立验收过的 official-style evaluator 的实际用法，以及 `code2/zero` 当前已有内容。不要猜测数据路径、类别映射、SAM3 API 或 evaluator 调用方式。

---

# 0. 总目标

建立一条 **可复现、严格 zero-shot、完全不训练** 的 SAM3 语义分割推理与评估流程，并在固定 Fold0 Validation（1,399 张）上得到首轮 SAM3 zero-shot baseline。

本次主要回答：

> 未经过 AIC 数据训练/微调的 SAM3，使用固定文本 prompt 时，在当前 8 类 UAV 语义分割任务上的原始表现如何？是否值得后续投入训练和微调？

本任务不是训练任务。

---

# 1. 不可违反的硬约束

## 1.1 SAM3 唯一允许来源

SAM3 模型、权重、配置和该模型所需的仓库内容，唯一允许来源：

```text
https://huggingface.co/Justin331/sam3/tree/main
```

Hugging Face repo id：

```text
Justin331/sam3
```

禁止使用：

```text
facebook/sam3
其他 Hugging Face SAM3 repo
GitHub 中的其他 checkpoint
其他镜像
其他第三方权重
其他缓存中来源不明的 SAM3 文件
```

如果 `Justin331/sam3` 缺少完成推理所必需的文件：

**停止并报告缺失项。**

不要为了绕过问题换其他 SAM3 权重。

---

## 1.2 禁止额外数据

只能使用：

- 当前 AIC 官方数据；
- 当前固定 split v1；
- 指定 `Justin331/sam3` 仓库内的模型文件。

禁止：

- 下载额外图像；
- 下载额外数据集；
- 使用伪标签；
- 使用外部标注；
- 使用 Test1 做调参。

---

## 1.3 严格 Zero-shot

本任务：

```text
NO TRAINING
NO FINE-TUNING
NO BACKWARD
NO OPTIMIZER
NO WEIGHT UPDATE
NO TEST-TIME ADAPTATION
NO PSEUDO LABEL
```

禁止：

- LoRA
- Adapter training
- prompt tuning
- threshold tuning with GT
- calibration with Fold0 GT
- class weight search
- fusion weight search

---

## 1.4 Test1 暂时不运行

正式实验：

```text
只跑 Fold0 Validation = 1399 张
```

Test1：

```text
不得做正式 500 张推理
不得生成 submission
不得拿 Test1 做方案选择
```

如果为了检查代码接口确实需要读取 Test1：

最多允许极少量 smoke-level 文件读取，不生成正式预测，不记录为实验成绩。

默认应保持：

```text
Test1 full inference executed = NO
```

---

# 2. 项目目录

AIC 根目录：

```text
/root/autodl-tmp/aic
```

大致结构：

```text
/root/autodl-tmp/aic/
├── train/
│   ├── images/
│   └── masks/
├── test_1/
├── splits/
│   └── v1/
├── code/                  # 已完成的 YOLO26l-sem 项目，保持冻结
└── code2/                 # SAM3 后续 zero-shot / 训练 / 微调专用
    └── zero/
```

请先依据服务器真实内容确认路径。

不要修改：

```text
/root/autodl-tmp/aic/code
/root/autodl-tmp/aic/train
/root/autodl-tmp/aic/test_1
/root/autodl-tmp/aic/splits/v1
```

---

# 3. SAM3 模型目录

在 `code2` 下创建独立模型目录，例如：

```text
/root/autodl-tmp/aic/code2/models/sam3_justin331_main/
```

模型最终必须完整保存在该目录中。

不要让正式实验依赖：

```text
~/.cache
/tmp
来源不明的 Hugging Face cache
```

---

# 4. 下载指定 Hugging Face Snapshot

优先使用：

```python
huggingface_hub.snapshot_download()
```

或等价 Hugging Face 官方下载机制，从：

```text
Justin331/sam3
```

下载 `main` 的一个**固定 snapshot revision**。

下载完成后必须记录：

```text
repo_id
repo_url
requested_revision
resolved_revision / commit hash
download timestamp
snapshot local path
total directory size
```

并为关键文件计算 SHA-256，例如实际存在的：

```text
model.safetensors
sam3.pt
config.json
processor config
tokenizer config
重要 Python 模块
```

以仓库真实文件为准。

保存：

```text
/root/autodl-tmp/aic/code2/models/sam3_justin331_main/MODEL_INFO.json
```

如果仓库同时存在：

```text
model.safetensors
sam3.pt
```

不要擅自删除其中之一。

保留完整 snapshot，后续训练/微调可能继续使用。

---

# 5. 下载后正式运行必须锁定本地模型

模型 snapshot 验收完成以后：

正式 smoke test 和完整 Fold0 运行必须从本地目录加载。

优先：

```text
local_files_only=True
```

或其他等价离线机制。

目的：

> 防止正式运行期间再次联网拉取其他 revision、其他文件或其他模型。

如果 API 需要：

```text
trust_remote_code=True
```

必须先检查本地 snapshot 中相应 Python 实现，并在：

```text
model_provenance.json
README.md
```

中明确记录：

```text
trust_remote_code = true/false
```

---

# 6. SAM3 独立环境

不要破坏已经稳定运行的 YOLO 环境。

建议：

```text
/root/autodl-tmp/aic/code2/.venv_sam3
```

缓存放数据盘：

```text
/root/autodl-tmp/aic/code2/.cache/
```

设置：

```bash
HF_HOME=/root/autodl-tmp/aic/code2/.cache/huggingface
XDG_CACHE_HOME=/root/autodl-tmp/aic/code2/.cache
PIP_CACHE_DIR=/root/autodl-tmp/aic/code2/.cache/pip
TORCH_HOME=/root/autodl-tmp/aic/code2/.cache/torch
```

服务器已有 PyTorch/CUDA 时优先复用。

不要无意义重新安装大型 PyTorch/CUDA。

先记录：

```text
GPU
VRAM
Driver
Python
PyTorch
CUDA
cuDNN
BF16 support
disk free space
```

然后阅读**已下载的指定镜像本身**中的：

```text
README
requirements
setup.py / pyproject
handler
config
processor config
模型 Python 实现
```

根据该镜像真实 API 配置环境。

---

# 7. Zero-shot 代码位置

主要实现：

```text
/root/autodl-tmp/aic/code2/zero/
```

建议结构：

```text
code2/zero/
├── evaluate_sam3_zero.py
├── smoke_test_sam3.py
├── inspect_sam3_api.py
├── metrics_adapter.py
├── configs/
│   ├── sam3_zero_v1_prompts.yaml
│   └── sam3_zero_v1.yaml
├── README.md
└── outputs/
    └── sam3_zero_v1/
```

如果已有文件：

不要静默覆盖。

---

# 8. 固定 AIC 类别

AIC Official GT：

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

比赛有效类别：

```text
1~8
```

GT 中：

```text
0 = Ignore
```

评估时必须排除。

---

# 9. SAM3 内部类别索引与 Official ID

这是本任务必须特别注意的地方。

SAM3 本次 8 个 prompt 的**内部 index**：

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

但最终用于 AIC evaluator 的 prediction 必须是：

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

因此：

```python
official_prediction_id = sam3_internal_index + 1
```

最终 prediction：

```text
只能是 Official ID 1~8
```

不要把内部 0~7 直接交给 evaluator。

GT 的 `0=Ignore` 仅用于：

```text
metric mask
```

不是 SAM3 的 Background。

---

# 10. 固定 Prompt v1

必须使用且只使用以下 8 个简洁英文概念：

```yaml
0:
  official_id: 1
  name: Background
  prompt: background

1:
  official_id: 2
  name: Building
  prompt: building

2:
  official_id: 3
  name: Road
  prompt: road

3:
  official_id: 4
  name: Water
  prompt: water

4:
  official_id: 5
  name: Barren
  prompt: barren land

5:
  official_id: 6
  name: Vegetation
  prompt: vegetation

6:
  official_id: 7
  name: Agricultural
  prompt: agricultural land

7:
  official_id: 8
  name: Vehicle
  prompt: vehicle
```

保存为版本化配置：

```text
code2/zero/configs/sam3_zero_v1_prompts.yaml
```

完整 Fold0 之前就冻结。

完整运行后禁止根据结果改成：

```text
bare soil
farmland
cropland
car
ground vehicle
...
```

Prompt ablation 属于后续独立实验。

---

# 11. Background 必须作为真实 Prompt

本次要求：

```text
Background → "background"
```

它是八个竞争类别中的正式一类。

不要把 Background 仅仅定义为：

```text
其他七类都没覆盖 → Background
```

作为本轮主协议。

目的：

> 测试 SAM3 是否能够直接将 `"background"` 作为文本概念参与 8 类 semantic competition。

报告中必须特别说明：

> `"background"` 对 open-vocabulary/promptable model 来说是一个抽象概念，其表现可能与传统 closed-set segmentation 的 Background 不同。

---

# 12. 预处理必须遵循指定 SAM3 镜像自身 Processor

不要自行设计一套“1024 resize + normalize”取代模型原生预处理。

正确流程：

```text
AIC 原始 RGB 1024×1024
        ↓
Justin331/sam3 自带 processor / image transform
        ↓
SAM3
        ↓
该镜像自身推荐的 post-processing
        ↓
恢复 class score map 到原图 1024×1024
        ↓
8-class fusion
```

必须记录：

```text
模型实际输入尺寸
resize 策略
normalization
post-processing
最终恢复到 1024 的 interpolation 方法
align_corners（如存在）
```

Road / Vehicle 等细结构对 resize 很敏感，因此这些信息必须明确。

---

# 13. 每张图优先只编码一次视觉特征

8 个 prompt 都针对同一张 image。

如果当前 `Justin331/sam3` API 支持：

```text
image encoder → image embedding/features
```

与：

```text
text prompt / prompt decoder
```

分离，

则必须优先实现：

```text
image
 ↓
视觉编码一次
 ↓
复用同一 image features
 ├── background
 ├── building
 ├── road
 ├── water
 ├── barren land
 ├── vegetation
 ├── agricultural land
 └── vehicle
```

不要无意义地将同一张 1024 图像完整经过 image encoder 8 次。

如果 API 确实无法复用：

如实记录：

```text
image encoder reuse = unsupported
```

再逐 prompt 完整 forward。

不要为了复用 feature 私自改变模型逻辑。

---

# 14. Score Map 构建规则

目标是为每张图得到：

```text
8 × 1024 × 1024
```

的 class score tensor。

先检查该镜像真实 API。

## 情况 A：模型已有 semantic score map

如果 model / processor 能直接给：

```text
semantic_seg
segmentation score map
pixel probability
```

优先采用镜像自带正式输出与 post-process。

## 情况 B：每个 text prompt 返回多个 masks

如只得到：

```text
multiple masks
mask logits / mask probability
confidence/object score
```

则需要构建：

```text
one prompt → one class score map
```

优先遵循该镜像已有 aggregation 实现。

如果镜像没有 semantic aggregation，才使用透明固定规则，例如：

```text
per-mask pixel probability × mask confidence
→ 同 prompt 多 mask pixel-wise max
→ 得到一个 class score map
```

但必须先验证：

```text
mask score 含义
confidence 含义
logit/probability 范围
是否已 sigmoid
是否存在 NMS/filtering
```

不能对已经 sigmoid 的数值重复 sigmoid。

---

# 15. 八类融合规则

完整 Fold0 运行前必须冻结。

优先采用：

```text
8 类同语义 score map
        ↓
pixel-wise argmax
        ↓
SAM3 internal index 0~7
        ↓
+1
        ↓
AIC Official ID 1~8
```

Tie 时：

```text
取内部 index 较小类别
```

除非该 SAM3 API 本身必须用固定 threshold，否则首版尽量：

```text
不增加额外人工 threshold
```

---

# 16. Score 可比性检查

在 smoke test 阶段必须确认八个 prompt 得到的 score：

- 数值语义一致；
- 是否都是 logits；
- 或是否都是 probabilities；
- 数值范围可比较；
- 是否需要统一 sigmoid / softmax；
- 不存在某个 prompt 输出不同尺度的问题。

此检查只能根据：

```text
模型代码
processor
API 文档
数值范围
```

完成。

**禁止使用 GT 分数决定如何标定。**

如果八类 score 无法合理直接比较：

停止完整 Fold0，报告原因。

不要根据 GT 自己拟合 calibration。

---

# 17. 严格禁止 Fold0 GT 调参

在正式完整运行前：

冻结：

```text
prompt_config
fusion_rule
score transform
threshold（如有）
tie-break
processor settings
dtype
```

然后计算配置 SHA-256。

保存：

```text
prompt_config_sha256
fusion_config_sha256
```

完整 1399 张期间不能变化。

禁止：

- 根据 Fold0 mIoU 改 threshold；
- 根据 Barren IoU 改 barren prompt；
- 给不同类别乘人工权重；
- 根据 confusion matrix 改 background；
- 看预测后再调整 post-process。

GT 只能用于：

```text
最终评估和固定展示
```

---

# 18. Dtype 与模型模式固定

正式实验前明确并记录：

```python
model.eval()
```

推理必须使用：

```python
torch.inference_mode()
```

或等价 no-grad inference。

固定 dtype：

优先遵循模型推荐和当前 GPU 支持。

例如：

```text
BF16
FP16
FP32
```

只能固定一种正式 dtype。

Smoke test 后不要因为指标变化切 dtype。

记录：

```text
model dtype
autocast dtype
processor dtype
score map dtype
```

---

# 19. Smoke Test

不要直接跑 1399。

先固定：

```text
16 张 Fold0
```

选择方法：

```text
固定排序均匀抽样
或
固定 seed 抽样
```

不得根据图片内容或预测效果挑选。

Smoke test 只用于检查：

```text
模型加载
8 prompts
score map
融合
ID 映射
尺寸恢复
evaluator 接口
速度
显存
磁盘
```

Smoke test 的 mIoU 不能用于：

```text
改 prompt
改 threshold
改融合
```

---

# 20. Smoke Test 必须估算磁盘和全量时间

完成 16 张以后记录：

```text
seconds/image
8 prompts time/image
peak VRAM
score-map bytes/image
prediction bytes/image
```

然后估算：

```text
1399 张总时间
1399 张如果保存全部 score map 的总磁盘占用
```

如果预计：

```text
全量 score maps 占用过大
```

不要保存全部。

---

# 21. Score Map 保存策略

**不要强制保存 1399 × 8 张完整 float32 score map。**

默认策略：

完整 Fold0：

```text
边推理
→ 边融合
→ 边累计 confusion / metrics
→ 保存最终 prediction
```

原始 score map 只为以下固定样本保存：

```text
Smoke test 16 张
+
正式可视化固定样本 32~48 张
```

格式建议：

```text
float16 .npz
```

并记录：

```text
shape
dtype
class order
numeric range
prompt mapping
```

只有当：

```text
运行前估算磁盘空间充足
```

且明确有分析必要时，才允许保存全量 score maps。

不得因为 score map 把服务器数据盘打满。

---

# 22. 正式 Fold0

Smoke Test PASS 后：

使用完全相同配置运行：

```text
固定 Fold0 = 1399 张
```

输入：

```text
1024×1024 RGB
```

GT：

```text
0~8
```

GT 中：

```text
0 Ignore
```

在 metric 中完全排除。

---

# 23. 使用已独立验收的 official-style Evaluator

不要写：

```text
“AIC 官方提供 evaluator”
```

除非赛事方确实提供了程序。

本项目应复用：

> 此前 YOLO Baseline 中已经通过独立验收、严格按赛事定义实现的 AIC official-style evaluator。

保证：

```text
SAM3
YOLO26l-sem
```

使用完全相同：

```text
Official IDs
Ignore=0
confusion matrix
per-class IoU
8-class mIoU
Pixel Accuracy
```

如 code2 不方便直接 import code 中 evaluator：

可以在 code2/zero 写薄 adapter。

不要复制后悄悄修改 metric 公式。

---

# 24. 官方指标

对：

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

分别计算：

```text
IoU_i = TP / (TP + FP + FN)
```

最终：

```text
mIoU = 8 类 IoU 算术平均
```

GT=0 Ignore 排除。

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

# 25. Confusion Matrix

输出：

```text
8×8 confusion matrix
```

保存：

```text
confusion_matrix.csv
confusion_matrix.png
```

图上明确：

```text
row = True
column = Predicted
```

或实际相反，但必须标清。

类别名称和 Official ID 都写清楚。

---

# 26. Per-image Metrics

生成：

```text
per_image_metrics.csv
```

至少：

```text
filename
pixel_accuracy
mean_present_class_iou
```

如果计算每类 per-image IoU：

GT 中不存在该类时使用：

```text
NaN
```

不要自动当 1 或 0。

全局官方 mIoU：

仍以整套 Validation 的全局 confusion aggregation 为准。

---

# 27. Final Prediction 保存

完整 1399 张 final semantic predictions 可以保存。

保存格式建议：

```text
PNG
1024×1024
single channel
uint8
Official IDs 1~8
```

输出：

```text
predictions/
```

这些只是 Fold0 分析产物，不是 submission。

---

# 28. 固定可视化样本

正式可视化不得按：

```text
最好
最差
最惊艳
```

来挑。

必须提前固定，例如：

```text
按 Val 文件排序均匀抽 32 张
```

或固定 seed 选 32~48 张。

每张展示：

```text
Original
GT
SAM3 prediction
overlay
```

如需要，再附：

```text
8 prompt score map
```

GT 仅用于评估展示，不用于调参。

---

# 29. 断点续跑机制

完整 Fold0 可能耗时较长。

必须支持：

```text
安全中断
服务器 SSH 断开
Python 意外退出
```

后继续。

建议保存：

```text
progress.json / completed_files.txt
```

每成功完成一张或一个 batch：

原子写入进度。

Resume 时：

```text
只跳过已经成功完成且 prediction/metadata 校验存在的文件
```

不得因为 resume 改 prompt/config。

Resume 时检查：

```text
model SHA
resolved revision
prompt config SHA
fusion config SHA
split SHA
```

全部一致。

不一致则禁止 resume。

---

# 30. 速度统计

区分：

```text
model load time
image preprocessing
image encoder
text/prompt processing
mask/prompt decoder
8-class fusion
prediction save
metric accumulation
```

如 API 不能方便细分：

至少给：

```text
total inference time
median seconds/image
mean seconds/image
images/hour
```

以及：

```text
peak GPU VRAM
```

说明显存测量方式。

---

# 31. 与现有 YOLO Baseline 对照

不要手抄 Prompt 中旧数字作为最终依据。

读取现有：

```text
/root/autodl-tmp/aic/code
```

里 Baseline v1 的真实正式结果，例如：

```text
best_metrics.json
```

生成：

```text
Class
SAM3 Zero-shot IoU
YOLO26l-sem Fine-tuned IoU
Delta
```

至少：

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
```

报告中明确：

> SAM3 是 Zero-shot；YOLO 是使用 5597 张 AIC Train 完成 Full Fine-tuning。因此这不是“模型架构公平对决”。

它只用于判断：

> SAM3 的原始语义能力是否值得进一步训练/微调。

---

# 32. 特别关注的类别

除 mIoU 外，重点看：

```text
Background
Barren
Agricultural
Road
Vehicle
```

因为：

- Background 本轮显式作为 `"background"` prompt；
- Barren 是现有 YOLO 主要短板；
- Agricultural 与 Barren 容易语义混淆；
- Road 是细长区域；
- Vehicle 涉及小目标。

---

# 33. 输出目录

所有正式产物：

```text
/root/autodl-tmp/aic/code2/zero/outputs/sam3_zero_v1/
```

建议：

```text
sam3_zero_v1/
├── run_manifest.json
├── environment.txt
├── model_provenance.json
├── prompt_config.yaml
├── fusion_rule.yaml
├── config_hashes.json
├── runtime_stats.json
├── logs/
├── predictions/
├── score_maps_samples/
├── metrics/
│   ├── official_summary.json
│   ├── per_class_iou.csv
│   ├── per_image_metrics.csv
│   ├── confusion_matrix.csv
│   ├── confusion_matrix.png
│   └── evaluator_stdout.txt
├── visualizations/
└── README.md
```

---

# 34. run_manifest.json

至少记录：

```text
experiment = sam3_zero_v1
dataset root
split version
split SHA
validation count
model repo
resolved revision
model SHA
dtype
prompt config SHA
fusion config SHA
processor settings
start time
end time
command
processed images
failed images
resume count
```

---

# 35. model_provenance.json

至少：

```text
repo_url
repo_id
requested_revision
resolved_revision
local_model_path
trust_remote_code
model.safetensors SHA
sam3.pt SHA
关键 config SHA
download timestamp
```

---

# 36. 环境记录

`environment.txt`：

```text
OS
GPU
VRAM
Driver
Python
PyTorch
CUDA
cuDNN
Transformers
huggingface_hub
SAM3 package/code revision
numpy
Pillow
OpenCV
```

同时保存：

```text
pip freeze
```

可以另外：

```text
requirements-lock.txt
```

---

# 37. README / ZERO_SHOT_REPORT

README 顶部明确：

```text
Experiment: sam3_zero_v1
Task: strict zero-shot prompt-based semantic segmentation
Validation: Fold0, 1399
Training: NONE
Prompt tuning: NONE
Threshold tuning: NONE
Test1: NOT RUN
```

并完整记录：

## Model
指定 HF 镜像、revision、SHA。

## Prompt
8 个固定 prompt。

## Internal vs Official IDs
明确：

```text
SAM3 internal 0~7
Official prediction 1~8
GT Ignore 0
```

## Processor
真实 pre/post processing。

## Fusion
8 类 score map 构建和 argmax。

## Metrics
official-style evaluator。

## Runtime
速度和显存。

## Limitations
至少说明：

- SAM3 本质是 promptable segmentation；
- 本轮 8-class semantic map 是 multi-prompt fusion 构造；
- `"background"` 是抽象概念；
- 没有 prompt engineering；
- 没有 GT-driven calibration；
- 没有 fine-tuning。

---

# 38. 完整运行前的最终冻结检查

在运行 1399 张之前：

打印并保存：

```text
MODEL SHA
MODEL REVISION
SPLIT SHA
PROMPT CONFIG SHA
FUSION CONFIG SHA
DTYPE
PROCESSOR CONFIG
```

随后输出：

```text
CONFIG FROZEN
```

完整 Fold0 运行过程中不得改变。

---

# 39. 验收

运行结束后自动检查：

```text
processed images == 1399
failed images == 0
all predictions exist
all predictions == 1024×1024
all predictions single-channel uint8
all prediction IDs ∈ [1,8]
GT Ignore correctly excluded
confusion total pixels 对账
8 per-class IoUs exist
mIoU finite
Pixel Accuracy finite
```

同时检查：

```text
training process not created
optimizer not created
weights unchanged
Test1 not fully processed
```

---

# 40. 最终报告

完成后向我汇报：

## Model

```text
HF source:
resolved revision:
local path:
model.safetensors SHA:
sam3.pt SHA:
parameter count:
trust_remote_code:
```

## Environment

```text
Python:
PyTorch:
CUDA:
cuDNN:
Transformers:
GPU:
VRAM:
dtype:
```

## Prompt Protocol

列出：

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

说明：

```text
SAM3 internal ID
→ Official ID
```

## Processor

说明：

```text
input preprocessing
model input size
post-process
score map resize/interpolation
```

## Fusion

说明：

```text
one prompt → one class score map
8 class maps → argmax
internal 0~7 → Official 1~8
```

## Smoke Test

```text
images:
PASS/FAIL
seconds/image:
peak VRAM:
estimated full runtime:
estimated score-map storage:
```

## Full Fold0

```text
Validation images = 1399

Background IoU =
Building IoU =
Road IoU =
Water IoU =
Barren IoU =
Vegetation IoU =
Agricultural IoU =
Vehicle IoU =

mIoU =
Pixel Accuracy =
```

## Runtime

```text
total elapsed:
mean seconds/image:
median seconds/image:
images/hour:
peak VRAM:
```

## YOLO Comparison

输出逐类：

```text
SAM3 zero-shot
vs
YOLO26l-sem fine-tuned
```

## Interpretation

只依据实际结果回答：

1. SAM3 Zero-shot 是否有继续微调价值？
2. 哪些类有明显原始语义能力？
3. 哪些类表现明显差？
4. Barren 是否表现出潜力？
5. Agricultural 如何？
6. Road / Vehicle 小目标与细结构如何？
7. `"background"` 是否成为主要问题？
8. 是否值得进入 SAM3 fine-tuning 阶段？

## Safety

逐项：

```text
Training executed: NO
Fine-tuning executed: NO
Backward executed: NO
Weights modified: NO
Test1 full inference executed: NO
Submission generated: NO
Official Train modified: NO
Official Masks modified: NO
Split modified: NO
Existing YOLO code modified: NO
Other SAM3 model source used: NO
Fold0 GT used for prompt/fusion tuning: NO
```

---

# 41. 遇到问题时的处理原则

如果出现：

```text
指定 HF repo 缺文件
API 与 README 不符
score map 不能合理跨 prompt 比较
GPU OOM
磁盘不足
processor 无法恢复原图尺寸
official-style evaluator 无法复用
```

则：

1. 保存日志；
2. 保留最小复现；
3. 明确指出阻塞点；
4. 停止完整 Fold0；

不要使用：

```text
其他权重
额外训练
Test1
GT 调参
外部数据
```

绕过问题。

---

# 42. 最重要的五条

1. **SAM3 只能来自 `Justin331/sam3` 指定 Hugging Face 镜像。**
2. **本次严格 Zero-shot：绝不训练、微调或 test-time adaptation。**
3. **8 个 prompt 包含 `"background"`，完整 Fold0 之前冻结。**
4. **SAM3 internal 0~7 必须转换为 AIC Official prediction ID 1~8，GT 0 仅作 Ignore。**
5. **不要为了保存 1399×8 全量 score maps 把磁盘打满；默认只保留固定样本 score maps，完整 Fold0 边推理边累计官方指标。**

现在开始执行。
