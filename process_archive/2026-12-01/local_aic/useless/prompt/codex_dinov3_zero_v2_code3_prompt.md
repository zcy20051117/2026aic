# Codex CLI Task — DINOv3 ViT-L/16 Zero-Training Evaluation v2

## 0. 本次任务目标

继续处理 AIC 无人机低空航拍图像语义分割项目。

本次任务只做：

**DINOv3 ViT-L/16 LVD-1689M 的零训练 / 零样本语义分割性能测试。**

不要训练，不要微调，不要新增可训练 head，不要修改任何权重。

正式评估对象：

- DINOv3 ViT-L/16 LVD-1689M
- Meta 官方 DINOv3 代码库
- 如果官方仓库提供可直接运行的 zero-shot segmentation 路线，则严格按照官方实现完成
- 固定 Fold0 Validation，共 1399 张
- 输出 AIC 官方 8 个有效类别的 IoU 和 mIoU

本次目的：

> 先看 DINOv3 在完全不使用 AIC 训练数据更新参数时的原始语义分割能力，再决定后续是否值得进行 Frozen Probe、Partial Fine-tuning 或 Full Fine-tuning。

---

# 1. 必须结合你此前的项目记忆

你此前已经参与了本 AIC 项目的：

- Dataset Audit
- 固定 5-fold 划分
- YOLO26l-sem Baseline v1
- 官方 mIoU evaluator
- Ignore 处理
- Test1 输出规范
- 服务器环境配置

请优先结合你已有的项目上下文和服务器真实文件来工作。

不要重新设计 split。
不要重新定义类别。
不要猜评分标准。
不要重复做已经验证完成的数据审计。

如果记忆与服务器真实文件冲突，以服务器真实文件为准，并在报告中说明。

---

# 2. 当前服务器 DINOv3 工作目录

DINOv3 相关工作全部位于：

```text
/root/autodl-tmp/aic/code3
```

当前约定结构：

```text
/root/autodl-tmp/aic/code3/
├── models/
│   ├── dinov3/
│   │   └── DINOv3 模型权重及相关模型文件
│   │
│   └── dinov3-main/
│       └── Meta 官方 DINOv3 GitHub 代码库
│
└── zero/
    └── 本次所有零样本代码、配置、日志和输出
```

其中：

```text
/root/autodl-tmp/aic/code3/models/dinov3
```

存放模型权重。

```text
/root/autodl-tmp/aic/code3/models/dinov3-main
```

存放官方代码库。

```text
/root/autodl-tmp/aic/code3/zero
```

是本次唯一允许新增 zero-shot 代码和结果的位置。

不要再创建：

```text
code_dino/
code2/
code/zero/
```

本次统一使用：

```text
/root/autodl-tmp/aic/code3/zero
```

---

# 3. 不要移动现有模型和官方代码库

不要把：

```text
models/dinov3
models/dinov3-main
```

复制或移动到 zero。

zero 中的程序通过路径引用：

```text
../models/dinov3
../models/dinov3-main
```

或解析后的绝对路径访问。

不要修改 Meta 官方仓库源码，除非确实无法完成 zero-shot 适配。

优先：

- import 官方代码
- wrapper / adapter
- 独立 evaluator

如果必须修改官方源码：

1. 不直接覆盖原文件；
2. 优先通过项目内 wrapper/subclass；
3. 若确实必须 patch，保存 diff 并在报告说明。

---

# 4. 首先核验模型和官方代码库

开始写 zero-shot 代码前，先检查：

```text
/root/autodl-tmp/aic/code3/models/dinov3
/root/autodl-tmp/aic/code3/models/dinov3-main
```

必须确认：

## 模型

目标模型：

```text
facebook/dinov3-vitl16-pretrain-lvd1689m
```

确认：

- ViT-L/16
- LVD-1689M
- patch size = 16
- 约 300M 参数
- embedding dim = 1024
- 模型文件完整
- 能够成功 load
- SHA-256 记录

## 官方仓库

检查：

```text
README.md
pyproject.toml
dinov3/
notebooks/
```

重点阅读官方 README 中：

- DINOv3 backbone 使用方式
- dense feature
- semantic segmentation
- pretrained heads
- zero-shot / DINO.txt（如果当前仓库版本存在）
- segmentation inference/evaluation

并检查实际存在的：

```text
notebooks/dinotxt_segmentation_inference.ipynb
dinov3/hub/dinotxt.py
```

如果文件不存在，不要假设存在。

以服务器当前官方仓库为准。

---

# 5. 非常重要：不要伪造“零样本语义分割”

裸 DINOv3 backbone 本身是：

```text
image feature extraction backbone
```

而不是天然的 AIC 8-class semantic classifier。

因此：

- 如果 Meta 官方仓库当前版本提供可直接运行的官方 zero-shot segmentation 路线，并且所需官方预训练组件能够正常加载，则使用它；
- 如果当前下载内容只能做 feature extraction，而没有可用的官方 zero-shot semantic segmentation pipeline，则不要自己训练一个 head 后仍称为 zero-shot；
- 不允许为了得到 mIoU 而偷偷训练 Linear Head；
- 不允许根据 Fold0 GT 学 prototype/classifier；
- 不允许用 AIC Train 创建类别中心。

如果真正 zero-shot semantic segmentation 无法成立：

应停止正式 1399 张评分流程，并明确报告：

```text
DINOv3 backbone can be loaded,
but current official artifacts do not provide a directly runnable
8-class zero-training semantic segmentation path.
```

同时可以完成 feature extraction smoke test，但不能伪造官方 mIoU。

---

# 6. 如果官方仓库支持 DINO.txt Zero-shot

如果当前服务器上的 Meta 官方代码明确提供：

```text
DINO.txt zero-shot segmentation
```

则优先严格复用官方 loader 和官方 inference 实现。

不要自己重新实现核心模型。

第一版 class names 固定为：

```python
CLASS_NAMES = (
    "background",
    "building",
    "road",
    "water",
    "barren land",
    "vegetation",
    "agricultural land",
    "vehicle",
)
```

不要在看到 Fold0 结果后修改 prompt。

如果官方 notebook 已提供 prompt templates：

直接复用官方 templates。

不要第一轮做 prompt engineering。

---

# 7. AIC 官方输入规则

请结合你此前项目上下文和服务器真实数据确认。

正式训练/验证图像：

```text
RGB
1024 × 1024
```

训练 mask：

```text
单通道
1024 × 1024
Official ID = 0~8
```

类别固定：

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

本次 Validation 仍使用固定：

```text
Fold0
1399 images
```

禁止重新划分。

---

# 8. AIC 官方评分标准

本比赛使用：

```text
mIoU
Mean Intersection over Union
```

Ignore 类不参与计算。

有效评分类别共 8 类：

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

对于每类：

```text
IoU = TP / (TP + FP + FN)
```

最终：

```text
mIoU = 8 个有效类别 IoU 的算术平均
```

GT：

```text
Official ID 0 = Ignore
```

必须完全排除。

不要以：

- pixel accuracy
- loss
- 某一个类别
- foreground-only average

代替官方 mIoU。

Pixel Accuracy 可以辅助报告，但不是官方主评分。

---

# 9. 内部标签映射

如果 zero-shot model 的输出类别按以下顺序：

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

则 GT 转换：

```text
Official 0 -> 255 Ignore
Official 1 -> 0
Official 2 -> 1
Official 3 -> 2
Official 4 -> 3
Official 5 -> 4
Official 6 -> 5
Official 7 -> 6
Official 8 -> 7
```

不要修改官方 mask。

只在 dataloader/evaluator 内存中映射。

---

# 10. 正式评估对象只能是 Fold0，不是 Test1

本次为了得到真实分数：

```text
只跑 Fold0 1399 张
```

不要跑 Test1 正式全量推理。

原因：

Test1 无 GT，目前系统也暂不能提交。

本次：

```text
Test1 full inference = NO
Submission = NO
```

---

# 11. zero 目录内部建议结构

所有本次新增内容放：

```text
/root/autodl-tmp/aic/code3/zero
```

建议：

```text
zero/
├── evaluate_zero.py
├── aic_dataset.py
├── config.yaml
├── README.md
├── logs/
└── outputs/
    └── dinov3_vitl16_zero_v1/
        ├── metrics.json
        ├── per_class_iou.csv
        ├── confusion_matrix.csv
        ├── confusion_matrix.png
        ├── per_image_metrics.csv
        ├── runtime.json
        ├── model_info.json
        ├── resolved_config.yaml
        ├── ZERO_SHOT_REPORT.md
        └── samples/
```

如果实际代码结构需要少量调整，可以调整。

但不要向：

```text
models/
dinov3-main/
```

写入实验输出。

---

# 12. 先做环境检查

服务器此前主要环境大致为：

```text
Ubuntu 22.04
Python 3.12.x
PyTorch 2.8.x + CUDA 12.8
GPU RTX 4080 SUPER / ~32 GiB VRAM
```

但必须实际检查：

```bash
nvidia-smi
python --version
python -c "import torch; ..."
```

DINOv3 官方 README / pyproject 是唯一依赖依据。

不要无意义重装：

- PyTorch
- CUDA

如果缺少库，只安装实际缺失依赖。

所有新 cache 尽量定向：

```text
/root/autodl-tmp/aic/code3/.cache
```

或 code3 内其他数据盘目录。

不要填满系统盘。

---

# 13. Smoke Test

正式跑 1399 张之前：

先用 Fold0 固定 8~16 张做 smoke test。

检查：

1. 模型成功 load。
2. 所有官方 zero-shot 必需组件成功 load。
3. image preprocessing 正确。
4. 输入尺寸和官方 inference protocol 正确。
5. 输出 logits / prediction shape 合理。
6. prediction 可恢复到 1024×1024。
7. GT Ignore 正确排除。
8. 8 类 confusion matrix 正常。
9. 无 NaN/Inf。
10. GPU 无 OOM。
11. 没有 optimizer。
12. 没有 backward。
13. 没有任何 parameter.requires_grad 参与更新。

Smoke PASS 后才进入完整 Fold0。

---

# 14. 推理 protocol

第一版优先遵循当前官方 zero-shot notebook / README 默认 protocol。

不要根据 Fold0 得分调参数。

如果官方 DINO.txt notebook使用：

```text
resize short side
slide window
stride
ImageNet normalization
prompt template ensemble
```

全部按当前官方实现复现。

在：

```text
resolved_config.yaml
```

记录实际：

- resize
- crop/window
- stride
- interpolation
- normalization
- prompt templates
- batch
- device

如果官方默认与本 Prompt 历史描述不同：

以服务器上的当前官方代码为准。

---

# 15. 完整 Fold0 评估

完整跑：

```text
1399 validation images
```

要求：

```python
model.eval()
torch.inference_mode()
```

禁止参数更新。

得到每张图：

```text
1024×1024
8-class semantic prediction
```

如果官方 pipeline 输出分辨率较低：

严格按照官方 inference 逻辑恢复到 GT 1024×1024 后再算指标。

不要使用 GT 引导 resize / crop / prompt / postprocess。

---

# 16. 必须输出官方完整指标

至少：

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

保存：

```text
metrics.json
per_class_iou.csv
confusion_matrix.csv
confusion_matrix.png
```

并确保：

```text
mean(per_class_iou) == reported mIoU
```

在合理浮点误差内成立。

---

# 17. 记录逐图片结果

生成：

```text
per_image_metrics.csv
```

至少包含：

```text
filename
mean_iou_present_classes（如合理）
pixel_accuracy
```

如果容易实现，可以保存各类别逐图 IoU。

不要因为分析需求保存全部原始 logits，避免无意义占空间。

---

# 18. 保存少量可视化

固定 seed，从 Fold0 选择约 24~40 张：

```text
Original
GT
Prediction
```

尽量涵盖：

- Background
- Building
- Road
- Water
- Barren
- Vegetation
- Agricultural
- Vehicle

所有图片保存到：

```text
zero/outputs/dinov3_vitl16_zero_v1/samples/
```

不要根据这些可视化修改第一版 prompt 后重新报最好成绩。

---

# 19. 记录运行速度和显存

输出：

```text
total elapsed time
seconds/image
images/second
peak GPU memory
model parameters
input protocol
```

记录到：

```text
runtime.json
```

注意：

如果使用 sliding-window，
速度按：

```text
每张原始 1024×1024 AIC image
```

统计。

不要按 crop 数量计算 images/sec。

---

# 20. 与 YOLO Baseline 做参考对比

请结合你之前的项目记忆，并读取服务器真实：

```text
YOLO26l-sem Baseline v1 best_metrics.json
```

生成对照表：

```text
Class | DINOv3 Zero-shot | YOLO26l-sem Fine-tuned
```

以及：

```text
DINO zero-shot mIoU
YOLO fine-tuned mIoU
```

必须明确：

这不是公平训练条件对比。

因为：

```text
DINO = zero training
YOLO = 使用 5597 张 AIC Train 全参数微调
```

对比目的只是：

> 判断 DINOv3 原始迁移能力以及是否值得投入微调。

---

# 21. 重点关注类别

报告中特别关注：

```text
Barren
Agricultural
Water
Road
Vehicle
```

原因来自此前 AIC 项目分析：

- Barren 是 YOLO 当前主要短板；
- Barren 小面积区域特别困难；
- Agricultural/Water 存在特殊分布特征；
- Vehicle/Road 对空间细节敏感。

但是：

不要为了让这些类别得分更好而修改第一版 zero-shot protocol。

---

# 22. ZERO_SHOT_REPORT.md

自动生成：

```text
ZERO_SHOT_REPORT.md
```

至少包含：

## Model Identity

- DINOv3 model
- architecture
- pretraining dataset
- checkpoint path
- SHA-256
- repo path
- repo commit（如果 Git metadata 可用）
- zero-shot extension/head identity（如果使用）

## Dataset

- split v1
- Fold0
- 1399

## Scoring

说明 AIC 官方：

```text
8-class mIoU
Ignore excluded
```

## Protocol

实际：

- class names
- prompt templates
- resize
- slide / whole
- crop/window
- stride
- normalization

## Metrics

8 类 IoU + mIoU + Pixel Accuracy。

## Runtime

推理速度、显存。

## YOLO Reference

读取真实 YOLO Baseline 结果。

## Interpretation

明确回答：

1. 零训练整体结果怎样？
2. 哪些类别天然表现较好？
3. 哪些类别明显较差？
4. Barren 表现如何？
5. 小结构类别是否明显吃亏？
6. 是否值得继续：
   - Frozen Linear Probe
   - Partial Fine-tuning
   - Full Fine-tuning

必须区分：

- 程序直接统计事实；
- 模型表现推断；
- 尚不能证明的原因。

---

# 23. 如果无法得到真正 zero-shot 8-class prediction

如果检查官方 README / repo 后发现：

当前已经下载的官方内容不能直接得到 zero-training semantic prediction，

不要：

- 临时训练 Linear Head；
- 用 GT 学 prototype；
- 写 heuristic classifier；
- 把 unsupervised cluster 强行映射到8类。

应停止正式评分，并生成：

```text
ZERO_SHOT_FEASIBILITY_REPORT.md
```

明确写：

- 当前 backbone 可以做什么；
- 为什么无法直接产生 AIC 8 类 mask；
- 官方 repo 中缺少/未加载的是哪条路径；
- 下一步是官方 zero-shot extension，还是 Frozen Linear Probe。

这比生成一个假的 mIoU 更重要。

---

# 24. 禁止事项

本任务严格禁止：

- AIC Train 训练
- 线性 probe
- fine-tune
- partial FT
- full FT
- LoRA
- optimizer
- backward
- prototype learning
- GT-guided prompt tuning
- GT-guided threshold tuning
- 根据 Fold0 结果反复调 prompt
- Test1 正式推理
- submission
- pseudo label
- ensemble
- 修改官方数据
- 修改 split v1
- 修改 YOLO baseline
- 覆盖 models/dinov3 中原始权重
- 随意修改 dinov3-main 官方源码

---

# 25. 最终验收

完成后必须检查：

- 正确使用目标 ViT-L/16 LVD1689M。
- 使用固定 Fold0 = 1399。
- Zero training。
- 无 optimizer。
- 无 backward。
- 模型权重 SHA 前后不变。
- split SHA 前后不变。
- Official dataset 未修改。
- Test1 未全量推理。
- 8 类 IoU 可重算 mIoU。
- confusion matrix 可对账。
- 输出文件可读。
- sample 可视化可打开。

---

# 26. 最终向我汇报

最终报告格式：

## Resolved Paths

```text
code3:
model weights:
official repo:
zero workspace:
Fold0:
```

## Model

```text
Model:
Architecture:
Pretraining:
Params:
Checkpoint SHA:
Zero-shot method:
```

## Environment

```text
GPU:
VRAM:
Python:
PyTorch:
CUDA:
```

## AIC Protocol

```text
Val images:
Input:
Class names:
Ignore:
Scoring:
Inference mode:
Resize:
Window:
Stride:
```

## Metrics

```text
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
```

## Runtime

```text
Total:
sec/image:
images/sec:
Peak VRAM:
```

## YOLO Reference

读取服务器真实 Baseline v1：

```text
YOLO mIoU:
YOLO per-class IoU:
```

## Conclusion

回答：

- DINOv3 zero-shot 是否具有值得继续开发的能力？
- 哪些类表现最有潜力？
- Barren 相比 YOLO 如何？
- 是否建议下一步做 Frozen Linear Probe？
- 是否值得进一步 Partial/Full Fine-tuning？

## Safety

必须明确：

```text
Training executed: NO
Backward executed: NO
Weights modified: NO
Test1 full inference: NO
Official dataset modified: NO
Split modified: NO
YOLO baseline modified: NO
```

现在开始。

第一步不是直接跑 1399 张，而是：

1. 检查 `code3/models/dinov3`
2. 检查 `code3/models/dinov3-main`
3. 阅读官方 README / zero-shot 相关源码
4. 明确当前官方 zero-training semantic segmentation 路径
5. 在 `code3/zero` 中完成 smoke test
6. Smoke PASS 后再运行 Fold0 全量评估
