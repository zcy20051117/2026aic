# Codex Task — YOLO26l-sem 原始预训练权重 Zero-shot Evaluation v1

## 目标

在当前 AIC 无人机低空航拍语义分割项目中，对 **未经过本项目任何微调的官方 `yolo26l-sem.pt`** 做一次零样本 / 直接迁移评估，用来回答：

> 原始 Cityscapes 预训练的 YOLO26l-sem 在我们的 UAV 语义分割数据上，不经过训练时能做到什么程度？

本任务只做推理和评估：

- 不训练
- 不微调
- 不 resume
- 不修改任何模型权重
- 不修改官方 Train / Val / Test1 数据
- 不重新划分 split
- 不使用 Test1 ground truth
- 不生成正式 submission

请优先利用你此前已经掌握的 AIC 项目上下文、服务器上的真实目录、已有 split v1、正式 evaluator 和原始 pretrained checkpoint，自行确认路径，不要机械依赖本 Prompt 中的示例路径。

---

## 一、非常重要：评估对象

本次必须使用：

**原始官方预训练 `yolo26l-sem.pt`**

而不是：

- `best.pt`
- `last.pt`
- 任何经过 AIC 数据微调的模型

当前 fine-tuned Baseline v1 的结果只作为参考：

- Fold0 mIoU ≈ 0.80734
- best epoch = 63

本次 Zero-shot 结果不能覆盖或修改任何 Baseline v1 文件。

---

## 二、不要把无标签 Test1 当成评分集

为了得到可比较的 Zero-shot mIoU，本次正式评估必须使用：

**固定 Fold0 Validation，1399 张**

原因：

- Fold0 有官方 GT mask，可以计算官方 mIoU；
- Test1 目前没有 ground truth，无法计算真实 mIoU；
- Test1 暂时不要做正式预测或 submission。

如果需要确认推理代码能读取 Test1，可以做极少量 smoke test，但不是本任务正式结果，也不要生成 500 张正式 Test1 prediction。

---

## 三、在 code 下新建独立 zero 目录

在服务器当前：

`/root/autodl-tmp/aic/code`

下新建：

```text
zero/
├── evaluate_yolo26l_pretrained_zero.py
├── inspect_pretrained_classes.py
├── zero_class_mapping.yaml
├── README.md
└── outputs/
    └── yolo26l_sem_pretrained_zero_v1/
```

Zero-shot 代码和结果必须与：

- train/
- inference/
- Baseline v1 outputs

完全隔离。

不要修改已经冻结的 Baseline v1 代码。

---

## 四、首先检查原始 pretrained checkpoint

找到当前项目中保存的原始：

`yolo26l-sem.pt`

优先使用此前 Baseline v1 使用的同一个 pretrained checkpoint。

记录：

- 实际路径
- SHA-256
- Ultralytics version
- task
- 参数量
- 原始 class names

必须实际加载模型并打印：

```python
model.names
```

确认它确实是 Cityscapes 19 类语义分割 checkpoint。

当前官方 Cityscapes 预期类别包括：

- road
- sidewalk
- building
- wall
- fence
- pole
- traffic light
- traffic sign
- vegetation
- terrain
- sky
- person
- rider
- car
- truck
- bus
- train
- motorcycle
- bicycle

但不要仅相信 Prompt，必须以当前 checkpoint 的真实 `model.names` 为准。

---

## 五、Zero-shot 的核心限制：类别体系不同

AIC 官方有效类别：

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

而原始 YOLO26l-sem 是 Cityscapes 19 类。

因此，这次并不是一个真正“所有 8 类都原生可识别”的 zero-shot semantic model。

必须在报告中明确说明：

> 原始 Cityscapes checkpoint 缺少 Water、Barren、Agricultural 等 AIC 类别，因此这次实验主要衡量直接 domain transfer 和共有类别的零样本迁移能力，不能单凭总 mIoU 判断 YOLO26 架构微调后的潜力。

不要伪造不存在的类别能力。

---

## 六、建立透明、保守、固定的 Source → Target 映射

创建：

`zero_class_mapping.yaml`

映射必须在运行前固定，并写入 README。

建议先按下列保守规则实现，除非 checkpoint 实际 class names 不同：

### 直接对应

```text
Cityscapes building    → AIC Building
Cityscapes road        → AIC Road
Cityscapes vegetation  → AIC Vegetation
```

### Vehicle 合并

以下 Cityscapes 类统一映射为 AIC Vehicle：

```text
car
truck
bus
train
motorcycle
bicycle
```

是否将 rider/person 映射为 Vehicle：
**默认不要。**

除非你能从赛题标签定义或已有数据明确证明合理，否则：

```text
person
rider
```

应归到 Background。

### Background

所有无法明确对应 AIC 前景类别的 Cityscapes 类：

```text
sidewalk
wall
fence
pole
traffic light
traffic sign
terrain
sky
person
rider
```

统一映射为 AIC Background。

### 无法 zero-shot 表达的 AIC 类

原 Cityscapes checkpoint没有直接对应：

```text
Water
Barren
Agricultural
```

因此这些 AIC 类在本实验中没有 source class。

不要人工把：

```text
terrain → Barren
vegetation → Agricultural
```

之类强行映射，除非你另外单独建立“宽松映射实验”。

本次 v1 使用**保守映射**。

---

## 七、重要：这会导致部分 AIC 类理论上无法被预测

由于 Water / Barren / Agricultural 没有直接 source class：

- 它们的预测像素数可能为 0；
- 对应 IoU 可能为 0。

这是实验本身的合理结果，不是代码 bug。

报告必须同时给出两组指标：

### A. Official 8-class mIoU

严格按照比赛：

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

八类平均。

这个数字可以和 fine-tuned YOLO Baseline 80.734% 在“官方指标形式”上对比，但要明确类空间不匹配。

### B. Shared-class mIoU

只对真正有明确语义映射的共有类别计算：

```text
Building
Road
Vegetation
Vehicle
```

如果 Background 采用“其他全部归背景”的规则，也可以单独报告：

```text
Background + 4 shared foreground classes
```

但不要把它和官方比赛 mIoU 混淆。

目的：

> 看原始 pretrained features 对共有类别的直接迁移能力到底怎么样。

---

## 八、使用固定 Fold0

严格使用当前：

- split v1
- Fold0
- 1399 张 Validation

不要重新 random split。

检查：

- Val count = 1399
- split SHA 与当前正式 v1 一致
- GT mask 使用 Official ID 0~8
- GT Ignore=0 不参与指标

---

## 九、推理设置

Zero-shot 正式评估：

```text
model = 原始 yolo26l-sem.pt
imgsz = 1024
device = 0
single model
single scale
TTA = False
augment = False
```

优先与现有 fine-tuned Baseline evaluator 保持一致。

不要：

- 训练
- 更新权重
- optimizer
- backward
- test-time adaptation
- pseudo label
- calibration using Fold0 GT

推理应使用：

`torch.inference_mode()` / 等价 inference mode。

---

## 十、输出类别映射

原始 YOLO semantic prediction：

```text
Cityscapes ID 0~18
```

经过固定 mapping 转为：

```text
AIC Official ID 1~8
```

注意：

AIC GT 的 Ignore=0：

- 只在 metric 中排除；
- prediction 不主动生成 Ignore。

最终每张 prediction 保持：

```text
1024×1024
AIC official IDs
```

---

## 十一、复用现有官方 evaluator

不要重新发明一套比赛指标。

优先复用当前 AIC 项目已经独立验收过的 official evaluator：

- GT Ignore=0 排除
- 8 类 confusion matrix
- per-class IoU
- mIoU
- pixel accuracy

如果必须包装新的 class mapping，也应该在 mapping 后直接调用现有 evaluator。

---

## 十二、输出正式结果

保存到：

```text
code/zero/outputs/yolo26l_sem_pretrained_zero_v1/
```

至少包含：

```text
metrics.json
per_class_iou.csv
confusion_matrix.csv
confusion_matrix.png
zero_class_mapping_resolved.yaml
per_image_metrics.csv
ZERO_SHOT_REPORT.md
```

如果实现简单，可保存少量可视化：

```text
samples/
```

不要保存全部 1399 张 prediction，除非确有分析需要。

---

## 十三、需要报告的指标

必须输出：

### Official AIC Metrics

```text
Background IoU
Building IoU
Road IoU
Water IoU
Barren IoU
Vegetation IoU
Agricultural IoU
Vehicle IoU
Official 8-class mIoU
Pixel Accuracy
```

### Shared-class Metrics

明确报告：

```text
Building IoU
Road IoU
Vegetation IoU
Vehicle IoU
Shared foreground mIoU
```

可选额外：

```text
Background + shared classes mIoU
```

但必须命名清楚，不得伪装成官方 mIoU。

---

## 十四、和 Fine-tuned Baseline 做对照

报告中加入：

```text
Pretrained Zero-shot
vs
Fine-tuned Baseline v1
```

Fine-tuned baseline 当前正式记录约：

```text
mIoU = 0.80734
Background = 0.7621
Building = 0.8790
Road = 0.8613
Water = 0.9002
Barren = 0.5058
Vegetation = 0.9060
Agricultural = 0.7810
Vehicle = 0.8633
```

实际值优先从服务器正式 `best_metrics.json` 读取，而不是直接复制 Prompt。

生成对比表：

```text
Class | Zero-shot IoU | Fine-tuned IoU | Delta
```

特别观察：

- Building
- Road
- Vegetation
- Vehicle

这些存在明确 Cityscapes source mapping 的类别。

---

## 十五、速度与显存

记录：

- batch
- total inference time
- ms/image
- peak GPU memory
- imgsz
- model params

用于后续与 DINO / SAM / SAN zero-shot 路线横向比较。

---

## 十六、先做小规模 smoke test

正式跑 1399 张之前：

先固定跑 8~16 张 Fold0。

确认：

- 模型加载正确
- source class IDs 正确
- mapping 正确
- 输出尺寸正确
- evaluator 正常
- Water/Barren/Agricultural 没有被伪造 source class
- 无训练行为

Smoke test 通过后，再跑完整 1399 张。

---

## 十七、正式结果的解释边界

`ZERO_SHOT_REPORT.md` 必须明确：

### 能说明什么

- Cityscapes pretrained YOLO26l-sem 对 UAV 场景共有语义类别的直接迁移能力；
- 在完全不使用 AIC 训练数据更新模型时的原始表现；
- fine-tuning 对共有类别到底带来了多少提升。

### 不能说明什么

不能因为 Water / Barren / Agricultural IoU 很低或为 0，就直接得出：

> YOLO26 不适合这些类别。

因为原始 Cityscapes class vocabulary 中根本没有它们。

也不能把这个 zero-shot 结果与 SAN / SAM3 这类真正 open-vocabulary 模型做完全公平的直接比较。

这是：

**closed-vocabulary pretrained transfer baseline**

而不是严格意义上的 open-vocabulary zero-shot segmentation。

---

## 十八、不要跑正式 Test1

本任务正式结果只跑 Fold0。

Test1 当前不能提交，也没有 GT。

默认：

```text
Test1 inference executed = NO
```

如果你为了测试代码接口只跑 1~2 张 Test1：

- 不保存正式全量结果；
- 不产生 submission；
- 不把它写成实验得分。

---

## 十九、禁止事项

本任务禁止：

- 训练
- 微调
- resume
- backward
- optimizer
- 修改 yolo26l-sem.pt
- 修改 best.pt
- 使用 fine-tuned best.pt 作为 zero-shot 模型
- 根据 Fold0 GT 调 mapping
- 根据 Fold0 分数反复修改 mapping
- 下载额外训练数据
- 修改 split
- 修改官方 mask
- 正式跑 Test1 500 张
- 生成 submission.zip

---

## 二十、最终汇报

完成后告诉我：

### Model

```text
checkpoint:
checkpoint SHA:
source task:
source dataset:
source classes:
params:
```

### Mapping

逐项列出：

```text
Cityscapes source class
→
AIC target class
```

并明确：

```text
AIC classes with no direct source class:
Water
Barren
Agricultural
```

如果实际结论不同，以 checkpoint 真实 class names 为准。

### Evaluation

```text
Val images:
imgsz:
batch:
peak GPU memory:
inference time:
ms/image:
```

### Official AIC IoU

八类全部打印。

### Official mIoU

打印。

### Shared-class mIoU

打印。

### Fine-tuned Comparison

和 Baseline v1 做逐类对照。

### Interpretation

明确区分：

- closed-vocabulary class mismatch
- domain shift
- fine-tuning gain

不要把三者混为一谈。

### Safety

必须确认：

```text
Training executed: NO
Weights modified: NO
Test1 full inference executed: NO
Official dataset modified: NO
Split modified: NO
```

现在开始。
