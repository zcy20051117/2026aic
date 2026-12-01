# DINOv3 + YOLO26l-sem 双 Encoder 语义分割融合方案讨论文档

> **用途**：交给 Codex CLI 阅读真实项目代码后，评估双 Encoder 融合方案的可行性、接口设计、风险和实验计划。
>
> **边界**：本文是设计讨论文档，不授权直接修改训练代码。请先检查真实仓库、配置、模型定义和权重，再提出方案。不要仅凭本文猜测层索引、通道数、预处理方式或模型接口。

## 1. 目标与核心构想

拟探索一套遥感图像语义分割架构：

- **Encoder A：DINOv3 ViT-L/16**，使用已有预训练权重。
- **Encoder B：YOLO26l-sem Backbone**，使用已在当前遥感数据上训练过的 YOLO26l-sem 权重初始化。
- **特征融合**：从两套 Encoder 提取中间特征，进行空间尺寸对齐、通道投影和加权融合。
- **Decoder**：使用 Mask2Former 作为统一语义分割解码器。
- **初始训练**：冻结两个 Encoder，训练 Adapter、融合模块、Mask2Former Pixel Decoder、Transformer Decoder 及类别/掩码预测相关模块。
- **后续可选**：基线有效后，再单独测试选择性解冻 YOLO 深层。
- **核心指标**：Fold0 验证集 mIoU、Barren land（荒地）IoU；同时记录每类 IoU、训练耗时、验证耗时、峰值显存和参数量。

概念结构：

```text
                         RGB image (1024×1024×3)
                                   |
                    +--------------+--------------+
                    |                             |
              DINOv3 ViT-L/16              YOLO26l-sem Backbone
              pretrained weights          trained remote-sensing weights
                    |                             |
        intermediate Transformer features     multi-stage CNN features
                    |                             |
        DINO feature adapter / pyramid       YOLO feature adapter
                    |                             |
                    +--------------+--------------+
                                   |
                      Multi-scale feature fusion
                    (alignment + projection + weighting)
                                   |
                         Mask2Former Decoder
                    (Pixel Decoder + Transformer Decoder)
                                   |
                      8-class semantic segmentation
```

这是待验证的新架构，不代表现有模型已经可以直接这样连接。

## 2. 项目背景与已知条件

### 2.1 数据集和任务

- 任务：遥感图像**语义分割**，不是实例分割。
- 输入：RGB，1024×1024。
- mask：单通道标签。
- 8 类：background、building、road、water、barren land、vegetation、agricultural land、vehicle。
- 存在 ignore 标签；ignore 像素不得参与训练损失，也不得计入评估指标。具体 ignore ID、标签映射和实现方式必须从现有代码核实。
- 训练图像/mask 约 6,996 对。
- 固定 5-fold 划分，seed=42。
- 常用验证集为 Fold0，约 1,399 张。
- 主要关注 mIoU 与 Barren IoU。
- 训练和评估输入分辨率原则上保持 1024×1024，确保与已有基线公平比较。

### 2.2 环境记录

- AutoDL Ubuntu 22.04.5。
- GPU：RTX 4080 SUPER，约 32 GiB 显存。
- PyTorch 2.8.0 + CUDA 12.8（以当前真实环境为准）。
- 双 Encoder + Mask2Former 会增加前向计算和显存需求。必须实测 batch size、训练速度、验证速度和峰值显存，不能直接假设旧配置可用。

### 2.3 历史项目路径（必须核实）

历史记录包含：
- YOLO 项目：`/root/autodl-tmp/aic/code`
- DINOv3 项目：`/root/autodl-tmp/aic/code3`
- InternImage 相关分支：`/root/autodl-tmp/aic/code4`

这些路径和内容可能变化。先确认用户当前要求分析的实际目录、代码版本、配置文件和权重文件。如果 Codex 当前环境无法访问服务器，应明确说明访问限制并请求可用的项目目录/文件，不得猜测 SSH 凭据。

## 3. 已有基线信息（历史记录，需复核）

### 3.1 YOLO26l-sem

历史记录：
- Ultralytics 版本：8.4.143。
- 曾以 Cityscapes 预训练 YOLO26l-sem 权重为初始化进行全量微调。
- 训练集约 5,597 张，Fold0 验证集约 1,399 张。
- 历史验证 mIoU：约 0.807343。
- 历史 Barren IoU：约 0.5059；Precision 约 0.7061，Recall 约 0.6409。
- 历史权重路径：`/root/autodl-tmp/aic/code/outputs/train/yolo26l_sem_baseline_v1/weights/best.pt`

这些数值和路径都是历史记录，Codex 必须检查文件是否存在、配置是否匹配、指标来自哪个版本。不要将历史值视为当前环境自动成立的事实。

新方案计划使用 YOLO 的已训练 Backbone 作为 Encoder，而不是把完整 YOLO 原 Neck 和 SemanticSegment Head 再串到 Mask2Former 后面。应依据实际模型 YAML/计算图区分 Backbone、原 Neck 和原语义分割头的边界。

### 3.2 DINOv3 + Mask2Former

历史记录：
- Backbone：`facebook/dinov3-vitl16-pretrain-lvd1689m`，ViT-L/16。
- 常见配置：24 个 Transformer Blocks、embedding dimension 1024、16 个 attention heads；以本地模型配置和 checkpoint 为准。
- 1024×1024 输入经过 16×16 patch embedding 后，空间 Token 网格通常为 64×64。
- 历史 v5 方案提取 Transformer block 索引 `[4, 11, 17, 23]` 的中间特征；实际索引约定、hook/forward 实现需核实。
- 历史 v5 并非把四层输出直接当成四种不同分辨率。四层输出原本均为 64×64 网格；空间先验模块构建多尺度特征，Adapter 将 DINO 信息注入不同尺度。
- 之前采用冻结 DINO Backbone、训练后续模块的策略。
- Mask2Former 由 Pixel Decoder、Transformer Decoder 和类别/掩码预测机制等组成。当前任务是语义分割，最终要得到像素级类别，不要误把实例 ID 当作类别标签。

不要假定历史代码、配置和权重目前仍是最新版本。应优先读取真实文件。


## 4. 对两个 Encoder 的结构理解

### 4.1 DINOv3 ViT-L/16

典型数据流：
1. 输入 RGB。
2. Patch Embedding 将 16×16 图像块投影为 Token。
3. 1024×1024 输入对应约 64×64 个空间 Token。
4. Token 经过 Transformer Blocks；Self-Attention 让空间 Token 交换上下文信息。
5. 从选定的中间层（历史方案为 `[4, 11, 17, 23]`）取特征。
6. 使用项目已有的 Adapter / spatial prior / pyramid 形成适合密集预测的多尺度特征。

注意：
- Transformer Blocks 之间通常不像 CNN 那样逐层下采样空间分辨率。
- 多层输出具有不同的语义深度，但不天然具有不同的空间尺寸。
- 即使两张特征图同为 64×64，也不能直接相加；还需检查通道、数值分布、归一化和空间对齐。

### 4.2 YOLO26l-sem Backbone

典型 YOLO26 结构可能包含卷积下采样、C3k2、SPPF、C2PSA 等模块；实际模块和层序必须以当前 Ultralytics 版本、模型 YAML 和模型图为准。

典型数据流：
1. 输入 RGB。
2. CNN Backbone 逐步下采样，生成不同空间分辨率的特征。
3. 深层模块增强较大感受野和高层语义表达。
4. 完整 YOLO 语义分割模型还包含原 Neck（上采样、跨层连接、拼接、卷积）和 SemanticSegment Head。
5. 新方案拟保留已训练的 Backbone 特征提取部分，重新设计跨 Encoder 融合，并用 Mask2Former 替换原 YOLO 语义分割预测路径。

建议评估 P3/8、P4/16、P5/32 等阶段特征，但必须通过真实 forward hook/模型图确认层索引、通道数和输出形状。不能只凭通用 YAML 或模型名称猜测。

## 5. 推荐架构与融合设计

### 5.1 第一版：冻结两个 Encoder

初始可训练模块：
- DINO Adapter / spatial prior；
- YOLO Adapter；
- 多尺度融合模块；
- Mask2Former Pixel Decoder；
- Mask2Former Transformer Decoder；
- 类别与 mask 预测相关模块。

初始冻结：
- DINOv3 Backbone；
- YOLO26l-sem Backbone。

冻结 Backbone 仍需要前向计算，但不需要对其参数计算梯度。请检查 `requires_grad`、模型 `train()/eval()` 状态、归一化层行为和不必要的计算图是否正确。

### 5.2 YOLO 多尺度特征候选

| 候选尺度 | 1024 输入时的典型尺寸 | 设计侧重点 |
|---|---:|---|
| P3/8 | 128×128 | 较细空间结构、边缘、车辆等较小目标 |
| P4/16 | 64×64 | 中尺度地物和局部结构 |
| P5/32 | 32×32 | 高层语义和大范围上下文 |

这些尺寸是典型预期，不是已确认的当前模型输出。必须从真实模型中打印/捕获张量形状确认。

### 5.3 DINO 多尺度特征

优先检查并复用现有 DINOv3 v5 的空间先验模块和 Adapter，避免无必要重写已经验证的设计。

候选对应关系：
- 1/8：将适配后的 DINO 特征上采样到 128×128；
- 1/16：利用 64×64 特征，经通道投影后融合；
- 1/32：将适配后的 DINO 特征下采样到 32×32。

DINO 四层特征如何组合、哪层贡献给哪个尺度、是否保留原空间先验模块，均需结合代码和实验决定。上述只是一个可行起点，不是唯一正确方案。

### 5.4 特征对齐

融合前确认：
1. batch size 相同；
2. 空间尺寸 H、W 相同；
3. 相加融合时通道数相同；
4. 归一化和数值范围合理；
5. stride 和空间对齐约定一致；
6. 插值模式、`align_corners` 等设置明确。

可先用 1×1 Conv/Linear 将两侧特征投影到相同通道数，例如每尺度 256 通道；256 只是实验起始建议，需根据 Mask2Former 配置、显存和性能决定。

### 5.5 融合方案

**方案 A：Concat + Conv 基线**

```text
DINO feature ── 1×1 projection ──┐
                                ├─ Concat ─ 3×3 Conv ─ fused feature
YOLO feature ── 1×1 projection ─┘
```

优点是简单、易调试，适合作为双 Encoder 融合基线。

**方案 B：可学习加权融合**

每个尺度使用可学习权重：

\[
F_s = \alpha_s D_s + (1-\alpha_s)Y_s
\]

其中 `D_s`、`Y_s` 已经完成空间和通道适配，`alpha_s` 可通过 Sigmoid 限制在 0–1。初始建议每个尺度一个可学习标量，简单且容易解释。训练后记录权重，检查是否出现某一分支权重长期接近 0 或 1。

**后续可选：通道门控/空间门控**

只有在简单方案跑通后再考虑逐通道或逐像素动态权重。复杂门控可能增加灵活性，也可能增加优化难度和过拟合风险，应通过消融实验判断。

### 5.6 Mask2Former 输入接口

融合模块应按所选 Mask2Former 实现的要求输出多尺度特征列表，不要默认把所有尺度压成一张图。

必须核实：
- 输入特征数量；
- 各尺度通道数；
- 特征顺序；
- feature stride；
- Pixel Decoder 输入接口；
- Transformer Decoder 使用哪些特征；
- 类别预测与 mask prediction 头；
- 最终输出分辨率和上采样过程。

现有 DINOv3 + Mask2Former 项目可能已经有特定接口，融合模块必须适配真实代码。

## 6. 训练策略

### 阶段 A：冻结双 Encoder

训练 Adapter、融合模块、Mask2Former Pixel Decoder、Transformer Decoder 和相关预测模块。

目的：
- 先验证两种特征是否互补；
- 让新模块在相对稳定的特征上学习；
- 降低反向传播显存；
- 与单 Encoder 基线公平对比。

冻结并不会免除双分支前向计算成本。

### 阶段 B：选择性解冻 YOLO 深层（可选）

只有阶段 A 有收益后，再考虑解冻 YOLO 高层（例如 P5 附近模块），并为其设置比新 Decoder 更低的学习率。DINOv3 可以继续冻结。不要在第一次实验里同时解冻两个 Encoder。

### 优化器与训练细节

- 不要盲目沿用旧模型所有超参数。
- 记录各模块是否参与优化器、学习率和参数量。
- 对新 Adapter/融合模块和 Decoder 设定合理学习率。
- 若后续解冻 YOLO，使用单独参数组与较低学习率。
- 在 1024×1024 输入下实测 batch size、混合精度、每步时间和显存峰值。
- 如需 gradient accumulation，应记录实际有效 batch size。


## 7. 预处理、标签与损失

### 7.1 双分支预处理

同一原始图像可以分别进入两个 Encoder，但必须遵循各自预训练/训练流程要求的归一化与输入约定：
- DINOv3：按当前 checkpoint 对应的 preprocessing 配置；
- YOLO：按当前 YOLO 训练时实际使用的缩放、归一化和颜色通道约定。

图像和 mask 的随机几何增强必须同步。请检查 RGB/BGR、像素范围、mean/std、插值方式和数据类型。

### 7.2 标签和 Ignore

- 明确 8 类的 ID 映射。
- Ignore 像素不能计入训练损失，也不能计入 mIoU。
- 确认 Mask2Former 的 target 构建方式、类别数和 mask target 与当前数据标签一致。
- 不要误把 ignore 当成第 9 个有效类别。
- 训练和评估使用一致的 ignore 规则。

### 7.3 Loss 与荒地

第一轮先尽量沿用已有可靠损失配置，避免同时改变模型结构与 loss。
- 保留现有主语义分割损失作为基线。
- 在结构验证后再独立比较 CE + Dice、Focal 或荒地类别加权等选项。
- 记录每类 IoU，重点观察 Barren IoU，同时检查其他类别是否因加权而退化。
- 不要同时更换 Backbone、融合方式、损失函数和增强策略，否则无法归因性能变化。

## 8. 实验消融计划

建议按以下顺序实验。所有结果使用同一 Fold0 验证集、相同输入分辨率和一致的评估实现。

| 实验 | 配置 | 主要问题 |
|---|---|---|
| A | 现有 DINOv3 + Mask2Former 基线 | 作为 DINO 参照 |
| B | YOLO26l-sem Backbone + Mask2Former | YOLO Backbone 单独接入 Mask2Former 的表现 |
| C | DINO + YOLO 双 Encoder，Concat 融合 | 两种特征是否互补 |
| D | 双 Encoder + 可学习加权融合 | 学习权重是否优于简单拼接 |
| E | 最优融合结构 + 选择性解冻 YOLO 深层 | 微调 YOLO 是否进一步提升 |
| F（可选） | 更复杂的通道/空间门控 | 复杂融合是否有实际收益 |

重点对比 C 与 D，才能判断可学习加权是否有帮助。若 D 没有稳定收益，应保留更简单的 C。

每次实验至少记录：
- 代码版本/commit、配置文件和随机种子；
- 初始化权重路径及加载成功/缺失/多余键；
- trainable 参数量、总参数量；
- 输入分辨率、batch size、有效 batch size、精度模式；
- 每 epoch 训练时间、验证时间、峰值显存；
- best mIoU、best epoch、各类 IoU，特别是 Barren IoU；
- 训练曲线、checkpoint 路径和推理速度。

## 9. 主要风险与需要提前回答的问题

1. **YOLO Backbone 边界不清**：确认从完整 Ultralytics 语义分割模型中提取哪些层；避免误把原 Neck 或 SemanticSegment Head 也接入新网络。
2. **预训练权重加载不完整**：需要检查 state_dict 键、匹配率、缺失键和多余键，确认目标 Backbone 权重确实加载成功。
3. **特征尺度不匹配**：通过真实 forward hook 输出每个候选层的 shape，不能只按预期的 P3/P4/P5 假定。
4. **特征分布不同**：DINO Transformer 与 YOLO CNN 特征可能具有不同数值分布；必要时使用归一化和投影层。
5. **Decoder 接口不匹配**：确认 Mask2Former 的 Pixel Decoder 输入约定与融合输出兼容。
6. **训练显存和耗时增加**：冻结参数只减少反向传播开销，不消除两条 Encoder 的前向计算。
7. **小类性能权衡**：加权融合或 loss 可能提高荒地 IoU，却导致其他类下降；必须报告完整每类指标。
8. **数据泄露或验证集使用不当**：Fold0 只用于验证和模型选择，不得参与梯度更新；增强、采样和统计量不能错误地利用验证标签。
9. **预处理不一致**：两个分支可能需要不同归一化；同一图像的几何增强必须一致。
10. **多项改动难以归因**：先固定 loss、增强、split，只改模型结构；随后再单独研究 loss 和增强。

## 10. 给 Codex 的执行要求

请按以下顺序开展工作：

### 第一步：只读审查项目，不改代码

1. 确认实际项目根目录、代码版本、训练入口、配置文件和权重路径。
2. 找出 DINOv3 + Mask2Former v5 的 Backbone、特征提取索引、空间先验模块、Adapter、Pixel Decoder、Transformer Decoder 和类别预测实现。
3. 找出 YOLO26l-sem 的模型 YAML/模型图，标记 Backbone、Neck、SemanticSegment Head 的准确边界。
4. 检查 YOLO checkpoint 中 Backbone 权重的真实键名和加载匹配情况。
5. 找出数据预处理、mask 标签映射、ignore 规则、loss、mIoU 和 Barren IoU 计算代码。
6. 确认 Fold0 的生成方式、样本清单和 seed=42 是否与历史基线一致。
7. 输出实际特征层索引、通道数、空间尺寸、stride 和张量 dtype；如果还没有对应工具，可以提出一个只读的 shape-inspection 脚本方案，但先不要修改训练流程。

### 第二步：形成设计报告，不改训练代码

报告必须回答：
- 当前代码中 YOLO Backbone 的确切边界在哪里？
- 哪些 YOLO 层最适合输出 P3/P4/P5 特征？实际通道和 shape 是什么？
- DINO 的 `[4, 11, 17, 23]` 是否确实对应当前代码取出的层？其 shape 是什么？
- 现有 DINO Adapter / spatial prior 能否复用？需要怎样改造？
- Mask2Former Pixel Decoder 实际接受什么输入格式？
- 推荐 Concat 基线和加权融合模块的具体接口是什么？
- 双 Encoder 冻结时，哪些参数参与优化器？
- 是否存在预处理、ignore、loss 或评估逻辑冲突？
- 1024×1024 输入在当前 GPU 上的预计风险，以及需要如何实测？
- 建议的最小可行实验顺序、配置项和日志字段。

### 第三步：等待确认后再实施

本任务当前只要求讨论和审查。**不要直接修改现有训练代码，不要覆盖原有配置或 checkpoint，不要启动长时间训练。** 先提交只读审查结果和具体实施方案，标出已确认事实、推测和待验证事项，等待用户确认后再进行代码改动。

## 11. 设计结论（当前讨论的暂定意见）

- 双 Encoder 方案值得实验，但尚未证明会优于单 Encoder。
- 第一版优先冻结 DINOv3 与 YOLO Backbone，训练 Adapter、融合模块和 Mask2Former。
- 先实现容易调试的 Concat + Conv 基线，再对比每尺度可学习标量加权融合。
- 优先复用已验证的 DINOv3 多尺度适配设计。
- 从真实 YOLO 模型图提取中间 Backbone 特征，避免保留原 YOLO Neck/Head 后又重复叠加 Mask2Former。
- Mask2Former 必须接收接口匹配的多尺度特征，而不是任意拼接后的单一张量。
- 固定 Fold0、seed、输入分辨率、ignore 规则和评估脚本，重点比较 mIoU 与 Barren IoU。
- 先审查真实代码与权重，再决定最终特征层、通道数、融合模块和训练超参数。

---

**交给 Codex 的一句话任务摘要：** 请只读审查当前 DINOv3 + Mask2Former 与 YOLO26l-sem 项目，依据真实模型结构和 checkpoint，评估“冻结 DINOv3 + 已训练 YOLO Backbone → 多尺度可学习加权融合 → Mask2Former 全参数训练”的可行性，给出实际层索引/shape、接口改造方案、风险与消融实验计划；未经用户确认，不修改训练代码、不覆盖文件、不启动训练。
