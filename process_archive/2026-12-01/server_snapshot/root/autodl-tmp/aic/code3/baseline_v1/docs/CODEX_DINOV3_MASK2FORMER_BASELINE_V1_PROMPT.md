# Codex 工作任务：DINOv3 ViT-L/16 冻结主干 + Mask2Former Baseline v1

## 0. 任务目标与已确定的训练方式

继续完成 AIC 无人机低空航拍图像语义分割项目。本次不是零样本测试，而是一个新的、有监督的分割训练实验。

**执行方案已经确定：**

> 加载现有 `facebook/dinov3-vitl16-pretrain-lvd1689m` 预训练主干；DINOv3 全部冻结；随机初始化并全参数训练多尺度适配器，以及完整的 Mask2Former 分割部分。

这里的“全参数训练”只针对新增下游模块，**不包含 DINOv3 的任何预训练参数**。

| 部分 | 初始化 | 本次训练方式 |
|---|---|---|
| DINOv3 ViT-L/16 LVD-1689M | 已下载的预训练权重 | 全冻结，始终保持 eval，不加入优化器 |
| 多尺度适配器：空间先验、特征交互、上采样及相关投影 | 随机初始化 | 全参数训练 |
| Mask2Former pixel decoder | 随机初始化 | 全参数训练 |
| Mask2Former Transformer decoder | 随机初始化 | 全参数训练 |
| queries、类别头、mask embedding、归一化与其他分割模块 | 随机初始化 | 全参数训练 |

**本次不使用 LoRA/QLoRA，也不对主干做部分解冻。** 新适配器/解码器需要先学习 AIC 的八类监督分割任务；不要冻结随机初始化的解码器主体后只训练低秩增量。

使用一个组合模型完成语义分割，DINOv3 与 Mask2Former 是同一模型的主干与下游模块，不是多个模型投票。这里不使用 DINO.txt、文本编码器、prompt、SAM 或 YOLO 的预测辅助训练。

目标是获得可信、可复现的 `dinov3_vitl16_m2f_frozen_baseline_v1`。不承诺它一定超过已有 YOLO；结果必须由固定验证集给出。

---

## 1. 工作目录是硬约束

用户已经创建新文件夹：

```text
/root/autodl-tmp/aic/code3/baseline_v1
```

**本次所有新增项目代码、配置、测试、文档、日志、模型训练产物、临时文件与可控缓存，必须位于这个文件夹内。** 不再创建 `code_dino/`、`m2f_frozen_v1/` 等并行工程，也不能把本次工作写进 `code3/zero/`。

已有资源只读引用：

```text
/root/autodl-tmp/aic/code3/models/dinov3       # 用户已下载的 DINOv3 权重
/root/autodl-tmp/aic/code3/models/dinov3-main  # 用户已下载的 Meta 官方代码
/root/autodl-tmp/aic/code3/zero               # 已有零样本实验，只读参考
/root/autodl-tmp/aic/code                    # 已有 YOLO 工程，只读参考
/root/autodl-tmp/aic/code2                   # 其他实验，不修改
/root/autodl-tmp/aic/splits                  # 已冻结划分，不修改
/root/autodl-tmp/aic/train                   # 官方训练图像与 mask，不修改
/root/autodl-tmp/aic/test_1                  # 本次不使用
```

基于服务器真实目录和你此前的工作上下文定位文件，不要因为示例路径与现状略有不同就重新划分、复制数据或下载另一种模型。

若 `baseline_v1` 已有内容，先检查再补全；存在正式运行产物时默认拒绝覆盖，只允许明确 `--resume`。用户本次没有授权删除已有实验或备份。

---

## 2. 利用此前记忆，但必须核对真实证据

你已经参与本项目的数据审计、五折划分、YOLO 训练、评分验收、备份、Barren 错误分析及 DINO 零样本工作。请结合这些上下文，自行阅读真实文件，避免再次无差别扫描、重新设计已有流程。

正式实施前核对三类证据，并在 `docs/requirements_verified.md` 分开记录：

1. **赛题依据**：优先在本地 AIC 项目根目录及服务器项目文档中查找用户此前上传的赛题 PDF（名称可能包含“无人机低空航拍图像语义分割”）、Label.txt 和数据 README。读取并记录相关页码、标签、评分及输出规则。不要扫描 SSH 凭据并把它们当文档复制。
2. **项目约定**：固定 split、既有独立验收的 official-style evaluator、类别映射、每 epoch 验证、best/early stopping 等。
3. **本次工程选择**：冻结主干、256 维 M2F、无随机图像增强、AdamW 等；这些是本实验设置，不要写成赛题强制要求。

此前聊天中的部分附件已过期，不能据此声称“已经重新阅读 PDF”。如果本地和服务器也找不到 PDF：

- 如实写 `original_pdf_status: unavailable`；
- 使用下文已确认的项目协议，并与现有经过验收的评价器、标签文件和划分记录交叉验证；
- 不伪造 PDF 引文、页码或赛事官方评测程序；
- 已有协议和评价器一致时，不因单独缺 PDF 就重复造规则或停掉全部开发；
- 若出现实质冲突，或评分/标签都无法确认，停止正式训练并报告需要补充的依据。

外部官方网站只用于核对模型和软件实现，不能用通用模型文档替代本比赛评分规则。

---

## 3. 安全连接和运行环境

若当前在本地 Codex CLI 工作，复用项目已有的安全 SSH 辅助方式，从根目录 SSH txt 中仅在内存读取必要信息；若已在服务器则不用重复登录。

不得打印或持久化密码、token、SSH txt；不得把它们放入命令行参数、日志、配置、文档、Git 或模型包。不要绕过 SSH 主机身份校验。环境检查时不要直接打印包含秘密的完整环境变量。

服务器历史环境仅供参考，实际检查为准：

```text
Ubuntu 22.04
/root/miniconda3/bin/python 3.12.x
PyTorch 2.8.x + CUDA 12.8
RTX 4080 SUPER，约 31.5 GiB 显存
```

核对 GPU、可用显存、驱动、Python 路径、Torch/CUDA/cuDNN、BF16、CPU、RAM 和数据盘剩余空间。非交互 SSH 的 PATH 可能没有 python，使用已验证的完整解释器路径。

不要重装驱动或无意义地重新安装 PyTorch/CUDA，不要升级破坏 YOLO、SAM、zero 的环境。

优先在 `baseline_v1/.venv` 建立隔离环境，必要时用 `--system-site-packages` 复用已验证 Torch。检查实际 import 路径和依赖冲突；安装前查看依赖解析，避免安装其他库时意外替换 Torch。需要更换关键版本时先报告，而不是静默升级。

可根据实际需要安装 numpy、Pillow、PyYAML、tqdm、scipy、pandas、matplotlib、pytest，以及模型实现所需依赖。对 Detectron2/MMCV/Transformers 等不要盲目全套安装：先检查本次实际采用的代码路径。

生成：

- `env.sh`：修正 PATH，激活本项目环境，设置包路径和数据盘缓存；
- `environment/environment.txt`、`requirements.txt`、`requirements-lock.txt`；
- 依赖来源和版本记录。

将 HF/Torch/Pip/Torch extensions/绘图等可控缓存放到 `baseline_v1/.cache`。设置 `PYTHONDONTWRITEBYTECODE=1`，避免只读引用官方仓库时向其中生成 `__pycache__`。编译产物和需要复制的第三方源码放本项目内部，保留许可证和来源。

先检查其他 GPU 任务；若 zero 或其他训练仍在运行，不得擅自终止它们，也不要并发抢占显存。可先做 CPU 侧准备，正式 GPU 测试/训练前报告冲突。

---

## 4. 数据、标签与冻结划分

预期实际路径：

```text
/root/autodl-tmp/aic/train/images
/root/autodl-tmp/aic/train/masks
/root/autodl-tmp/aic/splits/v1
```

以实际文件确认；划分可能以 txt/csv/json 保存，复用已冻结列表，不重新生成。

已确认规模：全体 6996 对；Train=Fold1–4=5597；Val=Fold0=1399。

历史 `fold_assignment.csv` SHA-256：

```text
6ce1613e15800f5d8a9ef4bbe46eb0997fd587376a94699d2cce523343d92f0a
```

检查 train/val 文件名无交集、并集覆盖全部训练图，Fold0 身份正确；遇到不一致停止，不修改 split 以迁就程序。

标签表：

| Official ID | 类别 | 内部训练 ID |
|---:|---|---:|
| 0 | Ignore | 255 |
| 1 | Background | 0 |
| 2 | Building | 1 |
| 3 | Road | 2 |
| 4 | Water | 3 |
| 5 | Barren | 4 |
| 6 | Vegetation | 5 |
| 7 | Agricultural | 6 |
| 8 | Vehicle | 7 |

原始 RGB 和单通道 mask 均为 1024×1024。只在内存映射，使用显式查表/有效像素赋值，防止 uint8 减一溢出或二次 reduce-zero-label。

使用原图路径和冻结清单加载，不复制/重编码整个数据集。只做配对核验及必要抽样，不重复执行之前完整 Dataset Audit 或 split-risk audit。

训练采样只覆盖 5597 张，每 epoch 随机打乱、无放回，最后不足一批也训练，不丢图。不使用 Fold0 排出的困难样本去训练，不做类别过采样或额外数据。

---

## 5. 评分与输入输出协议

按此前确定的 AIC 协议，并用可用的赛题文件及已验收评价器核对：

- 输入：RGB 1024×1024。
- 本次训练和验证都保留完整 1024×1024，不缩成 512/640/1008，不随机裁剪，不采用滑窗或多尺度推理。
- 模型内部的 patch 化、特征下采样和可微上采样是网络结构，不等于把原图缩小。
- 预测：最终恢复到 1024×1024，每像素八类之一；保存时内部 0–7 转为官方 1–8，PNG、uint8、Pillow mode L、原文件名。
- GT=0 的像素不参与 loss 或评价。Background 是有效评分类别，不能忽略。

在**完整 Fold0 上累计** int64 的 8×8 混淆矩阵，明确 `row=GT, column=prediction`：

```text
TP_c = C[c,c]
FN_c = sum(C[c,:]) - TP_c
FP_c = sum(C[:,c]) - TP_c
IoU_c = TP_c / (TP_c + FP_c + FN_c)
mIoU = mean(IoU_c for 8 valid classes)
```

统计时 float64 计算比率，best 判据用未舍入分数。不要把逐图 IoU 的平均、逐 batch 平均、frequency-weighted IoU 或 Pixel Accuracy 当作本项目的主 mIoU。

Fold0 预期八类均有 GT 支持；若全局某类 union=0，要报告异常并核查，不悄悄减少平均类别数。逐图的空 union 可以记 NaN，仅作诊断，不影响全局计算。

**每 epoch 完整验证一次 1399 张，八类 IoU 与 mIoU 全部输出。** Pixel Accuracy、逐类 P/R 为辅助指标。常规每 epoch 只做一次验证前向，独立计数可使用同一次预测，避免重复推理。

本次不跑 Test1，不生成 submission；只提供后续可用的推理与格式验证代码，在 Fold0 小样本上测试接口。

---

## 6. 先审查已有官方实现，不能只改配置开始训练

必须读取服务器版本的：

```text
README.md
模型卡、config.json、预处理配置
dinov3/eval/segmentation/run.py
dinov3/eval/segmentation/models/__init__.py
dinov3/eval/segmentation/models/backbone/dinov3_adapter.py
dinov3/eval/segmentation/models/heads/mask2former_head.py
dinov3/eval/segmentation/models/heads/pixel_decoder.py
dinov3/eval/segmentation/models/heads/mask2former_transformer_decoder.py
dinov3/eval/segmentation/models/utils/ms_deform_attn.py
```

用户上传版本具有这些需要核对的特点：

1. 分割 runner 的训练路径限制为 linear；M2F 的推理组件存在，不等于其完整训练器已实现。
2. M2F head 默认较大，hidden_dim=2048，部分 heads/FFN 参数硬编码；仅改 hidden_dim 不能保证其余设置同步变化。
3. DINOv3_Adapter 内部只冻结 DINO backbone，但外部 wrapper 的 `.eval()` / `.train()` 递归可能影响真正冻结状态。
4. pixel decoder 中可能存在针对官方推理封装的固定特征名、切片、stride 元数据与层数约定。不要盲目把 `transformer_in_features` 从四项改成三项，却保留内部 `[:-1]` 再丢一层；也不要保留把所有层 stride 写成 4 的元数据用于新训练方案。
5. 可变形注意力可能前向可用、反向仍需要编译扩展。要实测 backward。

输出 `docs/implementation_audit.md`：记录实际源码、版本/文件哈希、哪些直接复用、哪些在本项目内改写、以及原因。

采用外部 wrapper/subclass 或本项目 `vendor/` 的最小必要副本。所有改动均在 `baseline_v1` 内，保留来源和许可证；不修改原 `dinov3-main`、site-packages 或其他实验。

实现重点是一个正常可训练的 Mask2Former，不允许删掉匹配/区域 mask 监督后以普通像素 CE head 冒充 M2F。

---

## 7. 加载指定 DINOv3 权重：不额外要求用户“补齐另一个模型”

唯一指定主干：`facebook/dinov3-vitl16-pretrain-lvd1689m`，不是 ViT-S、SAT 权重、7B 或 DINO.txt 的组合模型。

优先使用已下载的 `code3/models/dinov3`。记录实际文件、config、文件哈希、参数数、patch size、层数、特征维度及已知 revision；缺 Git metadata 时记录 zip/源码哈希，不伪造 commit。

若现有权重是 HF 格式：

- 允许用 Transformers 的本地 loader，建立只读 backbone wrapper，使其提供官方 adapter 所需的多层特征、`embed_dim`、`patch_size` 等接口；
- 禁止把 safetensors 路径直接当任意原生 `.pth`；
- 如需 state_dict 转换，转换文件只能写本项目内，保留 key/shape 对照并验证对应特征；
- 不允许 `strict=False` 大量丢权重后继续；必须明确所有 missing/unexpected keys 的原因；
- 不必为了沿用官方 hub 强制下载第二份 backbone；确有阻塞先说明，不能私自换模型或另用未经确认权重。

ViT-L/16 本次目标输出：选官方推荐的四个 block `[4,11,17,23]`（0-based，以实际源码核对）。对于 1024 输入，patch grid 为 64×64；四层特征通道通常为 1024。

使用 HF hidden states 时，核实列表是否包含 embedding 输出、block 索引如何对应，以及 LayerNorm/CLS/register token 的处理；不能简单 `hidden_states[4]` 就默认等同官方 block 4 输出。官方已返回 patch tokens 的接口不要再减一次 register tokens。

生成 `model_loading_report.json` 和 shape smoke test。初始化新增模块时，禁止对包含已加载 DINO 的整个父模型执行通用 `.apply(init)` 而重置主干。

---

## 8. 架构：冻结 DINO + 可训练多尺度适配器 + 256 维 Mask2Former

### 8.1 多尺度适配器

优先采用官方 DINOv3_Adapter 的空间先验/特征交互思路，在本项目 wrapper 中明确训练范围。

- 原始 DINO backbone 冻结。
- 新 spatial prior、交互 extractor、投影、level embedding、上采样和输出归一化均可训练。
- 1024 输入时输出四层空间大小预期为 256²、128²、64²、32²，stride 分别 4、8、16、32。
- 多层 ViT 特征本身都是 64²；不能把它们称作天然多分辨率，也不能只插值复制一张特征图来代替已经确定的空间适配器而不说明。
- 适配器交互维度按 DINO 实际特征通道连接，不能因为 M2F hidden_dim=256 就擅自假定整个适配器也是 256 维。
- 第一版 adapter drop_path=0.0，其他结构性参数尽量沿用已核对的官方设置并显式记录；这只是本实验选择，不声称是官方论文完整配置。

单卡下检查 SyncBatchNorm 路径：若需要转换成普通 BatchNorm2d，保持通道、eps、momentum、affine/buffer 语义并记录。新增归一化层属于可训练模块，不能为了省显存全部置 eval。未经讨论不自动替换为另一套架构。

### 8.2 Mask2Former 目标规模

```yaml
num_classes: 8
num_queries: 100
hidden_dim: 256
mask_dim: 256
conv_dim: 256
pixel_decoder_encoder_layers: 6
pixel_decoder_attention_heads: 8
pixel_decoder_ffn_dim: 1024
transformer_decoder_actual_layers: 9
transformer_decoder_attention_heads: 8
transformer_decoder_ffn_dim: 2048
dropout: 0.0
common_stride: 4
deep_supervision: true
```

这是本项目的 256 维起步方案。不要原样沿用 DINO 仓库 2048 维默认分割头。

像素解码器用 stride 8/16/32 三层做多尺度可变形注意力编码，stride 4 分支用于高分辨率融合；核实 feature keys、排序、实际 shapes 和内部切片约定。允许基于官方 M2F 模块在本工程做兼容 wrapper，但必须有 shape 测试。

原始 Mask2Former 某些配置 `DEC_LAYERS=10` 表示九层实际 Transformer 加一次初始预测；用户下载的 DINO 类可能直接把 `dec_layers=9` 当九层。请记录**实际实例化层数与辅助输出数量**，不要机械抄参数名产生多一层/少一层。

输出必须保留训练需要的原始 query 结果：

```text
pred_logits: [B, 100, 9]       # 8 个类别 + no-object
pred_masks:  [B, 100, Hm, Wm] # 通常 Hm=Wm=256
aux_outputs: 各中间预测
```

100 个 queries 不是 100 个类别；`no-object` 也不是 AIC Background 或 Ignore。

### 8.3 初始化与参数审计

新增适配器和 M2F 全部随机初始化，固定 seed，保存其初始状态（含 buffers）到 `artifacts/initial_downstream.pth`。

不下载不匹配的 Swin/7B 分割权重再部分加载，不使用 YOLO mask 或 DINO.txt 结果初始化监督。

生成 `trainability_report.json` 与模块表，分别统计 DINO、adapter、pixel decoder、Transformer decoder、queries/heads 的总参数、可训练参数和 dtype；不要预先声称下游一定很小。

---

## 9. 真正冻结 DINO：参数、模式、梯度都要检查

要求：

```text
DINO requires_grad=False
DINO 始终 eval
DINO 不进入任何 optimizer param group
DINO 特征提取在 torch.no_grad() 下运行
新增适配器与 M2F 正常 train，并参与 autograd
```

顶层调用 `model.train()` 后必须再次保证 backbone 处于 eval，推荐在模型的 train(mode) 行为中显式处理。

训练过程中仅对**冻结 DINO 的计算**使用 `no_grad`，不能把整个 adapter/组合模型套在其中。

不要默认用 `inference_mode()` 提取特征再直接喂给需要保存输入以反传的可训练层；优先用 `no_grad()`，避免 inference tensor 限制造成 backward 错误。

optimizer 不包含冻结参数，禁止全模型 `.half()` 破坏可训练参数的 FP32 master weights。

训练前后检查 DINO state 的摘要/哈希和 buffers 是否变化。step 后确认新增模块确实有梯度、有参数变化。不要要求每个标量第一次 step 都非零，但必须排除整块模块被意外断梯度。

---

## 10. Mask2Former 的监督目标

Dataset 返回：图像、原始/映射后语义标签、valid_mask、filename。

对于每张 Train 图：

1. 从有效内部标签 0–7 中找出实际存在类别，包含 Background。
2. 每个存在类别生成一张二值 mask；同类多个不连通区域放在同一张类别 mask 中。
3. target labels 不含 255，也不含 no-object。
4. 不需要 bounding boxes、真实实例 ID、COCO 转换或连通域实例化。
5. 保留原图分辨率的有效像素信息，避免预先把 GT 降采样后小类完全消失。

区分：

- Background：正常监督/正常评分。
- Ignore：不给像素监督。
- no-object：用于没有匹配到 GT 区域的 query 的类别监督。

全 Ignore 图像若出现，须在该图上跳过全部监督（包括 query classification），记录其存在，不将其当作“所有 query 都是 no-object”的负样本。常规有效图即使只有 Background，也有一个正常类别目标。

---

## 11. 标准 M2F 匹配与损失，严格处理 Ignore

使用匈牙利匹配：query 分类代价 + mask BCE 代价 + Dice 代价；匹配不反传，但匹配后正常对选中的预测计算训练 loss。

起始权重：

```yaml
class_loss_weight: 2.0
mask_bce_weight: 5.0
dice_weight: 5.0
no_object_weight: 0.1
matcher_class_cost: 2.0
matcher_mask_cost: 5.0
matcher_dice_cost: 5.0
auxiliary_supervision: true
```

最终和中间输出都使用对应损失；记录 raw loss 和加权 loss，避免框架已加权后再次乘权重。沿用官方中间输出匹配/监督方式并在报告说明。

这里使用 M2F 原生的 Dice 是模型训练方案的一部分，不是复用 YOLO 的 CE-only。不能把两套模型比较称为“仅替换 backbone 的单变量实验”。

### 11.1 Ignore 必须进入 matcher 与 mask criterion

仅填 `ignore_index=255` / `ignore_value=255`，或者不把 Ignore 加入 target labels，**不足以证明 mask BCE/Dice 已忽略这些像素**。

对每张图：

- matching 的 mask 代价只在 valid 像素/点计算；
- matched masks 的 BCE、Dice 只在 valid 像素/点计算；
- aux loss 同样过滤；
- 不把 Ignore 区域视为所有类别的负样本；
- 分类 CE 的目标是区域类别/no-object，不把像素 Ignore 混入 query 分类空间。

匹配代价、sigmoid/BCE、Dice 汇总等关键损失计算优先 FP32，避免 BF16 下极值与分母数值不稳。

### 11.2 默认使用标准点采样，避免全分辨率 Q×HW 训练开销

参考 M2F 标准 point-sampling 方案：

```yaml
train_num_points: 12544
point_oversample_ratio: 3.0
point_importance_sample_ratio: 0.75
```

这里的 point oversample / uncertainty sampling 是 mask loss 内部的计算点选择，不是按 Barren 图片过采样；不要误读为必须禁用的 dataset oversampling。

候选点、随机点和不确定点都必须限制在 valid 区域。匹配同一张图的候选 mask 应共享可比较的采样点集。处理有效点不足/全 Ignore 的边界情况，不产生 NaN。

GT 类别图不能双线性插值：可以在原始有效像素中心选点，用原始离散标签构造各类二值目标，再对预测 logits 做相应双线性采样。若沿用其他连续点采样方式，必须防止 Ignore 标签插值污染有效 target，并记录实现差异。

不做 Barren-aware point sampling，不按 Fold0 困难图优化采样，不额外叠加 Focal/Tversky/边界损失或类别频率权重。

---

## 12. 关键算子必须完成真实反向测试

检查 adapter 和 pixel decoder 的全部 deformable attention 路径。

优先使用与当前 Torch/CUDA 匹配的官方算子；需要官方扩展源码时，下载/构建到 `baseline_v1/vendor` 和本项目 cache，记录 URL、revision、编译命令、编译器/CUDA 信息。

先区分 `nvidia-smi` 的驱动兼容信息、`torch.version.cuda` 与实际 `nvcc`，不能把它们当同一个版本。不要改系统驱动来迁就扩展。

如果官方扩展无法构建，可在本项目内验证数学等价的纯 PyTorch autograd 实现，但必须：

- 实际支持所有必要梯度，不是包在没有 backward 的自定义 Function 中；
- 小张量比较前向与梯度，记录容差；
- 测真实 1024 训练吞吐/显存；
- 报告较慢或确定性限制；
- 不用普通 attention/线性投影偷偷替代 deformable attention。

若两条路径都不可用，停止正式训练，提供最小复现和阻塞点，不切换 linear probe 来假装完成。

新增可训练模块允许 activation checkpointing，优先 `use_reentrant=False`；不要对整个冻结 DINO 开启不必要的重算。含 BatchNorm running statistics 的分支要特别小心 checkpoint 导致二次更新，避免无记录改变训练行为。

---

## 13. 预处理与第一版增强规则

训练、验证都直接使用原图 1024×1024。检查 HF processor 和官方数据配置，关闭自动 resize、center crop、random crop 等可能默认缩小图像的步骤。

保留目标预训练模型要求的确定性 rescale/normalize，明确 RGB/BGR、像素范围、mean/std、插值、align_corners；防止双重 normalization。

第一版不加入随机图像增强：

```text
无 HSV/ColorJitter/亮度对比度扰动
无 flip/rotation/translate/scale/shear/perspective
无 Mosaic/MixUp/CutMix/Copy-Paste/erasing
无 multi-scale training / TTA / slide inference
```

训练 shuffle 与 M2F 内部点采样不是图像增强，保留并固定随机性规则。不要因看到 zero 分数不高或 Barren 分数低就改变本轮输入协议。

---

## 14. 训练超参数与显存探测

这是本次商定的初始方案，不是赛题指定，也不宣称是最佳超参。

```yaml
experiment_name: dinov3_vitl16_m2f_frozen_baseline_v1
seed: 42
input_size: [1024, 1024]
max_epochs: 150
validate_every_epoch: true
early_stopping_patience: 20
best_mode: max
best_metric: global_8class_miou
min_delta: 0.0
optimizer: AdamW
learning_rate: 0.0001
betas: [0.9, 0.999]
weight_decay: 0.05
warmup_epochs: 3
warmup_start_factor: 0.001
scheduler: polynomial
poly_power: 0.9
min_learning_rate: 0.000001
clip_grad_norm: 1.0
target_effective_batch: 8
num_workers: 8
precision: bf16_mixed
ema: false
cache_all_backbone_features: false
```

优化器只覆盖全部可训练模块，每个参数恰好出现一次；bias 和归一化参数默认 weight_decay=0。queries/embedding 等按明确规则分组并记录，不把零 decay 误认为未训练。

warmup 与 poly 按实际 optimizer step 推进，别在 microbatch/epoch 额外重复 step；记录实际 LR 和 scheduler state。梯度裁剪放在正确的 AMP/反缩放阶段，禁止重复缩放 loss。

### Batch probe

从物理 batch=1 起，再尝试 2、4；选择稳定且有余量的配置，不要求占满显存。梯度累积使常规 effective batch 尽量为 8。

必须测试若干个完整 accumulation window，包括 optimizer.step；AdamW 状态首次 step 才分配，不能只测一次 forward/backward。还要单独测试完整分辨率的 validation/postprocess 峰值。

建议保留至少约 2.5 GiB 显存余量，以实际测量为准。冻结主干不代表 adapter/M2F 几乎不耗显存。

OOM 优先：减物理 batch、优化临时张量生命周期、checkpoint 可训练子块、推理分 query chunk。不能自动降输入尺寸、换小主干、改 LoRA 或砍掉空间适配器；仍不可行则报告选择点。

不足一个 accumulation window 的 epoch 尾部也执行正确 step，按实际样本/目标归一化；不丢图、不把尾部 loss 误除以完整窗口大小。文档明确梯度累积不保证与大物理 batch 完全数值等价，尤其涉及 batch normalization 和随机点采样。

设置 Python/NumPy/Torch/DataLoader RNG，记录 TF32、cuDNN benchmark 和确定性设置。若 deformable attention 某算子不支持严格确定性，明确披露与记录，不能一边静默降级一边承诺 bitwise 复现。

---

## 15. 验证时如何从 M2F 生成八类语义图

验证整模型 eval、inference_mode，不更新任何运行统计。

默认采用固定语义合成：

```text
class_prob = softmax(pred_logits, last_dim)[..., :8]
mask_prob_q = sigmoid(bilinear_resize(pred_masks_logits_q, 1024×1024))
score[c,h,w] = sum_q class_prob[q,c] * mask_prob_q[h,w]
pred_internal = argmax_c score
pred_official = pred_internal + 1
```

类别 softmax 包括 no-object 后再去掉该通道，不把 Background 删掉。不要额外把前八类重新归一化、做 query 阈值筛选、NMS 或实例后处理来改变本轮语义协议。

对**logits 插值后 sigmoid**，与对低分辨率 sigmoid/argmax 后插值不等价，必须在训练内验证和独立 evaluator 中一致。

Q 张 1024² mask 较大时，允许按 query chunk 计算并在 FP32 累计八类 score；和小样本非 chunk 版本比较，记录差异。不得使用 GT 的 valid mask、类别 presence 或空间信息修正 prediction，GT 只用于评分。

Mask2Former 内部的 masked attention 属于模型机制，不等于使用 GT 指引验证。

---

## 16. 每 epoch 输出、best 与早停

每轮完整 Train 5597 → Val 1399，必须打印并保存：

```text
Epoch / max_epochs
train total loss、class CE、mask BCE、Dice、aux loss
各 optimizer param-group LR
训练/验证耗时、显存
Background / Building / Road / Water / Barren / Vegetation / Agricultural / Vehicle IoU
global mIoU、Pixel Accuracy
best mIoU、best epoch、连续未改善 epoch 数
```

保存 `epoch_metrics.csv`、`best_metrics.json`、逐轮验证混淆矩阵（小型 CSV 可保留）、配置和日志。不要把不同 epoch 的 per-class 最优结果拼成一个虚假的最佳模型成绩。

严格使用未舍入全局 mIoU：`current > best` 才更新 best。相等不覆盖、不重置 patience；初始 best 可设为负无穷。连续 20 次完整 epoch 验证未刷新就停止；150 是最大上限。

若验证少图、失败、指标 NaN 或 GT/预测 ID 非法，该轮不能作有效评分或照常更新 early stopping。报告并停止/安全恢复，不能悄悄忽略失败样本。

不要每轮额外再完整跑一套独立 evaluator。可以同一次 prediction 更新两套独立计数用于核验；最终再单独重载 best 完整验证。

---

## 17. Checkpoint 内容与可恢复性

在本项目 `outputs/.../checkpoints/` 保留：

- `best.pth`：历史最高全局 mIoU 对应的完整下游状态及复现元数据；
- `last.pth`：最近完成 epoch 的完整恢复状态。

这里“完整下游状态”必须含：adapter、所有投影、pixel decoder、Transformer decoder、query/level embeddings、分类和 mask 头，以及全部相关 buffers/归一化运行统计。不能只保存 predictor 或 `requires_grad=True` 的 parameters 而遗漏 buffers。

允许不在每个 checkpoint 里重复存储冻结 DINO；但必须包含：

```text
精确 backbone 模型标识、config、revision（可用时）、权重文件列表和 SHA-256
本次架构完整配置与实现版本/源码哈希
所有下游 state_dict 和 buffers
split/标签/预处理/后处理协议与哈希
当前 epoch、global optimizer step、best epoch/score、patience counter
```

并在 README 明确：`best.pth` 需与原始冻结 DINO 权重一起使用，不是单文件独立网络。

`last.pth` 额外保存 optimizer、scheduler、AMP scaler（如使用）、Python/NumPy/Torch/CUDA/DataLoader RNG 状态、采样进度或 epoch 起点规则。默认从完整 epoch 边界恢复，进程在 epoch 中途被杀时允许重跑该 epoch，不承诺从任意 batch 无损续跑。

写文件采用同目录临时文件 + 原子替换；best/last 同时保留足够磁盘写入余量。不要保存150份权重，也不要训练结束时 strip 掉 `last.pth` 的优化器再声称能精确 resume。

恢复时校验主干 SHA、split、类别映射、架构、有效 batch、输入与训练配置；不匹配停止。区分 resume 与开始新实验，不加载之前 smoke/overfit 的权重进入正式训练。

重新加载 checkpoint 时按可信本地文件处理并兼容当前 Torch 的安全加载默认，不对未知远程 pickle 文件无条件关闭安全保护。

---

## 18. 项目结构与 CLI

所有内容位于：

```text
/root/autodl-tmp/aic/code3/baseline_v1/
├── aic_dino_m2f/
│   ├── data/           # AIC dataset、映射、targets
│   ├── models/         # frozen backbone wrapper、adapter、M2F wrapper
│   ├── losses/         # matcher、valid-mask-aware criterion、point sampling
│   ├── engine/         # train/validate、checkpoint、early stopping
│   ├── metrics/        # 全局8类评价与独立验证
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── configs/baseline_v1.yaml
├── scripts/           # 环境检查、probe、smoke、启动、格式检查
├── tests/
├── vendor/            # 必要官方源码最小副本及LICENSE，不放数据
├── docs/
├── environment/
├── artifacts/         # 初始化状态、加载/梯度/依赖审计
├── outputs/
├── logs/
├── .cache/
├── .venv/
├── env.sh
└── README.md
```

文件名可合理调整，但目录边界不可改变。使用独立包名避免 `common` 与 YOLO/zero 的同名包串用。

CLI 至少提供：

- train：指定 config，显式 resume，默认不覆盖已有正式 run；
- evaluate：重载 best，固定 Fold0，独立输出 metrics；
- predict：纯图像输入目录、只生成官方 ID 单通道 mask，不依赖 GT；
- validate_prediction_format：校验尺寸/mode/ID/文件名，先在 Fold0 或合成数据验证，不自动访问 Test1。

README 必须给实际可运行命令和运行目录，而不只是未验证示例。所有输入路径可配置但默认指向当前真实服务器。

---

## 19. 开始正式训练前的测试门槛

### 19.1 纯逻辑单元测试

至少覆盖：

1. 官方0→255、1–8→0–7，往返一致，无二次映射。
2. Background 作为正常 target，no-object 仅用于 query，Ignore 不生成类别。
3. GT masks/valid mask 一致，单类图、缺类图、全 Ignore 图安全。
4. 手工构造混淆矩阵验证 TP/FP/FN/mIoU，包含“该图 GT 无某类但模型误预测”的 FP。
5. 完整验证结果与 batch 如何切分无关（计数器测试）；int64 总像素可对账。
6. Ignore invariance：固定有效监督内容与采样，修改忽略区域的 target 占位/预测不改变 mask loss 和匹配代价；说明测试的是监督过滤，不要求图像上下文在 Ignore 区域对网络输出完全无影响。
7. mask sampling 不选 Ignore，所有辅助输出也正确过滤。
8. 双重 sigmoid/softmax、防止 no-object/Background 错位。
9. M2F 多尺度 shape、stride、真实 decoder 层数与 aux 数量。
10. checkpoint round-trip：保存/加载预测一致，含 norm buffers；模拟 resume 后下一 step 与未中断对照在可解释容差内一致。
11. 梯度累积尾部不足窗口不会丢样本或误缩放。

### 19.2 真实训练 smoke test

从 Train 固定挑少量图，尽量覆盖正常混合类与 Ignore，使用原始1024：

```text
image → frozen DINO → trainable adapter → M2F
→ targets → Hungarian matcher → losses
→ backward → optimizer.step
→ semantic prediction → evaluator
```

检查模型各部分 shape、有限 loss、梯度、参数更新、主干冻结、可变形 attention backward、BF16 兼容性。

### 19.3 小样本学习测试

固定 seed 从 Train 取 8–16 张，保存清单，短训若干 epoch/有界更新数，观察 loss 与同一子集指标/可视化是否改善。

不要求随机初始化的复杂分割头在固定几步必然达到某个 mIoU；loss -20% / mIoU +0.05 等仅能作诊断参考，不能机械证明正确或错误。未出现学习迹象先查梯度/匹配/Ignore/学习率，不直接跑150轮。

这项测试有独立输出目录与时间上限，不能悄悄演变成长时间额外训练。正式实验重新设置 RNG 并加载记录的初始下游状态，不继承测试训练状态。

### 19.4 Batch 和时间可行性

执行第14节 probe，保存 `probe_report.json`。报告每个候选的完整 step 耗时、optimizer 分配后峰值、验证峰值、估计每 epoch 和最大训练时长（明确只是估计）。

若出现 batch=1 仍 OOM、反向不可用、磁盘不足或异常极慢，先定位；不要悄悄降分辨率、砍模型或转 LoRA。

---

## 20. 正式启动、运行保护与训练结束

全部关键检查通过后，启动一次正式训练，而不是只留代码。

使用独立 tmux session，例如 `aic_dinov3_m2f_baseline_v1`。在 tmux 内正确 source 本项目 env.sh 并记录 stdout/stderr 到本项目 logs；不要重复启动第二个相同实验，也不要结束其他用户任务。

shell 使用能保留真实退出码的 `pipefail`，防止 `tee` 掩盖训练异常。长任务在用户服务器 tmux 中继续，不依赖本地 SSH 连通。

至少观察首个完整 Train+Val，核对1399张、八类指标、best/last、日志CSV和显存。若当前交互不能等到第一轮结束，只如实报告“已启动/尚未完成第一轮”，不能伪造 mIoU 或验收完成。

准备统一入口，在早停/达到上限后自动：

1. 重载 best 及同一份冻结 backbone；
2. 完整 Fold0 独立验证；
3. 输出 JSON/CSV/混淆矩阵、最终报告；
4. 与训练记录的 best 对照，目标整体和逐类绝对误差 ≤1e-4，超出先查 dtype/上采样/权重/BN/计数，不能直接认定成功；
5. 保留 last 的恢复信息；
6. 不执行 Test1 或 submission。

不因进程意外退出自动从随机初始化重开训练，也不因某轮分数低自动调整学习率、增强或模型。

---

## 21. 对比与实验解释

读取服务器真实 YOLO26l-sem Baseline v1 和 DINO zero 结果作为参考，不硬编码历史得分来冒充本次结果。

YOLO 已知参考 mIoU 约0.80734，但最终表格以真实记录为准；DINO zero 是否结束、用了 DINO.txt 与否、内部输入协议是什么，都要据实写清。

明确区分：

- YOLO：另一种完整监督分割方案；
- DINO zero/DINO.txt：零训练/文本对齐迁移；
- 本次：冻结DINO视觉主干，训练随机初始化的适配器与完整M2F。

监督来源、预训练、损失和结构均不同，不能声称只比较“backbone”或从 zero 低分断言冻结训练必败。

在每 epoch/最终报告保留八类 IoU，特别观察 Barren、Background、Agricultural，也监控 Road/Vehicle 是否退步。Barren专项重采样、单类权重和额外错误审计不是本次强制工作，更不能把 Fold0困难图加入训练。

---

## 22. 最终交付清单和报告

至少交付：

```text
完整项目源码、配置、README和可运行命令
requirements_verified.md / implementation_audit.md
environment记录与依赖锁
主干加载、各模块参数/梯度审计、初始化状态
单元测试 / smoke / overfit诊断 / batch probe结果
resolved_config.yaml与源码/模型/split哈希
正式训练日志、epoch_metrics.csv、best_metrics.json
checkpoints/best.pth、last.pth（训练进行中按实际已有状态报告）
最终独立验证 metrics / per_class_iou / confusion matrix / summary
纯图像推理与格式校验代码（未运行Test1）
```

最终向用户简要汇报：

1. 所有项目文件是否确实在 `/root/autodl-tmp/aic/code3/baseline_v1`。
2. PDF/项目协议/评价器各自核对到哪里，哪些原文件不可用。
3. DINO identity、checkpoint SHA、repo版本/哈希、输入预处理。
4. DINO trainable=0；adapter/M2F可训练参数及细分；LoRA=NO。
5. decoder真实256维、query数、层数、feature strides、norm与算子实现。
6. 有效/物理batch、累积、精度、LR、loss与Ignore测试结果。
7. Train5597/Val1399、每epoch验证、best与patience20。
8. 是否已启动，tmux/PID/log/输出路径、查看日志命令、首epoch若已完成的真实得分。
9. 当前已测耗时/显存和阻塞点，不用“显存肯定够/一定上分”等保证。
10. 官方数据、split、DINO原始权重、YOLO、zero、其他实验是否保持未修改；Test1是否未使用。

不要把“代码生成完成”“训练已启动”“训练结束”“独立复现通过”混作一个 SUCCESS。分阶段诚实报告。

---

## 23. 禁止事项汇总

- 不在 baseline_v1 外新增本次项目代码/实验产物。
- 不改原始数据、split、模型权重、官方代码库、其他实验与历史备份。
- 不解冻DINO，不注入LoRA，不做线性probe替代方案，不训练DINO.txt。
- 不以不兼容预训练M2F权重大量strict=False加载冒充成功。
- 不降低1024输入，不裁图，不TTA，不多模型融合。
- 不加入额外数据/伪标签/类别过采样/专项hard-negative；不使用Fold0训练。
- 不漏掉Background，不把Ignore当背景/负标签，不把no-object当第九个评分类别。
- 不用逐图均值或Pixel Accuracy选best。
- 不悄悄覆盖best/last或strip掉last的恢复状态。
- 不运行Test1推理或submission，不下载比赛之外训练数据集。
- 不泄露SSH凭据，不修改系统驱动，不破坏其他Python环境。

普通路径适配、小范围兼容和测试修复自行完成；若必须改变模型结构、训练范围、输入尺寸、关键库环境或评分定义，报告原因并等用户选择。

---

## 24. 可核对的官方技术来源

以下只用于模型/训练实现，不是 AIC 比赛规则。**服务器已有源码版本是这次复现的具体依据，网页main可能已更新。** 复用代码时保存版本和许可证。

```text
DINOv3 官方仓库与模型卡：
https://github.com/facebookresearch/dinov3
https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m

DINOv3 分割入口和adapter：
https://github.com/facebookresearch/dinov3/blob/main/dinov3/eval/segmentation/run.py
https://github.com/facebookresearch/dinov3/blob/main/dinov3/eval/segmentation/models/backbone/dinov3_adapter.py
https://github.com/facebookresearch/dinov3/blob/main/dinov3/eval/segmentation/models/heads/mask2former_head.py
https://github.com/facebookresearch/dinov3/blob/main/dinov3/eval/segmentation/models/heads/pixel_decoder.py
https://github.com/facebookresearch/dinov3/blob/main/dinov3/eval/segmentation/models/utils/ms_deform_attn.py

Mask2Former 官方配置、损失与语义推理：
https://github.com/facebookresearch/Mask2Former
https://github.com/facebookresearch/Mask2Former/blob/main/configs/ade20k/semantic-segmentation/maskformer2_R50_bs16_160k.yaml
https://github.com/facebookresearch/Mask2Former/blob/main/mask2former/modeling/criterion.py
https://github.com/facebookresearch/Mask2Former/blob/main/mask2former/modeling/matcher.py
https://github.com/facebookresearch/Mask2Former/blob/main/mask2former/data/dataset_mappers/mask_former_semantic_dataset_mapper.py
https://github.com/facebookresearch/Mask2Former/blob/main/mask2former/maskformer_model.py

LoRA 原论文（用于理解后续微调选项，本次不使用）：
https://arxiv.org/abs/2106.09685
```

现在开始：先确认 `baseline_v1` 目录与只读资源 → 核对赛题/项目协议 → 审查已有模型实现与加载路径 → 搭建环境和工程 → 完成真实前向/反向与评分测试 → 固定配置 → 启动本次正式训练。
