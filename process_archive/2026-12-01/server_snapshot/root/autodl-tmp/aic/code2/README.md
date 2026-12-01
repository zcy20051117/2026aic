# DINOv3 + YOLO26L-sem + Mask2Former

本项目第一版冻结两个 Backbone，重新初始化并训练 DINO SPM/Adapter、两侧特征投影、三个尺度的 Concat+Conv 融合、整个 Mask2Former Pixel Decoder / Transformer Decoder，以及类别和掩码预测头。

- 主项目：`/root/autodl-tmp/aic/code2`。
- DINOv3：ViT-L/16，提取 `[4,11,17,23]` 层，经 Adapter 得到 stride 4/8/16/32。
- YOLO：来自 ssh2 的 `code_speedtest/outputs/train/stage_c_v2_hard_full_fold0/weights/best.pt`，第 73 轮最佳模型；源训练记录 mIoU 约 0.80497。保留骨干层 0–10，出口为 4、6、10；各 512 通道，stride 8/16/32。
- 三个融合尺度：两侧各投影至 256 通道，拼接后 3×3 卷积恢复到 256 通道。stride 4 来自 DINO Adapter，经投影送入 Pixel Decoder。
- 输入：同一次增强后的 RGB 0–1；模型内部只对 DINO 分支执行 ImageNet 标准化。
- 输出：100 个查询的 9 类分类分数（8 类 + no-object）以及 stride-4 掩码。推理时对掩码 logits 上采样、sigmoid，再与查询类别概率组合，输出官方 1–8 的单通道 PNG。

## 数据及损失

沿用 `/root/splits/v1` 现有名单，不重新划分。5464 张原图 + 1024 张有效 trainadd，每轮每条记录一次；1368 张原验证图。原始 trainadd.txt 有 1027 项，沿用旧规则过滤不在现有训练清单中的 3 项。忽略官方 0，内部映射为 255；官方 1–8 映射为内部 0–7。

分类权重为 `[0.535,0.662,0.948,1.129,2.090,0.528,1.062,3.000]`，应用于主输出和辅助输出的查询分类 CE。no-object 权重 0.1。每层监督为 `2 CE + 5 mask BCE + 5 Dice`，并累加辅助层监督。类别权重不直接改变掩码 BCE、Dice 或 Hungarian 匹配代价。

整张图片的主/辅助损失合成后，原图乘 1.0，trainadd 乘 0.5，再除以固定预期平均来源权重。正式数据的预期值为 `5976/6488`。分母不是当前 batch 的权重和，因此物理 batch 为 1 也不会抵消来源降权。验证损失不加来源权重，mIoU 对 8 类等权平均。

增强参数均由 YAML 控制：翻转、90 度旋转、轻度颜色变化、0.9–1.25 缩放；0.35 概率尝试以裸地/车辆为中心的 640 裁剪。两分支共享增强后的同一图片。

## 环境与检查

```bash
cd /root/autodl-tmp/aic/code2
source env.sh
python -m pytest -q tests
python scripts/smoke.py --batches 1,2
```

独立 `.venv` 复用系统 PyTorch 2.8.0+cu128，并复制已运行 DINO 所需依赖。YOLO 使用从源服务器复制的 Ultralytics 8.4.143 代码；固定路径由 env.sh 设置。原始 YOLO best.pt 与纯 state_dict 骨干导出都存于 model/。训练加载纯 state_dict 导出；原始自定义训练源码保存在 provenance/yolo_training_source。

`provenance/bundle_manifest.json` 记录 YOLO 文件哈希；`yolo_source.json` 记录原权重、出口和版本；`dino_source.json` 记录 DINO 来源；`environment.freeze.txt` 记录安装版本。共享骨干权重在训练中不修改。

## 短程试训、正式训练与恢复

```bash
# 仅检查训练、验证、保存及恢复链路。64 条训练记录、16 张验证图、2 轮。
bash scripts/train.sh --config configs/pilot.yaml

# 正式训练：全量现有训练/验证清单。
bash scripts/train.sh --config configs/fusion.yaml

# 仅从对应运行目录的 last.pth 继续；禁止隐式覆盖已存在运行。
bash scripts/train.sh --config configs/fusion.yaml --resume outputs/fusion_v1/last.pth
```

试训子集从既有训练和验证清单内部抽取，不改变任何数据划分；其分数不能用作正式验证成绩或证明最优超参数。RTX 3090 已通过 1024 输入的物理 batch=2 前向/反向/AdamW 更新检查，峰值已分配显存约 18.68 GiB；默认物理 batch=2、累积 4 次，有效 batch=8。已经开始的运行必须保留签名一致的配置。每个完整 epoch 结束保存恢复点，中途断电则重新运行未完成 epoch。

AdamW，学习率 1e-4，weight decay=0.05，3 轮 warmup，Polynomial 衰减，BF16，梯度裁剪 1.0。正式最多 50 轮，连续 8 轮无 mIoU 改善早停。首版不解冻 Backbone。

## 输出

- `epoch_metrics.csv`：每轮 loss、各损失分量、来源数量/未加权来源 loss、mIoU、8 类 IoU/Precision/Recall、耗时、显存和学习率。
- `validation/epoch_XXX_confusion.csv`：GT 为行、预测为列的 8×8 混淆矩阵。
- `best.pth`：按原验证集 mIoU 选择的下游权重；不包含冻结 Backbone。
- `last.pth`：下游权重、优化器、调度器、随机数状态和训练进度。
- `final_best_confusion.csv`、`best_metrics.json`：最佳验证结果。
- `run_manifest.json`：数据清单、参数量、配置和骨干权重哈希。

```bash
python -m aic_dual_m2f.evaluate --config configs/fusion.yaml --checkpoint outputs/fusion_v1/best.pth --output outputs/fusion_v1/recheck.json
python -m aic_dual_m2f.predict --config configs/fusion.yaml --checkpoint outputs/fusion_v1/best.pth --images /root/test_2/images --output outputs/fusion_v1/test2_masks
```

恢复和推理仍需要 model/ 中的两个骨干权重。所有试训、正式训练和推理输出使用各自目录，已有结果不会静默覆盖。

## 本次部署验证记录（2026-10-26）

- 9 项测试通过，覆盖融合梯度、整图来源降权、忽略标签、梯度累积、同步增强、断点状态和指标保存。
- 迁移后的 YOLO 三个特征出口与源服务器保存的 CPU FP32 参考输出逐元素完全一致；复制的 YOLO 源码及权重共 465 个文件，均完成哈希校验。
- 1024 输入的 GPU 检查通过：两个 Backbone 无梯度且保持 eval；Adapter、两分支投影、融合层及整个 Mask2Former 均有梯度。
- 64 条训练记录、16 张既有验证图完成 2 轮诊断试训；实际峰值已分配显存约 18.85 GiB。该试训仅有 16 次优化器更新，其指标不代表正式模型能力。
- best.pth 重新加载后的验证混淆矩阵与保存时完全一致；已完成运行的 last.pth 恢复入口正常加载优化器、调度器和随机状态，不追加轮数。
- 单张预测得到 1024×1024、uint8、官方 1–8 类别编号的单通道 PNG。
- 验证文件：`outputs/smoke_report.json`、`provenance/pilot_verification.json`；试训输出为 `outputs/pilot_v1/`，日志为 `logs/pilot_v1.log`。

部署验收时尚未启动正式 50 轮训练。初始参数已固定并验证可运行，尚未进行超参数优劣比较；后续按正式验证集的 8 类指标和混淆矩阵迭代，每组新参数使用新输出目录。

## 相邻 Block 融合续训实验

原双 Encoder 训练在完成 26 轮后按用户要求暂停；已保留 `outputs/fusion_v1/last.pth`（第 26 轮）和 `best.pth`（第 24 轮，mIoU 0.80065558）。新实验从表现较好的第 24 轮权重初始化，新结果写入 `outputs/fusion_blockmix_v2_from_best24/`，不覆盖原运行。

新 DINO 锚点为 0 起始索引 `[5,11,17,23]`。每处汇聚三个相邻 Block：`[4,5,6]`、`[10,11,12]`、`[16,17,18]`、`[21,22,23]`。各组 softmax 权重初始化为锚点 0.9、两个邻层各 0.05，并与 Adapter 和解码器共同训练。两个 Backbone 继续冻结；YOLO 出口与后续融合保持一致。

`warm_start_from_checkpoint` 严格校验两次实验的训练/验证名单、冻结权重、数据增强、损失和其他模型结构；复制旧实验的全部下游参数，仅新建四组深度融合参数。结构已变化，因此新实验重新初始化优化器与学习率调度器，不宣称无缝继承旧优化器动量。初始完整验证单独保存为 `initial_validation.json` 和 epoch 0 的 `best.pth`，后续仅在超过该 mIoU 时更新最佳权重。

2026-10-27 初始完整验证已完成，mIoU 0.80080691；旧模型第 24 轮最佳为 0.80065558，差值很小，不足以判断新结构收益。按用户要求，验证后已停止新进程并保留 epoch 0；`status.json` 为 `validated_only`。已有验证目录应以 `--start-validated` 从 epoch 0 开始正式训练，无需重复完整验证。

新实验最多再训练 26 轮（第 24 轮基础上相当于最多累计 50 轮），AdamW 基础学习率 3e-5、1 轮预热，其余数据、损失、batch 和早停设置继承主配置。

如果只想先跑 6 个新实验 epoch，使用 `--stop-after-epoch 6`。每轮验证和保存完毕后会在第 6 轮自动暂停，`last.pth` 可供日后继续；学习率仍按照配置中的 26 轮计划运行，因而这六轮是续训计划的前六轮。

```bash
# 只核实就绪状态；不进行训练：
bash scripts/train.sh --config configs/fusion_blockmix_v2.yaml --start-validated --check-only
# 只训练新实验的前 6 轮，完成后自动暂停：
bash scripts/train.sh --config configs/fusion_blockmix_v2.yaml --start-validated --stop-after-epoch 6
# 正式启动新结构训练：
bash scripts/train.sh --config configs/fusion_blockmix_v2.yaml --start-validated
# 若新实验中断，从其自身检查点继续：
bash scripts/train.sh --config configs/fusion_blockmix_v2.yaml --resume outputs/fusion_blockmix_v2_from_best24/last.pth
```

## 单 DINO 全量训练 35 轮（2026-10-28）

配置 `configs/dino_full35.yaml` 使用单 DINOv3 ViT-L/16＋SPM/Adapter＋四尺度投影＋Mask2Former。只加载 DINO 原始预训练权重并冻结；SPM、Adapter、投影层、Pixel Decoder、Transformer Decoder、分类头、掩码头均重新初始化并训练。不加载 YOLO 或已有分割检查点。沿用相邻 block 融合，0 起始组为 `[4,5,6]`、`[10,11,12]`、`[16,17,18]`、`[21,22,23]`；融合系数也从初始值重新训练。

原训练清单 5464 张与原验证清单 1368 张合并去重，得到 6832 张原始图，另保留 1024 条 trainadd 增强版本，总计 7856 条训练记录。原始图和对应的 trainadd 是有意保留的两个版本。全量模式仍读取两份旧清单以记录来源哈希，但不创建验证集、不计算验证指标、不早停、不选择 best。trainadd 的损失权重仍为 0.5，8 类权重继承 `fusion.yaml`。

固定 35 轮，AdamW lr=1e-4、weight decay=0.05、3 轮 warmup 后 Polynomial 衰减至 1e-6；物理 batch=2、梯度累积 4 次，有效 batch=8。每轮 982 次更新，共 34370 次。每轮保存可恢复的 `last.pth`，最终必须为 epoch 35。训练 loss 不能替代独立验证成绩，35 轮是固定训练预算，并非验证选出的最优轮数。

```bash
cd /root/autodl-tmp/aic/code2
# 启动前只读检查，不创建正式训练输出目录：
bash scripts/train_full.sh --config configs/dino_full35.yaml --check-only
# 正式训练：
bash scripts/train_full.sh --config configs/dino_full35.yaml
# 中断后从最后一个完整 epoch 恢复；未完成的 epoch 会重新训练：
bash scripts/train_full.sh --config configs/dino_full35.yaml --resume outputs/dino_single_full35/last.pth
```

完成后直接生成提交 ZIP（PNG 位于 ZIP 根目录，无额外文件夹）：

```bash
cd /root/autodl-tmp/aic/code2
source env.sh
python -m aic_dual_m2f.predict \
  --config configs/dino_full35.yaml \
  --checkpoint outputs/dino_single_full35/last.pth \
  --require-epoch 35 \
  --images /root/test_3/images \
  --output outputs/dino_single_full35/test3_epoch035_masks.zip
```

ZIP 先写入 `.zip.part`，文件齐全且通过 CRC 校验后才成为最终 `.zip`。已存在结果拒绝覆盖。单 DINO 推理只需要固定的 DINO 预训练文件和本次 `last.pth`；后者省略冻结骨干，因此不能脱离配置和 DINO 原始权重单独使用。

部署检查：14 项测试通过；6832 原始＋1024 trainadd 的正式配置检查通过；单 DINO 的 303154176 个骨干参数冻结，37481365 个下游参数可训练，所有可训练参数均有梯度。1024 输入、batch=2 的 GPU 前反向检查峰值约 18.41 GiB。8 条记录的两轮诊断验证了完整 epoch 保存、优化器/学习率恢复、无验证/无 best、两张 test_3 图直接输出 ZIP；恢复训练检查峰值约 18.85 GiB。这些数值来自程序检查，不代表模型精度。

检查报告为 `outputs/dino_single_full35_smoke.json` 和 `outputs/dino_single_full35_roundtrip.json`；旧代码备份在 `provenance/single_full35_before_20261028/`。正式 `outputs/dino_single_full35/` 尚未创建，35 轮训练未启动。

## 单 DINO＋FFT，v2 划分，无 trainadd

`configs/dino_fft_v2.yaml` 使用 `/root/splits/v2/train.txt` 的 6632 张原始图训练，使用 `/root/splits/v2/test.txt` 的 200 张原始图逐轮验证。这里的 test.txt 按本次约定作为验证集，并非 `/root/test_3/images` 比赛测试集。`use_trainadd: false`，trainadd 清单和目录均为 null，训练记录不包含任何 trainadd 版本。只加载原始 DINO 预训练骨干；SPM/Adapter、相邻 block 融合、投影、FFT 分支、整个 Mask2Former 均重新初始化，避免使用已看过 v2 验证图的全量训练分割权重。

FFT 仅作用于 Adapter 投影后的 1/4 特征（256 通道、256×256）。路径：1×1 卷积降至 64 通道 → GELU → 8 像素反射填充 → float32 rFFT2 → 每通道 8 个平滑径向频带生成的正实数增益 → irFFT2 → 裁回原尺寸 → 1×1 卷积恢复 256 通道 → 可训练 tanh 门控残差。增益为 `1 + 0.5*tanh(response)`，初始为 1，门控初始为 0.01；保留复数相位，不把频谱幅度直接当边缘图。反射填充只能减轻周期边界影响，不能保证消除伪影。其余三个尺度保持原路径。

训练 35 轮，每轮 829 次优化器更新，共 29015 次；AdamW 基础 lr=1e-4、3 轮预热、Polynomial 衰减至 1e-6、batch=2/有效 batch=8。保持原有增强与 8 类权重，不添加边界损失。关闭早停以完成固定预算；逐轮验证保存 best.pth 和可恢复的 last.pth，记录 8 类混淆矩阵与 FFT 门控/频带参数。FFT 是否提分需要同划分、同初始化策略的对照，不能由原全量模型或训练诊断分数推断。

```bash
cd /root/autodl-tmp/aic/code2
bash scripts/train.sh --config configs/dino_fft_v2.yaml
# 中断后从本次最后完整 epoch 继续：
bash scripts/train.sh --config configs/dino_fft_v2.yaml --resume outputs/dino_fft_v2/last.pth
# 使用本次验证最佳权重，直接输出 test_3 ZIP：
source env.sh
python -m aic_dual_m2f.predict \
  --config configs/dino_fft_v2.yaml \
  --checkpoint outputs/dino_fft_v2/best.pth \
  --images /root/test_3/images \
  --output outputs/dino_fft_v2/test3_best_masks.zip
```

FFT 部署检查已通过：18 项测试通过；v2 原始图训练/验证分别 6632/200、重叠为 0、验证集覆盖全部 8 类；FFT 分支新增 33281 个训练参数，频带权重和门控均有非零梯度。batch=2 前反向峰值约 18.75 GiB；8 张训练/4 张验证的两轮诊断含断点恢复，峰值约 19.19 GiB，FFT 权重实际更新，best 重载后的混淆矩阵完全一致，两张 test_3 图的 ZIP 输出格式正确。诊断分数不代表模型精度。

检查报告：`outputs/dino_fft_v2_data_audit.json`、`outputs/dino_fft_v2_smoke.json`、`outputs/dino_fft_v2_roundtrip.json`。旧代码备份：`provenance/fft_v2_before_20261029/`。正式训练已于北京时间 2026-10-29 00:07 启动，PID 175831（仅为启动时记录），独立日志 `logs/dino_fft_v2.log`，启动信息 `outputs/dino_fft_v2_launch.json`。状态以实际进程及最新日志为准。

```bash
tail -f /root/autodl-tmp/aic/code2/logs/dino_fft_v2.log
```
