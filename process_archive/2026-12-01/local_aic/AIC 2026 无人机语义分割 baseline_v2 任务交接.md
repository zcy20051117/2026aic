这份交接记录 AIC 2026 无人机低空航拍图像语义分割项目的最新独立实验 baseline_v2：冻结 DINOv3 ViT-L/16，从头训练 Adapter 与 UPerNet，用于对照此前 DINOv3＋Mask2Former 路线。部署时已完成数据检查和 batch 3 GPU smoke test；当时没有启动正式训练。因此 baseline_v2 暂无完整验证 mIoU、test2 或线上成绩；如果此后有人启动训练，应以服务器实际输出为准。

# 赛题任务与交付格式

本地赛题原文位于 D:\aic\无人机低空航拍图像语义分割-2.pdf，第 1–5 页。任务是对 1024×1024 无人机低空航拍 RGB 图像逐像素分类。官方训练集 6996 张；测试集分三次发布，test1 500 张、test2 1300 张、test3 1794 张。指标为八个有效类别的平均交并比 mIoU，Ignore 不计入。主要困难是跨域分布、类别不平衡及目标尺度差异。

官方提交要求：对 test2 每张图片生成同名、同为 1024×1024 的单通道非调色板 PNG，像素 ID 必须符合官方 0–8，预测文件打成 ZIP。复赛还要求可复现的 Docker、训练验证代码、操作说明及技术方案。baseline_v2 当前只有训练和 smoke 代码，没有 test2 推理/ZIP 打包脚本。

# 标签、划分和来源

依据 D:\aic\useless\Label.txt 和当前代码：官方 0 Ignore→内部 255；1 Background→0；2 Building→1；3 Road→2；4 Water→3；5 Barren→4；6 Vegetation→5；7 Agricultural→6；8 Vehicle→7。Background 有效参与评分，不能误设为忽略。赛题 PDF 概称“森林”，但实际标签表和代码使用 Vegetation；交接时应以 ID 为准。

服务器路径：原图 /root/train/images；mask /root/train/masks；模糊版本 /root/trainadd；名单 /root/splits/v1/train.txt、val.txt、trainadd.txt。此前从官方 6996 张中清洗掉 164 张，保留 6832 张，其中清晰训练 5464、独立验证 1368。trainadd 名单 1027 张，过滤掉不在清洗后训练名单中的 3 张，使用 1024 张。模糊图与同名清晰原图同时保留，mask 均来自原始标注。每轮 6488 条训练记录各出现一次，确定性打乱、不放回；验证集不参与训练。

部署 smoke 检查了训练及验证共 7856 条图像/mask 的文件存在和 1024² 尺寸、训练验证同名交集、每轮记录覆盖；抽样 64 对 trainadd 与原图的小图相关性中位数为 0.999，用于几何对齐检查，但不等于全面标签质量审计。

# 模型和特征融合

服务器工程 /root/autodl-tmp/aic/code3/baseline_v2；本地代码镜像 D:\aic\baseline_v2_stage。核心文件为 configs/baseline_v2.yaml、aic_dino_upernet/models/adapter.py、models/upernet.py、data/dataset.py、losses/semantic.py、train.py、scripts/smoke.py 和 scripts/launch_formal.sh。env.sh 复用 baseline_v1/.venv 与服务器现有 DINOv3 官方源码，但 baseline_v2 不修改 baseline_v1 的代码、权重和日志。

输入为 ImageNet 标准化后的 1024×1024 RGB：均值 (0.485,0.456,0.406)，标准差 (0.229,0.224,0.225)。主干是 DINOv3 ViT-L/16，读取 /root/autodl-tmp/aic/code3/models/dinov3/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth。patch 大小 16，故 token 网格为 64×64、通道数 1024；取中间层 [4,11,17,23]。主干参数全部冻结、保持 eval，特征提取位于 no_grad 中；没有加载旧 v4/v5 的下游 best.pth。

可训练 Adapter 由空间先验模块 SPM、可变形注意力交互、上采样和归一化组成。SPM 从原图形成步长 4/8/16/32、尺寸 256²/128²/64²/32² 的空间特征；DINO 四层输出都在 64² 网格，不是天然四尺度。空间特征作为 query，依次读取四层 DINO token；交互后，四份 DINO 特征被插值到对应尺度，与空间分支逐元素相加、归一化，得到四尺度、各 1024 通道特征。没有单独学习四层直接注入比例的标量门控。

新的 UPerNet 头是唯一解码器：较浅三尺度经 1×1 Conv＋GroupNorm(32)＋ReLU 投影至 256 通道；最深 1/32 尺度进入 PPM，池化 bins=(1,2,3,6)，各支投影到 256 后上采样拼接，再经 3×3 卷积变为 256。FPN 自顶向下上采样相加，各层用 3×3 卷积；四层统一到 1/4 尺度后拼接，经 3×3 卷积到 256、Dropout2d(0.1)、1×1 分类卷积输出形状 [B,8,256,256] 的语义 logits。这里没有 Mask2Former 查询、匈牙利匹配、mask/class 双头或 no-object 类。

# 数据增强与监督分辨率

训练沿用 SAM3 路线的 light 增强：水平、垂直翻转概率各 0.5；以 0.5 概率进入随机 0/90/180/270 度旋转分支；每张训练图使用 ColorJitter，亮度/对比度/饱和度幅度 0.20、色相 0.04；以 0.35 概率尝试围绕官方 Barren(5) 或 Vehicle(8) 做 640×640 定向裁剪，目标类别不存在时跳过，裁后恢复 1024；再做 0.90–1.25 随机缩放并同步裁切或填充到 1024。图像用双线性插值，标签用最近邻；填充标签官方 0，映射后为 Ignore 255。验证没有随机增强，也不叠加 domain 模糊、JPEG、阴影或 gamma。

模型输入始终 1024²，但 UPerNet 输出 stride 4 的 256² logits。五项训练/验证 loss 先把标签最近邻降至 256²；验证 mIoU 将 logits 双线性恢复至 1024² 后 argmax，再和原尺寸 GT 比较。小车辆与边界可能受监督分辨率影响，应单独检查。

# 损失和两层权重

八类加权 CE 的类别权重按内部 ID 0–7 依次为 [0.535,0.662,0.948,1.129,2.090,0.528,1.062,3.000]。每张图片的合成损失是 0.40×CE_weighted＋0.10×BCE_fg＋0.25×Dice_fg＋0.15×Lovasz＋0.05×Boundary_fg；五系数直接使用，总和 0.95，不再归一化成 1。

CE 对八类 logits 计算并忽略内部 255。BCE 对前景通道 1–7 分别做二元 BCEWithLogits，按有效像素和七个通道平均。Dice 使用 softmax 概率，只平均图中出现的前景类。Lovasz-Softmax 在有效像素及当前图片出现的类别上计算，可能包含 Background。Boundary 对前景概率与 one-hot 标注的 3×3 形态学边缘计算，排除邻近 Ignore 的无效区域，只平均出现的前景类。没有类别存在辅助头；CE 以外四项没有额外使用上述八类权重。

来源权重作用于每张图片完整合成损失之后：原图 1.0、trainadd 0.5，与八类 CE 权重不同。固定全数据预期平均来源权重为 (5464＋1024×0.5)/6488＝5976/6488≈0.9211；训练 batch 损失为 Σ(来源权重×单图合成损失)/(batch 大小×0.9211)。分母不使用当前 batch 权重和，因此纯 trainadd batch 梯度约为等量纯原图 batch 的一半，不会自行抵消。按加权目标计算，trainadd 占 512/5976≈8.57%。验证 loss 不应用 trainadd 权重。CSV 中来源损失是加权前、按该来源样本平均的合成损失；trainloss 才是来源加权且固定归一化的训练目标。

# 优化、验证和产物

随机种子 42。AdamW：基础学习率 1e-4、权重衰减 0.05；偏置、归一化等参数在优化器中属于不衰减组。物理 batch=3、验证 batch=1、8 个 DataLoader workers，不使用梯度累计，不丢最后不足一批的数据。6488/3 向上取整为每轮 2163 个优化步。前 3 轮共 6489 步线性预热，从 1e-4×0.001＝1e-7 升到 1e-4；之后按 power=0.9 的多项式曲线衰减，最低 1e-6。40 轮计划 86520 步。采用 BF16 和梯度范数裁剪 1.0。

每轮完整验证固定 1368 张。把所有有效像素累计成 int64 的 8×8 混淆矩阵，行是真值、列是预测；每类 IoU＝TP/(TP＋FP＋FN)，八类算术平均为 mIoU，同时记录 Precision、Recall、像素准确率。以未舍入验证 mIoU 选择 best；预热后连续 8 轮未提升则早停。tqdm 展示训练与验证进度，训练显示 trainloss、学习率与梯度范数，验证显示 valloss。

每轮 CSV 路径为 outputs/dinov3_vitl16_upernet_aic_trainadd/epoch_metrics.csv，含 trainloss、valloss、五项 train/val 损失分量、原图/trainadd 损失及数量、mIoU、每类 IoU/Precision/Recall、学习率和像素准确率。checkpoints/best.pth 是按验证 mIoU 选出的下游权重；checkpoints/last.pth 还保存优化器、调度器和随机数状态，可显式续训。两者不重复保存冻结 DINO 主干，恢复或推理仍需原始主干权重。已有输出目录时，新的正式训练拒绝覆盖，必须显式使用 --resume。

# 已完成验收、启动和待办

部署时已通过数据清单、尺寸、对齐、增强同步、类别映射、Ignore、来源 0.5 梯度比例、真实 GPU batch 3 前向/反向/参数更新/验证步、有限损失及梯度、冻结主干无梯度、实际训练循环与 CSV 字段检查。部署时服务器 GPU 为 RTX 3090（24 GiB），smoke 峰值已分配显存约 17.67 GiB，不需要降到 batch 2。单 batch smoke trainloss≈1.24331、valloss≈1.33728 仅证明代码可运行，不能当作模型性能或收敛证据。交付验收时没有正式 outputs 目录，也没有启动正式 tmux 训练会话。

正式运行：先进入 /root/autodl-tmp/aic/code3/baseline_v2，再执行 bash scripts/launch_formal.sh；观察进度执行 tmux attach -t aic_dino_upernet_v2。时间戳日志在 logs/。启动前再次检查 GPU 空闲和磁盘空间。凭据仅存用户本地 D:\aic\ssh.txt，不应复制到代码、日志或交接材料。

待办顺序：正式训练并观察 trainloss、valloss、mIoU、Barren/Vehicle 等每类指标；保存运行配置、代码快照、环境版本和 best/last；在相同验证集比较旧 Mask2Former 与新 UPerNet，特别看小车辆、荒地和边界；若要跑 test2，另实现预测、内部 ID→官方 ID、单通道同名同尺寸 PNG 及 ZIP 校验，并为后续融合保留各类概率图。改模型或 loss 时建立新实验输出，不覆盖此基线。

# 外部数据与模型融合的技术路线

LoveDA 与伪标签属于后续可独立对照的数据扩展路线，不是 baseline_v2 当前训练输入。历史 v5 曾用 LoveDA Train 与按 Vehicle 覆盖率选出的 AIC 清晰图混合训练，并沿用独立 AIC 验证集；若复用，应先核对 LoveDA→AIC 的类别映射、混合比例、采样次数以及对应 checkpoint 和日志。伪标签路线应明确教师权重、置信筛选、忽略像素、来源权重与预热曲线，并保留原始训练/验证集的独立性。不要把这些实验的最佳权重或指标写成 baseline_v2 的结果。

结果融合可将 DINOv3＋UPerNet、旧 DINOv3＋Mask2Former、YOLO 或 SAM3 的 test2 输出转换到统一的官方类别顺序、1024×1024 尺寸和文件名。每个模型最好保存八类逐像素概率图、argmax mask、最大置信度，以及可选的前两类概率差/熵；先在固定验证集校准概率和类别级融合权重，再在 test2 上应用相同规则。硬 mask 投票可以作为对照，但不能用它恢复各类别的完整概率信息。融合产物要记录输入模型 checkpoint、推理增强、后处理和权重，确保可以复现。

# 历史路线与核对来源

旧路线位于 baseline_v1 及本地 D:\aic\2026aic：DINOv3＋Mask2Former。v4 是清洗原图＋trainadd，v5 从 v4 best.pth 出发，历史探索中加入 LoveDA 与 Vehicle 丰富的 AIC 图，后续还有 resume15；另有伪标签训练、YOLO 和 SAM3 预测供融合研究。它们的训练数据、验证分数、权重和线上成绩须回查各自 CSV、配置与 checkpoint，不能移用到 baseline_v2。baseline_v2 是从原始 DINO 预训练权重开始的独立结构对照。

主要依据：D:\aic\无人机低空航拍图像语义分割-2.pdf 第 1–5 页；D:\aic\useless\Label.txt；D:\aic\baseline_v2_stage\ 下的配置与实现（服务器同名项目）；D:\aic\2026aic\docs\checkpoint-lineage.md。

