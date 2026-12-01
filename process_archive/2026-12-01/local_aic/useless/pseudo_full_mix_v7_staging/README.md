# V7: 全量混合伪标签微调

本目录是独立于 v6 的实验。模型从 LoveDA/Vehicle v5 `best.pth` 加载，重新建立 AdamW 优化器；DINOv3 backbone 冻结，Adapter 和 Mask2Former 继续训练。旧 v6 目录及输出均不修改。

每轮使用 1,280 张 test2 一致且高置信伪标签、5,464 张清洗后原图，以及 1,024 张仍属于清洗后训练名单的 trainadd 模糊图，总计 7,768 条记录。原图与其模糊版都保留；另外 3 张 trainadd 不使用。验证集固定为 1,368 张清洗后的 AIC 原始图，绝不进入训练。伪标签像素值 0 被现有数据加载器当作忽略像素。

保持 v6 的图像增强、损失和匹配、Barren 分类权重 1.5、batch 3、BF16、梯度裁剪 1.0。每轮所有记录各使用一次，按种子和 epoch 确定性打乱，无梯度累计。伪标签来源权重按优化步在前 2 轮从 0.5 线性升到 2.0。来源损失按当前 batch 样本数汇总，再除以当前 batch 大小及全数据期望平均权重；纯伪标签 batch 不会抵消来源权重。学习率前 1 轮从 1e-6 预热到 1e-5，随后多项式衰减至 1e-6。最多 6 轮，至少训练 4 轮；伪标签权重达到 2.0 后才统计连续 2 轮未提升的早停。

启动前已要求初始验证 mIoU 与 v5 的 0.807009 相差不超过 0.002。正式训练会再次进行该校验。每轮验证，按 mIoU 保存 `best.pth`，每轮保存含优化器、调度器和随机状态的 `last.pth`。日志和 `epoch_metrics.csv` 包含训练损失、验证损失、三来源损失和样本数、学习率、伪标签权重及各类别 IoU/Precision/Recall。

```bash
cd /root/autodl-tmp/aic/code3/baseline_v1/pseudo_full_mix_v7
bash scripts/launch_pseudo_v7.sh
tmux attach -t aic_pseudo_full_v7
```

输出：`outputs/v5best_test2_pseudo_full_mix_v7/`。如进程意外中断，确认没有运行中的同名任务后，使用：

```bash
source env.sh
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m scripts.train_pseudo_v7 --config configs/pseudo_v7.yaml --resume outputs/v5best_test2_pseudo_full_mix_v7/checkpoints/last.pth
```

注意：训练加权目标与未加权验证 loss 的数值不能直接等同比较。伪标签 Barren 保留率较低，整体伪标签加权不保证改善该类；应同时观察 Barren 的 IoU、Precision 与 Recall。
