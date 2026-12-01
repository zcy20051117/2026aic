# InternImage-L + UPerNet 冻结主干基线

本目录是独立的 AIC 8 类训练入口。引用 `code4/model/InternImage-master` 官方源码、完整 ADE20K 分割 checkpoint，以及原始数据和固定 split；不复制或修改这些文件，也不改 `code/code2/code3`。

## 方案

- 1024×1024 原图，Fold1–4 训练（5597 张），Fold0 验证（1399 张）；不做随机增强、resize 或 crop。
- 原始 mask `0` 是 ignore，原始 `1..8` 映射为模型 `0..7`。ignore 既不参与 loss，也不参与指标。
- 冻结 InternImage-L backbone；训练 UPerNet decode head 与 auxiliary head 的**全部参数**。这不是冻结 decoder，也不是全模型微调。
- 从 ADE20K checkpoint 载入 909 个匹配张量，只重新初始化 decode/auxiliary 两组 150→8 分类卷积的 4 个张量。此前零样本类别映射不参与本次训练或推理。
- 主 CE + 0.4×辅助 CE，AdamW，初始 LR `1e-4`，weight decay `0.05`，100 个 optimizer step warmup，随后线性衰减；5 epoch。每个 epoch 完整验证 Fold0，按 mIoU 保存 `best.pth`，另存 `last.pth`。固定 seed 42。
- BF16 用于训练头，冻结主干保持 FP32 以兼容 DCNv3；优先试真实 micro-batch 4，OOM 则依次试 2、1；梯度累积到有效 batch 8。只以显存为选批标准，不以 GPU 使用率为依据。

## 开卡后运行

在服务器执行：

```bash
cd /root/autodl-tmp/aic/code4
bash baseline/run.sh --smoke-only
bash baseline/run.sh
```

第二条命令会再次 smoke，然后自动选择最大的稳定 micro-batch 并开始 5 epoch 训练。首次开卡建议先看第一条命令结果。两个命令都在 `baseline/outputs/logs/launch_*.log` 留日志，可用 `tail -f` 查看。GPU 不可用时入口会明确报错，不会在 CPU 上误开训。

无卡容器当前的 RAM cgroup 上限只有 2 GiB，实际构建 InternImage-L 时曾被系统以 137 终止。入口会拒绝在这一上限下构建模型；开卡后也请确认容器 RAM 上限已提高。

如果需要固定 batch 或断点续训：

```bash
cd /root/autodl-tmp/aic/code4
source scripts/activate_env.sh
python -u -m baseline.train --batch-size 2
python -u -m baseline.train --batch-size 2 --resume baseline/outputs/frozen_backbone_v1/last.pth
```

resume 必须使用和原运行相同的 batch size、epoch 数。指标在 `baseline/outputs/frozen_backbone_v1/epoch_metrics.csv`；模型在同目录的 `best.pth`、`last.pth`。训练入口每 50 个 micro-batch 打印进度；每轮打印 mIoU、各类 IoU、像素准确率、耗时与显存峰值。

## 无卡时可执行的检查

```bash
cd /root/autodl-tmp/aic/code4
source scripts/activate_env.sh
python -m unittest discover -s baseline/tests -v
python -m compileall -q baseline
```

单张真实图前向、loss/backward、验证和显存测试需要 GPU；由 smoke 执行。脚本不启动超过 5 epoch 的长训，不处理 Test1 提交。

## Barren 权重 2 续训实验（2026-09-29）

原 50 轮训练位于 `baseline/outputs/batch8_epoch50`，最佳为第 42 轮。此实验仅从它的 `best.pth` 加载模型参数，重新创建 AdamW 和学习率计划，不覆盖原实验。Backbone 继续冻结，主头和辅助头的 barren 类（模型 ID 4）权重都设为 2，其余类为 1，ignore 仍为 255；训练图像仍无增强。

```bash
cd /root/autodl-tmp/aic/code4
source scripts/activate_env.sh
export OMP_NUM_THREADS=2
python -u -m baseline.weighted_train --batch-size 8 --smoke-only
python -u -m baseline.weighted_train --batch-size 8 --epochs 10 \
  --output-dir baseline/outputs/barren_weight2_from_best
```

实际训练已由 Codex 启动；**不要重复执行最后一条训练命令**。查看进度：

```bash
tail -f /root/autodl-tmp/aic/code4/baseline/outputs/logs/barren_weight2_run_20260929.log
```

每轮完整验证 Fold0，按无 TTA 的 mIoU 保存新目录中的 `best.pth`、`last.pth`；`epoch_metrics.csv` 含 barren 的 IoU、精确率和召回率。最多 10 轮，连续 4 轮没有提高 mIoU 则早停。首次学习率 `1e-5`，线性降至 `1e-6`。

训练结束后，分别对原版与加权模型运行完整 Fold0 的原图、四向翻转和 12 视图（翻转 × 亮度）评测：

```bash
python -u -m baseline.tta_eval \
  --checkpoint baseline/outputs/batch8_epoch50/best.pth \
  --output baseline/outputs/batch8_epoch50/tta_eval.json --batch-size 4
python -u -m baseline.tta_eval \
  --checkpoint baseline/outputs/barren_weight2_from_best/best.pth \
  --output baseline/outputs/barren_weight2_from_best/tta_eval.json --batch-size 4
```

TTA 只用于评测；每张图的翻转预测先还原坐标，再平均类别概率，不修改验证 mask。明暗变化能否提升以实际 Fold0 结果为准。
