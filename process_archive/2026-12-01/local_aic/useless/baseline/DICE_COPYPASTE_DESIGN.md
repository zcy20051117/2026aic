# 荒地 Dice + Copy-Paste 实验设计（2026-09-29）

起点为 `outputs/barren_weight2_from_best/best.pth`（完整 Fold0 无 TTA mIoU 0.782456701，荒地 IoU 0.478822714）。仅加载模型参数，新建 AdamW 优化器。冻结 backbone，主头与辅助头继续使用荒地权重 2 的 CE；主头另外加 0.5 倍荒地 Soft Dice，ignore=255 不参与 Dice。保留 1024×1024、batch 8、有效 batch 8，学习率 1e-5 线性衰减至 1e-6，训练最多 10 轮。

不继续使用 30% 含荒地图像抽样。训练集仍是固定 Fold1–4 的 5597 张，验证集仍是固定 Fold0 的 1399 张。训练集每张图独立以 0.5 概率应用一次 Copy-Paste：从训练集中含荒地的图选择 donor，围绕一个荒地像素取 256×256 区域，只复制荒地类别的图像像素及标签；目标位置只允许覆盖 background 或 agricultural land，不覆盖 ignore 或其他类别。至少粘贴 256 像素，否则跳过该次增强。验证集完全不增强。所有随机种子为 42。

每轮完整无 TTA 验证并记录 mIoU、荒地 IoU/precision/recall、训练 loss、显存。分别保存 `best_miou.pth` 和 `best_barren_iou.pth`，另存 `last.pth`；连续 4 轮荒地 IoU 无提升则早停。新输出目录与全部旧权重隔离。先用单元测试验证 ignore、允许覆盖类别、Dice 数值和双最佳选择，再做真实 batch 的 loss/反传/显存 smoke test，然后才启动训练。
