# 荒地 Dice + Copy-Paste 实施计划

1. 新增 `barren_dice.py` 和对应测试。先写失败测试，验证完美预测趋近 0、忽略区域不影响结果、只针对荒地及梯度可回传；再实现兼容 MMSeg decode head 的 loss 模块。
2. 新增 `copy_paste.py` 和对应测试。先写失败测试，验证仅荒地像素被复制、ignore/建筑/道路等不被覆盖、原图不被原位修改和给定随机种子可复现；再实现训练集 wrapper。
3. 新增独立 `dice_copypaste_train.py` 和测试：验证固定 split、不使用 30% sampler、从 0.782456701 的权重加载、同时按 mIoU 与荒地 IoU 选权重、早停监控荒地 IoU、输出目录不覆盖；验证 CLI 与 checkpoint 元数据。
4. 本地全量单元测试通过后，仅上传新文件到 code4/baseline。服务器运行数据/模型/损失 smoke test，并记录显存；若 batch 8 OOM，则用 batch 4 + 累积 2 保持有效 batch 8，报告实际设置。
5. 启动独立最多 10 轮训练，在完整 Fold0 无 TTA 下与现有权重比较。后台监控失败和完成，保留所有旧 checkpoint，不自动替换部署权重。

环境无 Git 仓库，因此不能创建分支或提交；实验隔离通过新文件和新输出目录完成。
