# v7 实验验收记录

- 目标：从 v5 best 独立训练全量混合伪标签模型，不覆盖 v6。
- 旧 v6 最佳验证 mIoU：0.813196556616923（epoch 3）。
- v5 起始验证 mIoU：0.8070090757611029，验证 loss：24.837703776485913。
- 服务器单元测试：88 passed, 1 warning。
- 真实 GPU smoke：一个 batch 同时包含 pseudo/aic/hard，各 1 张，完成前向、加权 loss、反向、裁剪和优化步。
- 正式训练：见 `logs/train_pseudo_v7.log` 和 `outputs/v5best_test2_pseudo_full_mix_v7/epoch_metrics.csv`。

本轮保持既有伪标签筛选阈值；不将验证 mIoU 的提升直接解释为线上测试集提分。训练完成后比较 v6 最佳与 v7 最佳的总 mIoU，以及 Barren IoU、Precision、Recall。
