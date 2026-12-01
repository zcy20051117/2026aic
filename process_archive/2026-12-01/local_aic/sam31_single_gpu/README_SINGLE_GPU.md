# 单卡 RTX 3090 运行说明

项目目录：`/root/autodl-tmp/aic/code4/sam3.1`

## 当前状态

- 验证与推理使用单个 Python 进程、`CUDA_VISIBLE_DEVICES=0`、BF16。
- 当前验证默认 `batch=1`、`num_workers=2`，完整基础权重到位后再实测调大。
- 2026-10-26 已上传并校验完整基础权重。test3 推理使用 `batch=4`、BF16、
  2 个 workers；真实权重 smoke test 的峰值 allocated 为 14.88 GiB，
  reserved 为 16.19 GiB。两张对照图与 batch=1 的像素一致率超过 99.97%。
  该配置用于推理，不代表训练 batch=4 的显存已经通过测试。
- 原四卡启动脚本已备份到 `backups/launchers_before_single_gpu/`。
- 训练脚本已改为单进程，暂定 `batch=1, grad_accum=16`，与原来的
  `4 GPU × batch 1 × grad_accum 4` 保持相同名义有效 batch 16。
  这不保证数值逐步一致；单卡训练前反向显存尚未测试，也没有启动正式训练。
- 原伪标签 loss 实现明确要求 batch=1，不能仅删除检查就调大训练 batch。

## 基础权重位置

将匹配 E17 的 `sam3.1_multiplex.pt` 放到：

```text
/root/autodl-tmp/aic/code4/sam3.1/model/sam3.1_multiplex.pt
```

原包记录的 SHA256：
`0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6`

可用 `SAM31_BASE_CHECKPOINT=/绝对路径/文件.pt` 覆盖上述默认位置。
E17 的 `artifacts/checkpoint_best.pt` 只包含部分训练参数，不能单独恢复完整模型。

## Test3 推理

```bash
cd /root/autodl-tmp/aic/code4/sam3.1
bash run_test3_e17_single_gpu.sh
```

默认输入 `/root/test_3/images`，3594 张。已存在非空输出时脚本拒绝覆盖；
中断续跑可加 `--resume`。mask 和 ZIP 位于 `outputs/e17_test3_single3090/`，
ZIP 文件名为 `sam31_e17_test3_submission.zip`。日志在 `logs/test3_时间.log`，
推理阶段进度同时记录在输出目录的 `progress.json`。

基础权重加载时报告缺少第四个 neck 分支的四个卷积参数；源码
`SAM3VLBackbone(scalp=1)` 会舍弃该分支输出，E17 仅使用前三层 FPN。
此项已核对，不影响当前语义分割输出。

## 验证

基础权重齐全后，先检查输入，再做少量真实权重 smoke test：

```bash
cd /root/autodl-tmp/aic/code4/sam3.1
bash run_validate_e17_single_gpu.sh --preflight-only
bash run_validate_e17_single_gpu.sh --max-images 4
```

完整运行入口为 `bash run_validate_e17_single_gpu.sh`，有 tqdm、逐类
IoU/Precision/Recall、val loss 和 mIoU；结果写入 `outputs/e17_validation_时间/`，
日志写入 `logs/validation_时间.log`。

默认使用 `/root/splits/v1/val.txt` 的 1368 张图，但它们全部出现在原 E17
训练所用的 1399 张清单中，因此分数用于复现/诊断，不能视为独立验证性能。

## 已做的显存估测

`outputs/single3090_profile_20261026_b1/report.json`：E17 的 497 份已训练参数已加载，
其余基础参数使用明确初始化的随机值。真实图像、batch=1、4 张图，前向及 loss
计算通过；CUDA 峰值 allocated 7.02 GiB、reserved 7.38 GiB。

这是缺少预训练基础权重时的结构显存估测，不是正式模型验证，不输出 mIoU，
也不是训练前反向显存测试。基础权重到位后需重做真实模型 smoke test。

## 后续训练

如果复现原 E17 训练过程，还需 E09 `checkpoint_calibrated.pt` 和清单中的
1796 张原版高置信伪标签 mask。若另开实验从现有 E17 best 继续训练，则不必用
E09 初始化，但必须先确定新的训练数据及独立验证划分；不能把两种流程混为一谈。
