# AIC 中间过程归档（2026-12-01）

本目录是项目所有者要求保存的**开发过程快照**，补充仓库原有 V4/V5 主线，不替代根目录的最终方案。包含成功实验、诊断脚本、旧版本、迁移工具及中间结果；各目录未必可直接组合运行。

## 目录导航

| 目录 | 来源与用途 |
| --- | --- |
| `local_aic/` | 本机 `D:\aic`，保留原相对路径，包括 `useless/` 中的历史代码 |
| `server_snapshot/root/autodl-tmp/aic/` | 用户本次指定服务器的 `code2`、`code3`、`code4`、`code5`、`code6` 等项目快照 |
| `server_snapshot/root/` 的其他目录 | 该服务器其他可读的脚本与划分列表 |
| `chat_workspace/` | 本聊天生成的迁移、续训、数据审计、报告及单文件推理代码 |
| `historical_memorization_bundle/` | 本地历史源码包解开的源码、配置及记录；保留当时的版本 |
| `documentation/` | 实验过程、目录索引、文件哈希及脱敏说明 |

从 [实验过程记录](documentation/EXPERIMENT_HISTORY.md) 开始阅读；文件级来源见 [file_manifest.json](documentation/file_manifest.json)。

## 归档边界

收集代码、配置、说明、样本名称列表、指标 JSON/CSV 和可用文本日志。图片、预测 mask、模型权重、数据压缩包、安装环境、缓存、Git 元数据及逐样本审计缓存不包含在内；超过 8 MiB 的单个文本文件也不包含在本次快照。Notebook 保留源码、清除输出。凭据文件排除，发现的密码/令牌字面量在归档副本中脱敏，原始文件未改动。

第三方 vendored 代码保留原始版权声明，其授权以各原始项目为准。不要将本归档中的旧脚本误当作已验证的统一部署入口。

## 阅读与复现

- 根目录原有 `v4_base/`、`v5_finetune/` 仍是仓库原主线。
- DINO-only 拟合实验优先查看 `chat_workspace/memorization_bundle/`、`memorization_extension.yaml` 和续训脚本。
- 可读单文件推理入口是 `chat_workspace/inference_single_file.py`，需要可信的完整 `best.pth`，以及 PyTorch、NumPy、Pillow。文件内含命令行帮助。
- `build_single_inference.py` 是曾经使用的压缩源码打包方案，已被 `build_readable_inference.py` 替代；保留它只是记录开发过程。
- 服务器原路径与本地绝对路径保留作来源证据，复现时需调整数据和权重位置；脱敏后的 SSH 工具需要自行配置凭据。

当前指定服务器上的 memorization 状态文件仍记录早期 epoch 1/max_epochs 20。这是磁盘快照中的历史状态，不能说明其进程仍在运行，也不能用来证明另一台 RTX PRO 6000 的最终训练结果。
