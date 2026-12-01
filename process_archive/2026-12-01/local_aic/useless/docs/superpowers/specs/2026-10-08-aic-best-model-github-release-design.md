# AIC 最优模型复现仓库发布设计

## 目标

建立一个可公开发布的 GitHub 仓库，完整复现当前最优权重的训练和测试链路：`trainadd` 数据准备、V4 clean-hard 基座训练、V5 LoveDA + Vehicle 微调、V5 `resume15` 续训，以及验证、预测和提交格式检查。

仓库地址：`https://github.com/zcy20051117/2026aic.git`。

## 收录范围

收录以下现有实现及其必要的单元测试和说明：

1. `baseline/prepare_trainadd.py`、`baseline/trainadd_data.py`、`baseline/verify_trainadd.py`，作为 `trainadd` 处理和核验逻辑。
2. `barren_clean_hard_v4_staging/`，作为 V4 基座训练实现。
3. `loveda_mix_v5_staging/`，作为 V5 训练、LoveDA/AIC 数据混合和 `resume15` 续训实现。
4. 与 V4/V5 对应的预测、评估、提交格式验证和测试代码。
5. 从原始数据准备至最终 `best.pth` 的顺序化 README 与配置说明。

## 明确排除范围

- `pseudo_agree_v6_staging/` 和 `pseudo_full_mix_v7_staging/`，以及其他未带来最终最佳结果的伪标签实验。
- 原始数据集、处理后数据、模型权重（包括 `*.pth`）、日志、输出、提交 ZIP、缓存和 Python 字节码。
- 凭据、SSH 配置和任何本机或远程账号信息，例如 `ssh*.txt`、`.env`、token、私钥和服务器专用路径。
- 第三方 DINOv3 源码副本；README 仅记录其依赖来源和安装要求，避免重复发布整个第三方项目。

## 仓库结构

```text
2026aic/
  README.md
  LICENSE
  .gitignore
  requirements.txt
  configs/
    v4_base.yaml
    v5_finetune.yaml
    v5_resume15.yaml
  data_prep/
    prepare_trainadd.py
    trainadd_data.py
    verify_trainadd.py
    prepare_loveda_mix.py
  src/aic_dino_m2f/
    shared model, data, loss, metrics and engine modules
  scripts/
    train_v4.py or launch_v4.sh
    train_v5.py or launch_v5.sh
    resume_v5.py or launch_v5_resume15.sh
    predict.py
    evaluate.py
    validate_prediction_format.py
  tests/
  docs/
    reproduction.md
    data-layout.md
    checkpoint-lineage.md
```

The exact implementation may retain a small number of well-named V4/V5 package
directories if deduplicating shared code would risk changing behavior. The README
must make the command sequence unambiguous regardless of this layout.

## 配置与路径策略

- 将机器专属的绝对路径移出受版本控制的启动命令。
- 版本化 YAML 仅使用相对路径或 `${AIC_DATA_ROOT}`、`${AIC_OUTPUT_ROOT}`、`${DINOV3_WEIGHTS}` 等环境变量占位符。
- 提供 `.env.example`（仅变量名和示例路径），不创建或提交真实 `.env`。
- 所有训练入口在缺失数据、起始权重或环境变量时给出明确错误，不静默下载、覆盖或删除任何内容。

## 文档与可复现流程

README 以“最快复现”开头，并链接至更详细文档。完整流程固定为：

1. 安装依赖并获得 DINOv3 预训练权重。
2. 按指定目录放置 AIC、LoveDA 与 `trainadd` 数据。
3. 运行 `trainadd` 准备/核验。
4. 训练 V4，并保存其验证集最优 `best.pth`。
5. 以 V4 `best.pth` 初始化 V5，生成 LoveDA/AIC 混合清单并训练。
6. 从 V5 指定 `last.pth` 生成 `resume15` 输出并继续训练，使用验证 mIoU 选出最终 `best.pth`。
7. 运行预测、评估与提交格式校验。

`docs/checkpoint-lineage.md` 将明确每个阶段的输入 checkpoint、输出 checkpoint、选优准则和续训状态（模型、优化器、调度器、随机数状态）。

## 发布前安全与质量门槛

1. 递归扫描待发布目录，确认不存在凭据模式、真实 SSH 主机信息或私有绝对路径。
2. 检查 `.gitignore` 覆盖权重、数据、输出、日志、缓存、备份文件和环境文件。
3. 静态检查 README 所引用的每个脚本和配置文件均存在。
4. 运行可在本地执行的单元测试；GPU/数据依赖测试应清楚标注跳过条件。
5. 初始化新 Git 仓库，检查暂存清单后，才设置 HTTPS remote 并推送 `main`。

## 不变性要求

整理过程不得修改现有 staging 目录、原始数据、远程服务器文件、模型权重或测试提交结果。发布仓库是从现有代码复制、去敏、文档化得到的独立目录。
