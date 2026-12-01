# SAM E17：原数据与 LoveDA 追加训练 10 轮

目录：`/root/autodl-tmp/aic/code4/loveda`。复用相邻 `sam3.1` 的环境、官方基础权重和原 E17 模型实现。所有训练状态以本目录 `outputs/sam_e17_loveda10/status.json` 和 `logs/train.log` 为准。

## 模型与初始化

- 官方基础权重：`../sam3.1/model/sam3.1_multiplex.pt`。
- 起点：`../sam3.1/aic_e17_model_and_training_code/artifacts/checkpoint_best.pt`，即此前线上约 70.09 的 SAM 权重。E17 是实验名；该检查点内部 epoch=4（原五轮实验的零起始编号）。
- 严格保留原 Stage D 的 497 个可训练参数张量：视觉主干 block 0～19 冻结、20～31 训练；文本主干冻结；FPN 前三个尺度、Transformer encoder/decoder、原语义分割路径、校准头、高分辨率细化头和 output_bias 按原设置训练。
- 不更换网络结构；不增加 FFT、MixUp、CutMix、伪标签、蒸馏或 EMA。
- 与 DINO 那次一样，新建优化器和学习率计划，从原模型参数开始追加训练；不是恢复原 E17 已结束的优化器计划。此后本实验的断点恢复会恢复优化器、学习率和随机状态。

## 数据与权重

直接复用 DINO LoveDA 实验已经核对的 `code2/loveda/data_manifest.json`，不重新划分、不扫描加入额外图片。车组以增强前原始标注是否含官方类别 8 划分，trainadd 始终独立成组。

| 数据组 | 唯一图片数 | 整图损失权重 | 每轮访问次数 |
|---|---:|---:|---:|
| 原 train，无车辆 | 5037 | 0.35 | 5041 |
| 原 train，含车辆 | 1795 | 0.7 | 1795 |
| trainadd | 1024 | 0.5 | 1215 |
| LoveDA val：Rural+Urban | 1669 | 1.0 | 1669 |
| 合计 | 9525 | — | 9720 |

物理 batch=2，梯度累积4，每8张更新一次；每组8张涵盖全部四种来源，并尽量接近图片数量比例。每轮先访问全部唯一图片，再作最少补样。每轮1215次更新，10轮12150次。来源权重不再用于采样概率。

增强与 DINO 相同：同步水平/垂直翻转、90度旋转、轻量颜色、缩放裁剪、裸地/车辆稀有类别裁剪。原图1024×1024；增强后按原 SAM 输入规范缩放为1008×1008（14像素 patch），图像归一化至[-1,1]。官方0忽略，1～8正常监督；LoveDA没有车辆标注也仍开启全部8类，不合并背景/车辆概率，不作部分标签处理。

## 损失与优化

沿用 SAM stage2 原损失：`0.40 CE + 0.25 Dice + 0.10 Binary + 0.05 Presence + 0.15 Lovasz + 0.05 Boundary`。不套用 DINO 的 Mask2Former 匈牙利匹配损失。CE类别权重与原SAM、DINO相同：`[0.535,0.662,0.948,1.129,2.090,0.528,1.062,3.000]`。

每张图独立计算上述完整损失，再乘来源权重，物理batch求均值并除以固定整轮平均来源权重 `0.5449948559670782`；再除以4累积梯度。这样避免同一batch内不同来源被错误统一加权，也避免每2张重新按来源权重和归一化。所有来源使用同样的完整8类监督。

AdamW：所有可训练参数基础学习率1e-5，weight decay=0.05（偏置/归一化/嵌入等免衰减），250次更新预热，起始倍率0.1，随后poly(power=0.9)衰减至最低1e-6。BF16，梯度裁剪1.0，保留SAM现有activation checkpointing。冻结策略保持原SAM，学习率计划按DINO LoveDA实验统一。

追加10轮，不验证、不早停、不保存best。每轮只原子覆盖 `outputs/sam_e17_loveda10/last.pt`。epoch编号1～10表示本次追加轮次。检查点包含原E17继承参数、新参数、优化器、学习率、随机状态，兼容原SAM推理入口。

## 运行与日志

验证（短程真实GPU更新、恢复、ZIP推理，不启动正式十轮）：

```bash
cd /root/autodl-tmp/aic/code4/loveda
bash verify.sh
```

首次训练：

```bash
cd /root/autodl-tmp/aic/code4/loveda
nohup bash run_train.sh > logs/launcher.log 2>&1 &
```

查看日志：

```bash
tail -n 40 -f /root/autodl-tmp/aic/code4/loveda/logs/train.log
```

轮末断点恢复：

```bash
cd /root/autodl-tmp/aic/code4/loveda
nohup bash run_train.sh --resume outputs/sam_e17_loveda10/last.pt > logs/launcher_resume.log 2>&1 &
```

中断后从最后完成的整轮恢复，未完成的当轮重跑。可加 `--stop-after-epoch N` 在指定轮末暂停，完整10轮学习率计划保持不变。

训练输出还包括 `epoch_metrics.csv`、`epochs/epoch_*.json`（只存指标，不存逐轮权重）、配置及来源记录。短程验证报告在 `checks/latest_runtime_verification.json`，以实际报告判断通过情况；训练启动前不将短程验证权重用于正式训练。

## Batch 探测记录

2026-10-31测试batch=3、累积3：第一步峰值21.82 GiB，第二步在像素解码器反向传播时OOM。按用户指示，正式配置回到batch=2、累积4，不修改模型计算路径。此前batch=2短程训练及恢复已通过，恢复后峰值约17.38 GiB；最新验证结果以checks/latest_runtime_verification.json为准。

2026-10-31最终配置验证通过：四次真实GPU更新、保持原497个可训练张量、断点恢复、两张测试图片的旧推理入口与ZIP格式验证，原E17权重指纹不变。最终峰值17.3751 GiB。正式十轮于北京时间00:57:34从原E17权重启动，启动记录为`launch.json`；后续进度以训练日志为准。
