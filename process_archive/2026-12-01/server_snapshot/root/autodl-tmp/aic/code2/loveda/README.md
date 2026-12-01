# DINO 第25轮权重：原数据与 LoveDA 联合微调

服务器目录：`/root/autodl-tmp/aic/code2/loveda`。

本目录复用上一级 `aic_dual_m2f` 和 `.venv`，不修改原模型实现。2026-10-30，用户确认服务器空闲后，运行验证已通过，并于北京时间12:55启动正式10轮训练。当前进度以`outputs/dino25_loveda10/status.json`和`logs/train.log`为准。

## 训练设置

- 从 `../outputs/dino_single_full35/last_epoch025_before_resume.pth` 加载原第25轮参数。
- DINOv3 backbone 冻结；SPM、Adapter、四尺度投影、Mask2Former、类别头和掩码头全部训练。
- 保留原模型的相邻 DINO block 融合与原8类类别权重。
- 全部来源使用现有普通8类 Mask2Former 匹配、分类、掩码、Dice及辅助分支损失。LoveDA不合并背景和车辆概率，不补伪标签；官方标签0仍然忽略，1～8映射到0～7。
- 原图是否含车辆由增强前真实mask中是否存在标签8决定。权重作用于整张图的主损失及辅助损失，不仅作用于车辆像素。随机裁剪可能移除车辆；日志记录每组增强后仍含车辆的次数，不强制改变增强方式。
- 每轮使用所有原样本，再作最少量补样。物理batch=2，梯度累积4次，每8张更新一次。
- 使用新AdamW和新学习率计划：学习率`1e-5`，250步预热，随后poly衰减，最低`1e-6`；weight decay=0.05。
- 额外训练10轮。不重新划分数据，所有指定LoveDA Val图片都用于训练；没有独立验证、早停或best权重。每轮原子更新同一个可恢复的`last.pt`，不再保存逐轮权重。

## 四组数据与每轮配比

按原全量训练的 `run_manifest.json` 读取原train和trainadd，避免把目录里的额外文件加入。

| 来源 | 唯一图片数 | 损失权重 | 每轮访问次数 |
|---|---:|---:|---:|
| train，无车辆 | 5037 | 0.35 | 5041 |
| train，含车辆 | 1795 | 0.7 | 1795 |
| trainadd | 1024 | 0.5 | 1215 |
| LoveDA Rural+Urban | 1669 | 1.0 | 1669 |
| 合计 | 9525 | — | 9720 |

因此每轮1215次更新、4860个物理batch，10轮12150次更新。

每个8张组都包含四种来源，主要通过`4+2+1+1`和`4+1+1+2`等组合动态轮换，组内和组间都随机打乱。先遍历每个来源的全部样本，再从新随机排列补样。数据源权重不参与抽样概率计算，避免重复加权。

损失先逐图乘数据源权重，再用固定整轮平均权重（上述配比约为0.544994856）归一化；每个物理batch的loss除以4再反传。不会分别按每个2张batch的权重和归一化。BatchNorm仍使用物理batch=2。

## 验证命令（本次已通过）

以下脚本会运行CPU测试、生成真实数据名单，并在独立`checks/runtime_*`目录进行两轮、每轮两次更新的GPU烟雾测试和恢复测试，最后验证两张图的ZIP推理输出。不会开始正式10轮任务，也不修改第25轮原权重。

```bash
cd /root/autodl-tmp/aic/code2/loveda
bash verify.sh
```

查看验证日志：

```bash
tail -n 40 -f /root/autodl-tmp/aic/code2/loveda/logs/verify.log
```

如只想准备数据及查看采样统计，不加载模型：

```bash
cd /root/autodl-tmp/aic/code2
source env.sh
python -m loveda.train --config loveda/config.yaml --prepare-only
```

首次生成`loveda/data_manifest.json`，包括原始名单来源、车辆分组、LoveDA真实路径及mask指纹。后续复用该名单。如果主动更改了数据，应在新实验前用`--prepare-only --rebuild-manifest`更新；不要在恢复同一训练时改名单。

## 验证通过后启动正式训练

前台运行：

```bash
cd /root/autodl-tmp/aic/code2/loveda
bash run_train.sh
```

后台运行：

```bash
cd /root/autodl-tmp/aic/code2/loveda
mkdir -p logs
nohup bash run_train.sh > logs/launcher.log 2>&1 &
```

查看训练日志：

```bash
tail -n 40 -f /root/autodl-tmp/aic/code2/loveda/logs/train.log
```

每轮记录四组实际访问次数、四组原始loss、主/辅助loss、增强后含车样本数、学习率和显存峰值。

## 输出与恢复

正式输出目录：`/root/autodl-tmp/aic/code2/loveda/outputs/dino25_loveda10`。

- 只保留`last.pt`一个检查点，兼容原`aic_dual_m2f.predict` ZIP推理。
- `last.pt`：含优化器、调度器和随机状态的恢复权重。
- `epoch_metrics.csv`、`epochs/epoch_*.json`：训练和采样统计。
- `resolved_config.yaml`、`run_manifest.json`、`status.json`：配置、来源和进度。

`last.pt`里的epoch编号为本次新增轮数1～10，不写成原任务的26～35。配置中保留第25轮初始化来源。

中断后恢复（重复未完成的那一轮）：

```bash
cd /root/autodl-tmp/aic/code2/loveda
nohup bash run_train.sh \
  --resume /root/autodl-tmp/aic/code2/loveda/outputs/dino25_loveda10/last.pt \
  > logs/launcher_resume.log 2>&1 &
```

如果第一轮尚未完成，没有last，直接重跑初始命令即可。若只想训练到新增第3轮先观察，在初始命令后加`--stop-after-epoch 3`；学习率仍按完整10轮计划，之后用last恢复。

## 当前验证状态

2026-10-30已按用户要求改为只保存`last.pt`。9项CPU回归测试通过，包括通过真实训练入口保存、恢复，并确认输出目录没有逐轮权重。当前旧进程在第4轮中暂停后已于北京时间16:51恢复；为保留这一轮的内存进度，`last_only_transition.py`会等本轮完整断点出现，再自动切换到新进程从第5轮继续。它会验证恢复后的参数更新，然后清理本实验输出目录中已有的`epoch_*.pth`副本。原第25轮来源权重和其他实验不受影响。

切换状态：`last_only_transition.json`；切换日志：`logs/last_only_transition.log`。状态变为`complete`后，正式输出目录只保留`last.pt`权重文件。此过程已配置为自动执行，无需手动重启训练。

2026-10-30运行验证已通过：8项CPU测试、真实数据和完整采样排程、两个短程epoch共4次GPU参数更新、恢复优化器及学习率状态、两张1024×1024八类PNG mask的ZIP推理输出。GPU短程训练峰值约18.9 GiB；完整训练的实际峰值仍以逐轮日志为准。原第25轮权重文件的SHA-256保持不变。

报告：`checks/latest_runtime_verification.json`；独立测试输出：`checks/runtime_20261030_045349_239310`。正式训练重新加载原第25轮权重，不使用短程测试权重。检查主要针对文件缺失、模型结构不兼容、非法标签、非有限loss/梯度及恢复状态不一致；没有浮点argmax一致性等与本训练无关的中断检查。
