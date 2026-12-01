# Trainadd 图像接入

处理后的 1027 张图像位于 `/root/autodl-tmp/aic/trainadd`。文件名恢复为原始训练图像名，例如 `0557.png`，因此它可以直接使用 `/root/autodl-tmp/aic/train/masks/0557.png` 作为标签。

- 原始训练清单：`/root/autodl-tmp/aic/splits/v1/train.txt`（5597 张）
- 处理图像清单：`/root/autodl-tmp/aic/splits/v1/trainadd.txt`（1027 张）
- 验证清单：`/root/autodl-tmp/aic/splits/v1/val.txt`（1399 张，保持不变）

两个训练清单中的文件名有意重复，因为图像分别从 `train/images` 和 `trainadd` 读取；标签均从 `train/masks` 读取。使用 `ConcatDataset` 拼接后共有 6624 个训练样本。

在 `code4` 目录下激活环境后，当前加权训练入口可通过以下参数启用：

```bash
source scripts/activate_env.sh
python -m baseline.weighted_train --trainadd --output-dir baseline/outputs/barren_weight2_trainadd
```

`--trainadd` 为可选参数，不传时仍读取原来的 5597 张训练图像。训练前建议先运行 `--smoke-only --trainadd`；这会读取一张处理图像及其原始标签，但不会启动完整训练。
