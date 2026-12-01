# SAM3 60% + DINO epoch25 40% 逐图结果融合

固定使用原始 SAM3.1 E17 最佳权重和原始单 DINO 第 25 轮权重；不使用 FFT 权重，不训练网络。

## 运行

```bash
cd /root/autodl-tmp/aic/code5
bash run_test3.sh
```

后台运行（不要与上面的前台命令同时运行）：

```bash
cd /root/autodl-tmp/aic/code5
mkdir -p logs
nohup bash run_test3.sh > logs/launcher.log 2>&1 &
```

查看进度：

```bash
tail -n 30 -f /root/autodl-tmp/aic/code5/logs/fusion_test3.log
cat /root/autodl-tmp/aic/code5/outputs/sam3_60_dino25_40_test3/status.json
```

确认旧进程已退出后，断点续跑：

```bash
cd /root/autodl-tmp/aic/code5
bash run_test3.sh --resume
```

最终提交包：

```
/root/autodl-tmp/aic/code5/outputs/sam3_60_dino25_40_test3/sam3_60_dino25_40_test3.zip
```

ZIP 根目录直接包含原图片同名 PNG，无额外 masks 目录。每张为 1024×1024、单通道 uint8、官方类别 ID 1～8。

## 实现

两个常驻子进程分别使用现有 SAM3 和 DINO 的 Python 环境。每个模型只加载一次，依次处理同一张图片：

1. SAM3 沿用原图像预处理、七类提示、FPN 分类模块、高分辨率细化及输出偏置；最终 logits 插值至 1024，再以 float32 Softmax 转为八类概率。
2. 通过一个 float32 NPY 缓冲文件传递该图的 SAM3 概率，约 32 MiB。
3. DINO 沿用原图像预处理和 Mask2Former `semantic_scores`，按类别之和归一化；全零得分退化为均匀分布。
4. float32 计算 `0.6 * SAM + 0.4 * DINO`，argmax 后加 1，PNG 直接写入 ZIP 分片，随即清理本图缓存。
5. 全部完成后合并 ZIP 分片，检查文件名、数量、CRC、尺寸、模式和类别值，原子发布最终 ZIP。

不保存整套测试概率；最多保留一张图的 SAM3 概率。两模型依次执行前向，推理结束释放各自的空闲 CUDA 缓冲。`--offload-idle` 可将闲置模型转到 CPU，以额外传输耗时换取显存；此设置必须从新输出目录启动，并在续跑时保持一致。

同时暂存当前图约 1 MiB 的 SAM3 原始 mask，用于保持单模型指标与 logits argmax 一致。极少数像素的不同 logits 经 float32 Softmax 后可能舍入为完全相等或极接近的概率；程序对概率差不超过 1e-5 的排序差异只记录告警，融合仍使用原始 float32 概率公式，不进行强行改值。概率和偏差大于 2e-6、但不超过 1e-3 时也只告警；非有限值、明显未归一化、实质排序异常仍会报错。这些诊断检查优化已通过 6 项测试。

原有 `/root/autodl-tmp/aic/code2` 和 `/root/autodl-tmp/aic/code4/sam3.1` 的代码、环境、权重必须保留，本目录直接复用它们。SAM3 基础权重和适配权重校验固定 SHA256；DINO 强制检查 epoch25、模型配置和冻结 backbone 的 SHA256。

## 续跑与记录

每完成 32 张提交一个 ZIP 分片。中断后 `--resume` 检查输入图片、代码、权重和参数的哈希，只跳过完整且通过校验的分片；最后未提交的分片会重跑，最多 32 张。最终 ZIP 完成后再次 `--resume` 只检查结果，不重复推理。

`status.json` 的 `completed_images` 指已提交的可恢复图数，`processed_images` 指当前处理数。`shards/*.json` 记录各图耗时、端点一致性、类别像素数和单进程显存峰值。`summary.json` 记录最终 ZIP 哈希与总数。单进程显存峰值不能直接当作整卡同时峰值。

所有输出目录默认禁止覆盖，同一目录有进程锁。此实现没有 TTA、温度搜索、分类别融合权重或额外后处理。

## 小规模验证

```bash
cd /root/autodl-tmp/aic/code5
bash run_test3.sh --max-images 4 --checkpoint-every 2 --output-dir outputs/smoke4
```

该命令只处理 4 张，不是完整提交。测试记录单独放在 `outputs/smoke4`。

已完成真实权重的 4 图验证：SAM3 与 DINO 分别和原始推理脚本的 mask 逐像素相同，概率归一化后的单模型端点差异均为 0。整卡每 0.2 秒采样的显存峰值为 8159 MiB。已模拟第二个 ZIP 分片中断，续跑保留第一个分片并重建第二个，最终 PNG 字节完全一致；改变融合权重的续跑请求被拒绝。完整报告在 `outputs/verification.json`。完整 test_3 尚未启动。

## v1 验证集对比

`run_val_v1.sh` 使用 `/root/splits/v1/val.txt` 的 1368 张，图片来自 `/root/train/images`，标签来自 `/root/train/masks`。同一张图只前向一次 SAM3、一次 DINO，同时统计 SAM3、DINO25、SAM60/DINO40 三组结果。统计时忽略官方标签 0，先对全数据集累加混淆矩阵，再求八类 mIoU；不平均每张图的 mIoU，不加入训练增强或 TTA。

```bash
cd /root/autodl-tmp/aic/code5
bash run_val_v1.sh
# 已有进程运行时只查看日志，不要重复启动：
tail -n 20 -f logs/val_v1_full.log
# 如果中断，确认旧进程退出后：
bash run_val_v1.sh --resume
```

结果目录 `outputs/val_v1_sam60_dino40`：

- `summary.json`：总 mIoU、准确率、每类 IoU/Precision/Recall、融合增减百分点。
- `comparison.csv`、`per_class_comparison.csv`：三模型总体和逐类对比。
- `sam_confusion.csv`、`dino_confusion.csv`、`fusion_confusion.csv`：行是真值、列是预测。
- `per_image.jsonl`：每张图三组混淆矩阵和纠错/误改像素数，也是逐图断点续跑记录。
- `progress_metrics.json`：每 20 张更新一次的部分数据统计，不能当作最终分数。

这 1368 张均参与过 DINO25 和 SAM3 E17 的历史训练，因此本次是已见数据上的诊断性比较，不能直接推算线上泛化收益。

本轮已完成并从逐图混淆矩阵独立复算：SAM3 mIoU 0.8016208591，DINO25 0.8291404960，SAM60/DINO40 0.8204919802。融合相对 SAM3 增加 1.8871 个百分点，相对 DINO 减少 0.8649 个百分点。结果已保存，无需重复运行。运行时源码哈希和检查优化前的源码备份保留用于追溯；后续仅更新了诊断检查，不改变概率或融合公式。
