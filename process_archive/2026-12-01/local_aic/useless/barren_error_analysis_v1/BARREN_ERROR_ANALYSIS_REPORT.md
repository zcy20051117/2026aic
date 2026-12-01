# Barren Error Analysis Report v1

## 1. Baseline Identity

- best.pt: `/root/autodl-tmp/aic/code/outputs/train/yolo26l_sem_baseline_v1/weights/best.pt`
- best.pt SHA-256: `0d97be6fb3b8bea7cdf2c022b960bbbc9c89b4db4689a75ed8b4e1451eb30074`
- split: fixed v1 Fold0 (`6ce1613e15800f5d8a9ef4bbe46eb0997fd587376a94699d2cce523343d92f0a`)
- Validation images: 1399
- Baseline recorded mIoU: 0.807340000
- Baseline recorded Barren IoU: 0.505845428
- Independently recomputed mIoU: 0.807342555

## 2. Global Barren Metrics（程序直接统计）

- Precision: 0.706070106
- Recall: 0.640866765
- IoU: 0.505899626
- TP / FP / FN: 16995661 / 7075123 / 9524143
- GT Barren images / predicted Barren images: 220 / 272

## 3. Barren → Other Classes（程序直接统计）

| predicted_class_id | predicted_class_name | pixel_count | share_of_true_barren |
| --- | --- | --- | --- |
| 1 | Background | 5421799 | 0.204443 |
| 2 | Building | 222053 | 0.008373 |
| 3 | Road | 48456 | 0.001827 |
| 4 | Water | 214536 | 0.008090 |
| 5 | Barren | 16995661 | 0.640867 |
| 6 | Vegetation | 950955 | 0.035858 |
| 7 | Agricultural | 2666344 | 0.100542 |
| 8 | Vehicle | 0 | 0.000000 |

除正确预测为 Barren 的对角项外，表中像素数最高的类别就是主要漏检去向。

## 4. Other Classes → Barren（程序直接统计）

| true_class_id | true_class_name | pixel_count | share_of_predicted_barren |
| --- | --- | --- | --- |
| 1 | Background | 4458520 | 0.185225 |
| 2 | Building | 639235 | 0.026556 |
| 3 | Road | 26373 | 0.001096 |
| 4 | Water | 163345 | 0.006786 |
| 5 | Barren | 16995661 | 0.706070 |
| 6 | Vegetation | 1205494 | 0.050081 |
| 7 | Agricultural | 582156 | 0.024185 |
| 8 | Vehicle | 0 | 0.000000 |

除 Barren 对角项外，表中像素数最高的类别就是主要误检来源。

## 5. Area Dependence（程序直接统计与预设判据推断）

| area_bin | image_count | mean_iou | median_iou | mean_precision | mean_recall | pixel_weighted_iou |
| --- | --- | --- | --- | --- | --- | --- |
| (0,1%] | 39 | 0.164926 | 0.002746 | 0.280488 | 0.284746 | 0.064416 |
| (1%,5%] | 69 | 0.237958 | 0.149639 | 0.478988 | 0.324457 | 0.176648 |
| (5%,20%] | 66 | 0.363012 | 0.341841 | 0.650340 | 0.449575 | 0.377342 |
| (20%,50%] | 35 | 0.581009 | 0.675095 | 0.858781 | 0.629137 | 0.639636 |
| (50%,100%] | 11 | 0.759580 | 0.832638 | 0.958583 | 0.784839 | 0.776217 |

**基于数字的条件性判断：** 数据支持小面积 Barren 明显更难：两个不超过 5% 的 bin 的像素加权 IoU 均低于所有大于 5% 的非空 bin。

## 6. Worst / Highest-FN / Highest-FP Cases

| group | count | mean_iou | mean_precision | mean_recall | total_fp | total_fn |
| --- | --- | --- | --- | --- | --- | --- |
| worst_iou | 50 | 0.000654 | 0.066951 | 0.004544 | 844900 | 1959120 |
| highest_fn | 50 | 0.321896 | 0.701174 | 0.346969 | 832081 | 6390622 |
| highest_fp | 50 | 0.295233 | 0.345034 | 0.490654 | 5566846 | 1393899 |
| best_iou | 25 | 0.876085 | 0.947075 | 0.922679 | 364421 | 538059 |

这些排名是程序直接统计；程序无法仅凭像素指标可靠判断航拍场景的视觉语义原因。请人工查看 `contact_sheets/` 与对应分组目录，确认纹理、边界、色调、阴影或标注模式。

## 7. Best Cases

`best_iou` 组保留 25 张包含 GT Barren 且 IoU 最高的对照样本；请与失败组按相同颜色图例比较。

## 8. Evidence for Next Training Step

以下建议是由统计结果触发的实验假设，不是因果结论：

- 若全局 Recall 明显低于 Precision，且小面积 bin 更差，下一轮可单变量测试 Barren-aware sampling、Dice 或 Focal；每次只改变一个因素。
- 若主要 FP 来自 Background，不宜只暴力提高 Barren 权重，应优先检查负样本和两类边界。
- 若主要 FP/FN 与 Agricultural 或 Vegetation 成对出现，应针对纹理、颜色和语义可分性设计对照增强实验。
- `barren_visual_statistics.csv` 提供亮度、对比度、饱和度描述值；任何颜色增强决策仍需结合 contact sheets 人工确认。
- 大面积 Barren 若同样表现差，更支持 representation/category-separability 假设，而不是单纯的小目标面积假设。

## Evidence Boundary

- **事实：** CSV/JSON 中的像素计数、比例、指标、排名和 bin 汇总。
- **数字推断：** 上述按预设阈值产生的条件性训练建议。
- **仍需人工确认：** 具体视觉语义模式及其是否源于纹理、光照、场景或标注边界。
