# Codex Task — Barren Error Analysis v1

你现在需要继续处理 AIC 无人机低空航拍语义分割项目。

本次任务只做 **Barren（官方类别 ID=5）错误分析**。目标是搞清楚当前已经训练完成的 **YOLO26l-sem Baseline v1** 为什么 Barren 的 IoU 明显低于其他类别，并据此为下一轮训练策略提供证据。

请优先利用你此前在该 AIC 项目中的已有上下文、AutoDL 服务器上的真实项目目录、已经冻结备份的 YOLO26l-sem Baseline v1、真实的 best.pt、split v1、训练代码、label mapping、metrics 实现和结果文件，自行识别正确路径和文件。

如果服务器上的真实目录、文件名或输出结构与此前计划略有不同，以真实服务器内容为准，不要机械依赖本 Prompt 中的示例路径。

## 一、严格边界

本次：

- 不训练；
- 不 resume；
- 不修改 Baseline v1；
- 不修改官方数据；
- 不修改 split；
- 不使用 Test1；
- 不生成 submission；
- 不做伪标签。

目标只有一个：

> 用 Baseline v1 的 best.pt 在固定 Fold0 Validation 上重新做一次离线错误分析，找出 Barren 的主要混淆来源、错误类型、面积相关性和典型失败样本。

## 二、登录服务器

本地 AIC 项目根目录中已有 SSH 登录信息。请复用你此前已经使用过的安全 SSH 登录方式。

ssh登录指令和密码在ssh2.txt文件中，不是ssh.txt，不要进入ssh.txt对应的服务器，要进入ssh2.txt对应的服务器

安全要求：

- 不打印 SSH 密码；
- 不把密码写入脚本、日志、README 或配置；
- 不上传 SSH txt；
- 不把 credential 放进任何分析结果；
- 如果无法安全登录，停止并报告。

登录后所有分析代码和输出都在 AutoDL 服务器数据盘中完成。

## 三、确认当前 Baseline v1

首先只读确认：

- 正确的 YOLO26l-sem Baseline v1；
- 正确的 best.pt；
- 正确的固定 split v1；
- Validation = Fold0；
- Val 数量 = 1399；
- Official label：
  - 0 Ignore
  - 1 Background
  - 2 Building
  - 3 Road
  - 4 Water
  - 5 Barren
  - 6 Vegetation
  - 7 Agricultural
  - 8 Vehicle
- YOLO training label：
  - 255 Ignore
  - 0~7 对应 Official 1~8

优先复用项目中已经验证过的 prediction extraction、label mapping、official mIoU、confusion matrix、path utilities，避免重新写一套可能不一致的逻辑。

确认 Baseline v1 当前记录的 Barren IoU 约为 0.506，整体 mIoU 约为 0.807。真实数值以服务器正式结果为准。

如果发现 best.pt、split 或实验身份无法确认，停止，不要猜。

## 四、新增独立 Analysis 模块

不要修改已冻结的训练入口和正式 evaluator。

在现有 code 工程中新增独立分析目录，例如：

```text
code/
└── analysis/
    ├── analyze_barren_errors.py
    └── __init__.py
```

输出放到独立目录，例如：

```text
code/outputs/analysis/barren_error_v1/
```

本次分析逻辑与 Baseline 正式训练代码分离。

## 五、重新跑一次完整 Fold0 Validation

使用：

- Baseline v1 的 best.pt
- 固定 Fold0
- 1399 张 Validation
- 原始分辨率 1024×1024
- 单模型
- 单尺度
- 无 TTA
- 无额外增强

重新获得每张图的 semantic prediction。

不要把预测写回官方 dataset。

如需保存中间预测，只保存到本次 analysis 输出目录。

## 六、Official Metric 处理

Ground Truth 使用官方 ID 0~8。

YOLO prediction 如果是训练 ID 0~7，则转换为：

```text
official_prediction = yolo_prediction + 1
```

评价时 GT==0 全部 Ignore，不进入 Barren TP/FP/FN 和 confusion。

Barren official ID = 5。

对每张图计算：

- gt_barren_pixels
- gt_barren_ratio
- pred_barren_pixels
- pred_barren_ratio
- TP
- FP
- FN
- precision
- recall
- IoU

注意所有除法的 zero denominator 处理。

## 七、生成逐图 Barren 统计

输出：

```text
per_image_barren_metrics.csv
```

至少包含：

```text
filename
gt_barren_pixels
gt_barren_ratio
pred_barren_pixels
pred_barren_ratio
tp
fp
fn
precision
recall
iou
```

建议额外增加：

```text
has_gt_barren
has_pred_barren
dominant_barren_missed_as
dominant_false_barren_from
```

定义：

- dominant_barren_missed_as：对 GT=Barren 但预测错误的像素，统计主要被预测成哪个类别。
- dominant_false_barren_from：对 Pred=Barren 但 GT 不是 Barren 的像素，统计主要来自哪个真实类别。

## 八、统计 Barren 的两个方向混淆

### 1. True Barren → Predicted Class

统计所有真实 Barren 像素最终被预测成什么，输出：

```text
barren_gt_confusion.csv
```

字段至少：

- predicted_class_id
- predicted_class_name
- pixel_count
- share_of_true_barren

这张表用于回答：

> 真正的 Barren 主要被漏到哪个类别？

### 2. Predicted Barren ← True Class

统计所有被模型预测成 Barren 的像素实际是什么，输出：

```text
barren_pred_confusion.csv
```

字段至少：

- true_class_id
- true_class_name
- pixel_count
- share_of_predicted_barren

这张表用于回答：

> Barren 的误检主要来自哪个真实类别？

## 九、全局 Barren Summary

生成：

```text
barren_summary.json
```

至少包含：

- total_val_images
- images_with_gt_barren
- images_with_pred_barren
- total_gt_barren_pixels
- total_pred_barren_pixels
- global_tp
- global_fp
- global_fn
- global_precision
- global_recall
- global_iou
- top GT→Pred confusion classes
- top True→Pred Barren confusion classes

并将结果与 Baseline v1 正式记录中的 Barren IoU 交叉核对。

如果重新计算出的全局 Barren IoU 与原正式结果存在明显差异，停止进一步结论，先排查 label mapping、Ignore、prediction resize、class offset、model checkpoint、evaluator。

## 十、按 Barren 面积比例分桶

只对 GT Barren > 0 的验证图片分析。

根据 gt_barren_ratio 使用以下固定区间：

```text
(0, 1%]
(1%, 5%]
(5%, 20%]
(20%, 50%]
(50%, 100%]
```

每个 bin 统计：

- image count
- mean IoU
- median IoU
- mean precision
- mean recall
- total TP
- total FP
- total FN
- pixel-weighted global IoU（如果方便）

输出：

```text
barren_area_bin_statistics.csv
```

目的：判断 Barren 的失败是否明显集中在小面积样本。

## 十一、筛选人工审查样本

不要只筛 Worst IoU。

分别生成：

### A. Worst IoU

从包含 GT Barren 的图片中选约 50 张。

### B. Highest FN

选约 50 张，用于看大量真实 Barren 被漏掉的场景。

### C. Highest FP

选约 50 张。允许 GT Barren=0 的图片进入这一组，用于看模型把其他类别错误当成 Barren 的场景。

### D. Best IoU

选约 20~30 张，作为模型识别成功的对照组。

同时生成：

```text
manual_review_priority.csv
```

将上述候选去重后整合，保留：

- filename
- source_group
- IoU
- precision
- recall
- gt ratio
- FP
- FN
- dominant missed-as class
- dominant false-from class

一张图属于多个组时可用 flags 标记。

## 十二、错误样本可视化

为人工审查样本生成清晰的 4-panel：

```text
Original RGB
Ground Truth
Prediction
Barren Error Overlay
```

Ground Truth 和 Prediction 使用同一套固定类别颜色。

Barren Error Overlay 必须清楚区分：

- True Positive Barren
- False Negative Barren
- False Positive Barren

图上标题至少标注：

- filename
- Barren IoU
- Precision
- Recall
- GT Barren ratio
- FP pixels
- FN pixels
- dominant Barren missed-as class
- dominant false-Barren source class

所有可视化只写入：

```text
outputs/analysis/barren_error_v1/
```

绝不覆盖原图或 mask。

## 十三、生成 Contact Sheets

至少生成：

```text
contact_sheets/
├── worst_iou_*.jpg
├── highest_fn_*.jpg
├── highest_fp_*.jpg
└── best_iou_*.jpg
```

每个缩略图下方尽量标：

- filename
- IoU
- Precision
- Recall

如果一页太密，可以拆成多页。

## 十四、额外统计主要混淆 pair

根据真实 confusion 排名，生成：

```text
barren_confusion_pair_summary.csv
```

至少覆盖实际排名靠前的：

- Barren → 其他类
- 其他类 → Barren

优先关注 Background、Agricultural、Vegetation、Road，但不要预设结论；以真实结果为准。

字段可包含：

- source_class
- target_class
- pixel_count
- share_of_source_class
- share_of_target_prediction（如果合理）

## 十五、可选：简单图像域特征

这是可选项，不要让它拖慢主任务。

对于 GT Barren > 0 的图片，可以记录：

- brightness
- contrast
- saturation

比较 Barren IoU 较高与较低样本是否存在明显差异。

如果实现简单，可以输出：

```text
barren_visual_statistics.csv
```

不做复杂 embedding clustering，不调用额外大模型，不因为这个可选项延迟主任务。

## 十六、不要第一版就做重型 Component Analysis

之前 Dataset Audit 已经做过 connected components。

本次第一版优先：

- per-image；
- per-pixel confusion；
- area ratio bins；
- manual visualization。

不要假设 connected component == 一个真实物体。

如果最终发现小面积 Barren 明显更差，再在后续单独做 component-level analysis。

## 十七、自动生成分析报告

生成：

```text
BARREN_ERROR_ANALYSIS_REPORT.md
```

至少包含：

### 1. Baseline Identity

- 使用哪个 best.pt
- 对应哪个 split
- Validation 数
- Baseline 原始 mIoU
- Baseline 原始 Barren IoU

### 2. Global Barren Metrics

- Precision
- Recall
- IoU
- TP
- FP
- FN

### 3. Barren → Other Classes

完整表格，并指出排名最高的几个错误去向。

### 4. Other Classes → Barren

完整表格，并指出主要 FP 来源。

### 5. Area Dependence

列出各 Barren 面积区间的：

- count
- IoU
- Precision
- Recall

明确判断 Barren 是否存在明显“小面积越难”的现象。

### 6. Worst Cases

总结 Worst IoU、Highest FN、Highest FP 样本统计。程序无法自动判断视觉语义时，明确写“需要人工查看 contact sheets”，不要编造原因。

### 7. Best Cases

总结 Barren 识别较好的样本，用于和失败样本对照。

### 8. Evidence for Next Training Step

根据当前真实数据给出条件性建议，例如：

- 如果主要是 FN + 小区域失败：sampling / Dice / Focal 值得测试；
- 如果主要是 Background↔Barren：需要改善负样本判别，不宜暴力提高 Barren 权重；
- 如果主要是 Agricultural↔Barren：后续重点考虑纹理/颜色/语义区分；
- 如果大面积 Barren 同样很差：更可能是 representation / category separability 问题；
- 如果错误随亮度/色调变化明显：后续测试 color augmentation。

必须明确区分：

- 程序直接统计得到的事实；
- 从数字推断的可能原因；
- 仍需人工确认的视觉模式。

## 十八、推荐输出结构

```text
code/outputs/analysis/barren_error_v1/
├── BARREN_ERROR_ANALYSIS_REPORT.md
├── barren_summary.json
├── per_image_barren_metrics.csv
├── barren_gt_confusion.csv
├── barren_pred_confusion.csv
├── barren_confusion_pair_summary.csv
├── barren_area_bin_statistics.csv
├── manual_review_priority.csv
├── worst_iou/
├── highest_fn/
├── highest_fp/
├── best_iou/
└── contact_sheets/
```

如果项目真实路径规范不同，可合理适配。

## 十九、代码质量要求

- 使用 pathlib；
- 复用项目现有 metrics / mapping / inference helper；
- 不复制大量重复逻辑；
- 结果可重复；
- 文件排序稳定；
- 固定必要 seed；
- 使用 tqdm；
- 推理使用 `torch.inference_mode()` 或 `torch.no_grad()`；
- 使用合理 batch，以稳定优先；
- 保持最终预测为 1024×1024；
- 不修改模型权重；
- 不写入官方 dataset；
- 如果没必要长期保存全部 1399 张 raw prediction，可以边推理边统计，只保存人工审查所需样本。

## 二十、执行和验收

不要只写代码，完成后实际运行完整 Fold0。

必须检查：

1. Val image count = 1399。
2. 使用的是正确 best.pt。
3. 使用的是固定 Fold0。
4. Ignore=0 正确排除。
5. Barren official ID=5 正确。
6. 全局 Barren IoU 与 Baseline 正式结果一致，允许正常浮点差异。
7. TP / FP / FN 非负且逻辑一致。
8. confusion 两个方向统计总数可对账。
9. per-image CSV 能正常读取。
10. area-bin 所有 GT Barren > 0 图片只出现一次。
11. Worst / FN / FP / Best 样本都生成成功。
12. Contact sheets 可正常打开。
13. 没有修改训练代码。
14. 没有修改 best.pt。
15. 没有修改官方数据。
16. 没有运行 Test1。
17. 没有启动任何训练。

## 二十一、最终向我汇报

完成后输出简洁但完整的总结：

### Baseline

- best checkpoint
- Validation 数
- overall mIoU
- Barren IoU

### Barren

- Precision
- Recall
- IoU
- TP
- FP
- FN

### Main GT Barren Errors

列出：

- Barren → class
- pixel %

排名前几项。

### Main False Barren Sources

列出：

- True class → Barren
- pixel %

排名前几项。

### Area Analysis

给出各面积 bin 的：

- image count
- IoU
- precision
- recall

明确回答：

> 小面积 Barren 是否明显更难？

### Manual Review

- Worst IoU 图片数量
- Highest FN 图片数量
- Highest FP 图片数量
- Best IoU 对照数量
- contact sheet 路径
- manual_review_priority.csv 路径

### Evidence-based Interpretation

只依据实际结果指出：

- 当前更像“小区域问题”；
- “类别混淆问题”；
- “FP/Precision 问题”；
- “FN/Recall 问题”；
- 或多种问题同时存在。

不要在没有人工观察前声称具体地物外观就是原因。

### Safety

必须明确：

- Training executed: NO
- Test1 used: NO
- Official dataset modified: NO
- Split modified: NO
- Baseline model modified: NO

现在开始执行。
