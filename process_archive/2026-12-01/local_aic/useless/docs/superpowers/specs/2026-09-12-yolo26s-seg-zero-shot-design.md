# YOLO26s-seg 预训练零样本验证设计

## 目标与边界

- 仅在服务器 `/root/autodl-tmp/aic/code/zero2` 中工作，不修改 `zero`、`zero1`、训练代码、数据集或划分。
- 使用原始预训练权重 `/root/autodl-tmp/aic/code/models/yolo26s-seg.pt`，任务固定为 `segment`，不训练、不微调。
- 沿用现有 Fold0 1399 张验证图片、官方标签 ID 和 `common.metrics` 评分实现。
- 本次不维护 Markdown 报告内容；核心产物为指标 JSON、逐图指标 CSV、混淆矩阵及解析后的映射。

## 必要修改

1. 将 `zero2` 内部导入、默认路径和测试预期全部改为 `zero2`，入口命名改为 YOLO26s-seg 对应名称。
2. 所有模型加载统一使用 `YOLO(..., task="segment")`。
3. 将旧的 `semantic_mask` 读取替换为标准实例分割输出：`result.boxes.cls`、`result.boxes.conf` 和 `result.masks.data`。
4. 把实例掩码栅格化为 1024×1024 的 AIC 官方稠密标签图。无实例像素默认为 Background（ID 1）；发生重叠时高置信度实例覆盖低置信度实例。
5. 模型推理显式采用 `conf=0.25`、`augment=False`、`retina_masks=True`；批大小继续由命令行 `--batch` 控制。
6. 重写映射配置，使其完整覆盖模型实际 COCO 80 类，并在运行时严格核验名称集合。

## COCO 80 类到 AIC 8 类的冻结映射

- Vehicle（ID 8）：`bicycle`、`car`、`motorcycle`、`airplane`、`bus`、`train`、`truck`、`boat`。
- Vegetation（ID 6）：`potted plant`。
- Background（ID 1）：其余 71 个 COCO 类。
- 无直接 COCO 来源类：Building（ID 2）、Road（ID 3）、Water（ID 4）、Barren（ID 5）、Agricultural（ID 7）。

`boat` 的实例区域表示船体，因此映射到 Vehicle，而不是把船体像素错误标为 Water。农产品类别和 `potted plant` 不映射 Agricultural，因为赛题 Agricultural 指农业用地；只有 `potted plant` 的植物实例区域映射 Vegetation。

## 验证策略

- 单元测试覆盖：80 类完整性、目标 ID 合法性、实例为空、掩码缩放、置信度覆盖顺序、输出路径隔离、正式验证集数量。
- 首先运行测试；随后在有 GPU 时运行少量 smoke 验证，检查输出形状、类别范围和显存开销。
- smoke 通过后再给出正式 Fold0 命令；未经确认不启动耗时的 1399 张正式验证。

