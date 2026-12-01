# SAM3 Fold0 零样本评估任务

在 AutoDL 服务器的 `/root/autodl-tmp/aic/code2` 中完成本任务。开始前先检查现有项目结构、Fold0 验证集位置和 AIC 官方 evaluator 的实际用法；不要猜测数据路径、类别映射或 evaluator 的调用方式。

## 目标

建立一条**可复现、严格零样本**的 SAM3 语义分割推理与评估流程，并在固定的 Fold0 验证集（1,399 张）上给出首轮基线结果。工作重心是推理和评估，不是训练。

## 不可违反的约束

1. **SAM3 的唯一允许来源**是：
   `https://huggingface.co/Justin331/sam3/tree/main`

   只能从该仓库下载 SAM3 所需的完整 checkpoint 和必要配置。不得从任何其他 Hugging Face 仓库、GitHub、模型镜像、缓存路径或 URL 下载或替换 SAM3 权重。
2. **禁止下载额外数据**：只可使用现有 AIC 数据、现有 Fold0 划分和该允许仓库中的 SAM3 模型文件。不得下载外部图像、数据集、标注或伪标签。
3. 在 `/root/autodl-tmp/aic/code2` 下新建一个语义清晰的模型目录（建议 `/root/autodl-tmp/aic/code2/models/sam3_justin331_main/`），保存完整 checkpoint、配置和该模型所需的原始元数据。不要把权重散落在临时目录或 `zero` 目录中。
4. 主要实现放在 `/root/autodl-tmp/aic/code2/zero/`。本任务只能做**零样本推理/评估**：
   - 不训练；不微调；不反向传播；不保存训练权重。
   - 不运行正式 `Test1`，也不以任何形式用 Test1 选择方案。
   - 不查看或利用 Fold0 GT 来选择或修改 prompt、类别权重、阈值、后处理或融合规则。
5. 不要下载其他 SAM3 权重或额外数据；若允许仓库缺少完成推理所需的 checkpoint/配置，停止并明确报告缺失项，不要改用其他来源。

## 固定类别与 prompt

必须使用且只使用下列八个简洁英文概念，顺序即语义类别 ID：

```yaml
0: background
1: building
2: road
3: water
4: barren land
5: vegetation
6: agricultural land
7: vehicle
```

将它保存为版本化配置，例如 `code2/zero/configs/sam3_zero_v1_prompts.yaml`。不得扩写成长指令、同义词集或按图片改写 prompt。`background` 是正式候选类别，不是事后兜底标签。

## 固定、GT 无关的融合规则

在完整 Fold0 运行**之前**，把以下统一规则写入版本化配置和说明文件，并在之后完全固定：

1. 对每张图、每个上述 prompt 生成并保存同一空间尺寸、同一数值语义的 score/probability map。
2. 先在不访问 Fold0 标注、不查看 Fold0 指标的前提下，确定一个对所有图都相同的融合流程（包括 score 归一化方式、可能的固定阈值、重叠处理、背景判定和 tie-break）。
3. 使用该流程将八个 score map 融合为一张 8 类语义标签图；标签 ID 必须严格遵循上表。
4. 不允许根据任何 Fold0 GT、IoU、单图效果或 confusion matrix 再调 prompt、阈值、权重、后处理或融合逻辑。

推荐的首轮规则是尽量无参数的逐像素 `argmax`：先对八个类别采用同一、预先定义的 score 标定方式，再取最大分数；平分时取较小类别 ID。只有模型输出机制确实要求阈值时才可加入阈值，且阈值必须在 smoke test 的任何 GT 评估前写死，并记录选择的非 GT 理由。无论采用何规则，都要逐步写清，确保可复跑。

## 实施与运行顺序

1. 先盘点 `code2` 中已有内容、现有 AIC 数据与 Fold0 的准确清单，以及官方 evaluator 的输入格式。复用项目现有的类别/掩码约定，不能自行假设。
2. 从唯一允许的 HF 仓库取得模型，记录：HF repo URL、精确 revision/commit、下载时间、每个关键模型/配置文件的 SHA-256、文件大小和相对路径。若使用 `git-lfs`、`huggingface_hub` 或下载脚本，也将精确命令/版本记入环境记录。
3. 在 `code2/zero` 实现模块化零样本流程：数据枚举、SAM3 加载、逐 prompt score-map 推理、固定融合、标签导出、评估、可视化、运行记录。保证一次运行可从配置复现，不需要人工逐图干预。
4. 先跑一个小型 smoke test（建议固定取验证清单中前 8 或前 16 张，不按内容挑选）。仅检查模型加载、8 个 score map、融合标签、输出格式、官方 evaluator 联通、速度和显存；其评估数字只能用于确认流程能运行，绝不能用于调参。
5. smoke test 成功后，以同一份 prompt 与融合配置完整运行全部固定 Fold0 1,399 张。完整运行前打印并保存配置 hash，完整运行后验证处理图数恰为 1,399。

## 必须保存的输出

所有本轮产物必须位于：

```text
/root/autodl-tmp/aic/code2/zero/outputs/sam3_zero_v1/
```

建议采用如下清晰目录（可在不改变信息内容的前提下微调文件名）：

```text
sam3_zero_v1/
├── run_manifest.json              # 数据清单、图数、时间、命令、git 状态/commit
├── environment.txt                # Python/CUDA/PyTorch/SAM3/依赖版本、GPU
├── model_provenance.json          # 允许仓库 URL、revision、SHA-256、文件大小
├── prompt_config.yaml             # 八个固定 prompt 与类别 ID
├── fusion_rule.yaml               # 完整固定融合规则、阈值和 tie-break
├── logs/
├── score_maps/                    # 每图、每个 prompt 的原始或无损 score map，附格式说明
├── predictions/                   # 每图最终 8 类语义标签图
├── metrics/
│   ├── official_summary.json
│   ├── per_image_metrics.csv
│   ├── confusion_matrix.csv
│   └── evaluator_stdout.txt
├── visualizations/                # 输入、预测、GT（仅评估展示）、可读叠图/调色板图
└── README.md                       # 复现命令、目录说明、限制和结果摘要
```

若 score map 过大，可采用 `.npz` 等无损压缩格式，但必须保留每图每 prompt 的完整数值，写明数组维度、dtype、数值范围、prompt/类别映射和恢复方式。不可只保留最终 argmax 图。

## 评估与报告要求

必须调用项目现有的 **AIC 官方 evaluator**，不得用自写指标替代官方结果。将官方 evaluator 的原始标准输出完整保存，并导出/报告：

- 8 个类别各自的 IoU（包括 Background）；
- mIoU；
- pixel accuracy；
- 8×8 confusion matrix，行列类别及类别 ID 清晰标注；
- 每张图片的指标（至少 pixel accuracy 和可定义的 per-image IoU/mIoU；无 GT 类别应使用明确且稳定的记法，如 `NaN`，并说明）；
- 端到端速度：总时长、每图平均/中位数时间，以及清楚区分模型推理、融合、I/O、评估（如可测）；
- GPU 型号、峰值显存与测量方式；
- 至少若干固定样例的可视化。样例必须按预先固定的文件名/索引规则选择，而不是按好坏挑选；每个样例应包含原图、预测、GT 和叠图，GT 仅用于评估/展示。

在 `README.md` 顶部写清本结果是 `sam3_zero_v1` 的冻结零样本基线，并说明：Fold0 GT 未参与任何 prompt、阈值或融合规则选择；正式 Test1 未运行。

## 验收清单

完成前逐项核对并在最终报告中简洁说明：

- [ ] 模型仅来自 `Justin331/sam3` 的指定链接，且 provenance 中可核验 revision 与 SHA-256。
- [ ] 模型文件位于 `code2` 下独立、清晰的模型目录。
- [ ] 代码主要位于 `code2/zero`，未训练、未微调、未运行 Test1。
- [ ] 固定八类 prompt 包含 `background`，类别顺序与导出标签一致。
- [ ] 融合规则在完整 Fold0 前冻结，且没有依据 Fold0 GT 调参。
- [ ] 先完成固定小样本 smoke test，再完成恰好 1,399 张 Fold0 验证图的运行。
- [ ] 所有要求的原始 score map、预测、官方指标、逐图结果、confusion matrix、速度/显存、可视化、环境与复现信息均保存在 `outputs/sam3_zero_v1`。

遇到缺失文件、模型接口不匹配、官方 evaluator 不可用或内存不足时，先保留日志并报告具体证据与最小阻塞点；不要用替代权重、外部数据、训练/微调或 GT 驱动调参来绕过。
