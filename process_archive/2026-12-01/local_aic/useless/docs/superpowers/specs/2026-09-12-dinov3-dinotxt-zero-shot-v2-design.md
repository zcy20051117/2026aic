# DINOv3 ViT-L/16 DINO.txt 零训练语义分割设计

## 目标

在服务器 `/root/autodl-tmp/aic/code3/zero` 中生成一套独立、可核验的 AIC Fold0 零训练评估代码。模型固定为 Meta DINOv3 ViT-L/16 LVD-1689M 与官方 DINO.txt 视觉头/文本编码器，不训练、不微调、不构造 AIC prototype，不修改任何权重、官方仓库、数据、划分或 YOLO 基线。

## 已核验输入

- 工作根目录：`/root/autodl-tmp/aic/code3`
- 官方仓库：`/root/autodl-tmp/aic/code3/models/dinov3-main`
- Hugging Face backbone：`models/dinov3/model.safetensors`
  - SHA-256：`dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179`
- 官方 PyTorch backbone：`models/dinov3/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth`
  - 大小：1,213,050,671 字节
  - SHA-256：`8aa4cbddda325040fc78db2c272754af6ebe8ff2c55f6ec4f1964d8890f66035`
- 官方 DINO.txt 权重：`models/dinov3/dinov3_vitl16_dinotxt_vision_head_and_text_encoder-a442d8f5.pth`
  - 大小：2,253,936,683 字节
  - SHA-256：`a442d8f52a3a7ad715bf6b7d8117fb3a84d54249389b0a13f6956cd0d2eca4f0`
- 官方 BPE：`models/dinov3/bpe_simple_vocab_16e6.txt.gz`
  - 大小：1,356,917 字节
  - SHA-256：`924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a`
- 固定 Fold0：`/root/autodl-tmp/aic/splits/v1/val.txt`，1399 张
- 官方指标实现：`/root/autodl-tmp/aic/code/common/metrics.py`
- YOLO 参考指标：`/root/autodl-tmp/aic/code/outputs/train/yolo26l_sem_baseline_v1/best_metrics.json`

当前官方仓库由 ZIP 解压而来，不含 `.git`，因此 repo commit 记录为不可用，不伪造 commit。

## 实现结构

所有新增代码和结果只写入 `/root/autodl-tmp/aic/code3/zero`：

```text
zero/
├── __init__.py
├── config.yaml
├── preflight.py
├── aic_dataset.py
├── dinotxt_adapter.py
├── evaluate_zero.py
├── README.md
├── tests/
└── outputs/
```

- `preflight.py`：核验文件、SHA、Fold0 数量、官方源码入口、依赖和 CUDA 状态；无 GPU 时允许完成静态预检，但 smoke/formal 明确拒绝运行。
- `aic_dataset.py`：只读加载固定 Fold0 RGB 图片与官方 mask；在内存中处理 Official ID 0 Ignore。
- `dinotxt_adapter.py`：调用官方 `dinov3.hub.dinotxt.dinov3_vitl16_dinotxt_tet1280d20h24l`，复用官方 DINO.txt 推理算法，不重新实现模型。
- `evaluate_zero.py`：提供 `preflight`、`smoke`、`formal` 三种模式，调用既有 `common.metrics` 计算官方8类指标并生成要求的结果文件。
- `tests/`：只测试 CPU 可验证的路径、配置、数据映射、指标一致性、滑窗布局和安全约束，不加载大模型。

## 冻结推理协议

严格采用服务器上官方 `dinotxt_segmentation_inference.ipynb` 的第一版默认协议：

- 类名固定为：`background`、`building`、`road`、`water`、`barren land`、`vegetation`、`agricultural land`、`vehicle`
- 复用 notebook 中完整的 80 个 CLIP prompt templates，不根据 Fold0 修改
- ImageNet mean/std normalization
- 短边 bicubic resize 到 512；AIC 图片为正方形，因此输入为 512×512
- sliding-window 模式
- window side = 384
- stride = 192
- patch size = 16
- 窗口重叠区域对各类 cosine-softmax 结果取平均
- bilinear 恢复到 GT 的 1024×1024，再 argmax 得到内部类别 ID 0～7
- GT Official ID 0 仅在内存中排除；Official ID 1～8 映射为内部 ID 0～7
- `model.eval()`、`torch.inference_mode()`、全部参数 `requires_grad=False`
- 不创建 optimizer，不调用 backward，不使用 TTA、ensemble 或 GT 引导调参

官方 notebook 按单图滑窗工作，因此本实验不人为增加图像 batch；文本特征只在运行开始时编码一次。

## 运行与输出

1. 无 GPU 阶段运行 CPU 单元测试和 `preflight` 静态检查。
2. 用户开卡后运行固定前8张 Fold0 smoke；检查模型加载、输出形状、有限值、类别范围、Ignore、显存和权重前后 SHA。
3. smoke 通过后才允许运行 `formal` 1399 张；不运行 Test1。
4. 正式结果固定写入 `zero/outputs/dinov3_vitl16_zero_v1`，已有非空正式目录时拒绝覆盖。
5. 输出 `metrics.json`、`per_class_iou.csv`、`confusion_matrix.csv/png`、`per_image_metrics.csv`、`runtime.json`、`model_info.json`、`resolved_config.yaml`、`ZERO_SHOT_REPORT.md` 和少量可视化样本。

## 错误处理与安全

- 任一权重 SHA 不符、Fold0 不是1399张、路径落入 Test1、输出越界、预测含 NaN/Inf 或权重/划分/数据快照变化时立即失败。
- 缺少 DINO.txt 必需组件时生成 `ZERO_SHOT_FEASIBILITY_REPORT.md`，不伪造 mIoU。
- 缺少依赖时只报告具体包，不重装 PyTorch/CUDA，不自动联网下载。
- 仅 smoke/formal 要求 CUDA；preflight 和测试在当前无卡状态可运行。

## 验收

- CPU 单元测试全部通过。
- 静态预检准确识别当前 CUDA 不可用，同时确认三项官方权重、固定划分和源码完整。
- GPU smoke 后验证 8×8 confusion matrix、逐类 IoU、8类算术 mIoU与 Pixel Accuracy 可重算一致。
- 权重、split、官方数据和 YOLO 基线运行前后不变；训练、backward、Test1 与 submission 均未执行。

