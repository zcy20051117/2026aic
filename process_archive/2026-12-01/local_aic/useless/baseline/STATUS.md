# Baseline 状态（2026-09-28）

## 已完成

- 所有新代码位于 `code4/baseline`，复用 `code4` 原有源码、checkpoint 和独立 Python 环境；没有改动其他项目或原始数据。
- 服务器端 `python -m compileall -q baseline` 通过；`python -m unittest discover -s baseline/tests -v` 为 13/13 通过；`bash -n baseline/run.sh` 通过。
- 实际固定 split：Train 5597，Fold0 Val 1399，重叠 0；实际样本为 RGB `3×1024×1024`、mask `1×1024×1024`。
- 完整 ADE20K checkpoint 可读取，含 913 个张量：backbone 831、decode 74、auxiliary 8。
- 低内存模型结构检查：8 类模型共有 913 个键，909 个与 checkpoint 名称和形状匹配；仅 decode/auxiliary 的 4 个 150 类分类层形状不匹配，将重新初始化为 8 类。
- 官方配置的 CE 权重：主头 1.0、辅助头 0.4。

## 尚未完成 / 不应开训

- 当前容器无 CUDA GPU，且 RAM cgroup 上限仅 2 GiB。普通 CPU 实例化大模型两次被系统以 137 终止。内存映射加载仍不能让完整模型在 2 GiB 内存中实例化，因此启动入口加入内存保护。
- 因此尚未完成真实 GPU 模型加载、DCNv3 forward/backward、1024 图像训练 step、batch 4/2/1 显存探测或完整 Fold0 验证；也没有启动正式训练。

开卡并确认容器 RAM 上限提高后，先运行 `bash baseline/run.sh --smoke-only`。smoke 通过，再运行 `bash baseline/run.sh` 开始 5 epoch。以真实运行结果为最终准据。
