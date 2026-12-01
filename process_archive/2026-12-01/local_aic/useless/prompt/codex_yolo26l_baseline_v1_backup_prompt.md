# AIC 项目：YOLO26l-sem Baseline v1 完整备份与本地归档任务

你现在需要为已经完成训练的 AIC 无人机低空航拍语义分割项目中的 **YOLO26l-sem Baseline v1** 制作一份完整、可验证、可复现的本地备份。

这不是一次重新训练任务，也不是 Test1 推理任务。

你的首要原则是：

> **优先依据你在此前工作中的上下文、服务器上的真实目录结构、真实训练结果、真实代码、真实配置、真实模型权重和日志，自行判断哪些内容属于本次 Baseline v1，并完成完整归档。不要机械依赖我在本 Prompt 中预先猜测的每一个文件名或路径。**

如果服务器上的实际目录、文件名或输出结构与此前计划略有不同，应以真实服务器内容为准，并在最终报告中说明。

---

## 1. 总体目标

完成以下流程：

1. 在本地项目根目录中安全读取现有 SSH 登录信息。
2. 登录 AutoDL 服务器。
3. 只读检查当前 AIC 项目和已经完成的 YOLO26l-sem Baseline v1。
4. 根据服务器真实文件和你此前的工作上下文，识别这次实验实际依赖的全部代码、配置、模型、split、日志和结果。
5. 确认 best checkpoint、last checkpoint、初始 pretrained checkpoint 都存在且属于正确实验。
6. 验证训练结果、最佳 epoch、最佳 mIoU 等实验身份信息和服务器真实结果一致。
7. 为官方训练数据和 Test1 输入建立 SHA-256 manifest，但不要复制这些原始数据进入备份。
8. 在服务器创建一个独立的 reproducibility bundle。
9. 创建可复现实验说明和实验摘要。
10. 为 bundle 内所有正式文件生成内部 SHA-256 manifest。
11. 在服务器完成打包前和打包后的完整校验。
12. 生成 `.tar.gz` 归档。
13. 下载归档和对应 SHA-256 到 Windows 本地：
   `D:\aic\backups\`
14. 本地重新计算压缩包 SHA-256，与服务器结果逐字节比对。
15. 本地解包并再次验证内部 manifest。
16. 本地同时保留：
   - 长期归档压缩包；
   - 可直接浏览的解压版本。
17. 只有所有关键校验全部通过时，最终状态才允许写 `SUCCESS`。

---

## 2. SSH 与安全要求

当前 Codex CLI 运行在本地 AIC 项目中。

项目根目录内已有 SSH 相关 txt 文件，包含 AutoDL SSH 登录命令和密码。

请优先复用你此前已经使用过的安全 SSH 登录方式和已有辅助程序。

严格要求：

- 不要在终端打印完整 SSH txt。
- 不要输出密码。
- 不要把密码写入 Python、Shell、README、配置、日志或历史记录。
- 不要把 SSH txt 上传到服务器。
- 不要把任何 credential 放进备份包。
- 密码只能用于登录，优先在内存中读取和使用。
- 如果无法在不持久化密码的情况下安全登录，应停止并告诉我，不要创建明文密码脚本。

---

## 3. 先根据真实服务器状态确认实验

登录后先进行只读检查。

项目位于 AutoDL 数据盘中的 AIC 项目目录。你已经参与过前面的环境搭建、数据划分、YOLO26l-sem 训练，因此请结合：

- 你此前的工作上下文；
- 当前服务器目录；
- 训练输出；
- 日志；
- 配置；
- checkpoint；
- split；
- best metrics；

自行确认本次需要备份的实验。

重点确认：

- 这是 YOLO26l-sem 的 semantic segmentation 实验，而不是 instance segmentation。
- 使用的是固定 split v1。
- 当前 Train / Validation 数量与当时正式训练一致。
- best checkpoint 来自本次正式实验。
- last checkpoint 是本次实验最后训练状态。
- 当前训练结果文件中的最佳 epoch / mIoU 与此前完成的 Baseline v1 一致。
- Test1 尚未做正式提交推理，这属于正常状态。

如果发现服务器上存在多个相似实验目录，不要混合打包。

应通过：

- 路径；
- 配置；
- 时间；
- 日志；
- model name；
- split hash；
- metrics；

识别正确的 Baseline v1。

如果无法唯一确认，停止并向我说明，不要猜。

---

## 4. 服务器侧需要验收的内容

你需要自动识别并检查至少以下类别的内容。

### A. 完整项目源代码

必须包含本次实验真正依赖的所有项目内源码，而不是只备份一个训练入口。

包括但不限于：

- 训练代码；
- 自定义 semantic Trainer / Validator；
- metric 实现；
- label mapping 逻辑；
- callback；
- path/common 工具；
- split view 生成逻辑；
- batch probe / environment check；
- validation evaluator；
- Test1 inference；
- submission validator；
- 本次正式实验依赖的其他本地 Python 模块。

请通过 import 关系和实际目录自行检查依赖。

如果更稳妥，可以整体备份本项目的：

- `train/`
- `inference/`
- `common/`
- `scripts/`
- `configs/`

但需要排除缓存、训练输出和无关临时文件。

### B. 三类关键模型权重

必须保存：

1. 最初下载的官方 pretrained `yolo26l-sem` checkpoint；
2. 本次实验的 `best.pt`；
3. 本次实验的 `last.pt`。

分别记录：

- 实际路径；
- 文件大小；
- mtime；
- SHA-256。

并用当前正确 Python/Ultralytics 环境做安全的 load test：

- pretrained checkpoint 能加载；
- best.pt 能加载；
- task 确认为 semantic。

不要重新训练，不要跑 Test1。

### C. 正式 split

完整保存实际的 split v1 文件。

至少确保未来能够恢复：

- Train 文件列表；
- Validation 文件列表；
- fold assignment；
- split config；
- split report；
- 其他本次 split 正式生成的统计文件。

重新计算 fold assignment 的 SHA-256，并与此前冻结的 v1 记录核对。

如果 hash 不一致，应停止并报告。

不要重新生成 split。

### D. 训练配置和环境

保存实际存在的：

- dataset YAML；
- training YAML/config；
- resolved config；
- `args.yaml`；
- environment 信息；
- requirements；
- pip freeze / lock；
- `env.sh`；
- model information；
- 项目 README；
- 其他真正影响复现的配置。

环境记录至少应能恢复：

- OS；
- GPU；
- Driver；
- Python；
- PyTorch；
- CUDA；
- cuDNN；
- Ultralytics；
- 重要 Python 依赖版本。

不要备份 `.venv` 作为主要复现方式。

### E. 正式训练结果和日志

保存本次 Baseline v1 的真实结果，例如：

- `results.csv`
- `epoch_metrics.csv`
- `best_metrics.json`
- `results.png`
- confusion matrix
- validation metrics
- per-class IoU
- validation summary
- 正式训练日志
- 其他与本实验正式结果直接相关的文件

以服务器真实存在内容为准。

不要因为某个预期文件不存在就伪造。

如果某些结果没有生成，在 README 中如实说明。

---

## 5. 验证实验身份

请根据服务器真实文件自动核验：

- 最佳 epoch；
- best mIoU；
- 八个有效类别的 IoU；
- pixel accuracy（如果该实验有记录）；
- early stopping 状态；
- 最终训练 epoch；
- best.pt 与 best metrics 的对应关系。

重点：

- 从 `epoch_metrics.csv` 或实际等价结果中确认历史最高 mIoU 的 epoch。
- 与 `best_metrics.json` 等正式结果交叉核对。
- 如果日志中记录了 best checkpoint 保存时间/epoch，也一起核对。
- 不要仅依赖我在 Prompt 中提供的数字。
- 以服务器真实产物为事实来源。

如果真实结果与此前你自己完成训练时的记录明显冲突，停止并报告。

---

## 6. 数据集不进入备份，但必须建立 manifest

不要复制：

- 全部 Train images；
- 全部 Train masks；
- 全部 Test1 images；

进入 reproducibility bundle。

这些数据已经单独存在，本次备份只需要证明未来重新运行时使用的是同一份数据。

请为服务器上的正式训练数据生成稳定排序的 SHA-256 manifest。

### Training Dataset Manifest

对实际：

- Train images；
- Train masks；

全部文件进行 SHA-256。

manifest 保存：

`SHA256  相对于 AIC 项目根目录的路径`

不要仅保存服务器绝对路径。

同时生成摘要 JSON，包括：

- image count；
- mask count；
- 总文件数；
- 总字节数；
- manifest 生成时间；
- hash algorithm；
- 项目根目录参考；
- 数据目录相对路径。

### Test1 Manifest

Test1 尚未正式推理。

只对 500 张 Test1 input images 生成 SHA-256 manifest。

不要：

- 运行正式 Test1 inference；
- 创建预测；
- 创建 submission；
- 创建 pseudo labels。

---

## 7. 创建独立 reproducibility bundle

在服务器 AIC 项目的 `backups/` 下建立独立 staging 目录。

目录名使用清晰且稳定的：

`yolo26l_sem_baseline_v1_repro`

如果已经存在同名目录，先判断它是否是之前未完成的 staging。

不要静默覆盖。

如果确实需要重新构建，只允许清理 `backups/` 下的 staging 内容。

绝对不要删除或改动：

- 官方 Train；
- Test1；
- split；
- code 正式目录；
- 正式 outputs；
- best.pt；
- last.pt。

---

## 8. 推荐 bundle 结构

请根据真实文件自动适配，但建议整理为：

```text
yolo26l_sem_baseline_v1_repro/
├── README_REPRODUCE.md
├── EXPERIMENT_SUMMARY.json
├── MANIFEST.sha256
│
├── code/
│   ├── train/
│   ├── inference/
│   ├── common/
│   ├── scripts/
│   └── configs/
│
├── models/
│   ├── pretrained checkpoint
│   └── model information
│
├── weights/
│   ├── best.pt
│   └── last.pt
│
├── split/
│   └── complete split v1 metadata/files
│
├── results/
│   └── formal training results
│
├── validation/
│   └── formal validation outputs if present
│
├── environment/
│   └── environment/config/lock files
│
├── logs/
│   └── formal training logs
│
└── manifests/
    ├── dataset_manifest.sha256
    ├── dataset_manifest_summary.json
    └── test1_manifest.sha256
```

不要为了匹配这个示意结构而丢掉服务器上真实存在的重要文件。

---

## 9. 明确排除的内容

不要进入 bundle：

- `.venv/`
- `.cache/`
- `__pycache__/`
- `*.pyc`
- pip cache
- torch cache
- Hugging Face cache
- 临时下载文件
- symlink data view 中的完整官方数据
- overfit/smoke 临时 checkpoint，除非它们是正式复现所必需
- 无关实验
- 其他模型
- SSH 凭据
- SSH txt
- Train/Test1 原始 PNG 数据

如有符号链接，避免 tar 时意外跟随并把整个 dataset 打进去。

---

## 10. 创建 EXPERIMENT_SUMMARY.json

不要机械复制 Prompt 里的旧数字。

请从真实训练结果、配置和环境中自动生成。

至少包含：

- experiment name；
- task；
- model；
- pretrained model identity；
- split version；
- Train 数；
- Validation 数；
- Validation fold；
- input size；
- batch；
- workers；
- optimizer；
- resolved learning rate；
- weight decay；
- scheduler/warmup 信息；
- full fine-tune 状态；
- augmentation 状态；
- class weighting 状态；
- seed；
- max epochs；
- patience；
- 实际训练结束 epoch；
- best epoch；
- best mIoU；
- per-class IoU；
- pixel accuracy（如果存在）；
- pretrained checkpoint SHA-256；
- best.pt SHA-256；
- last.pt SHA-256；
- split assignment SHA-256；
- Python；
- PyTorch；
- CUDA；
- cuDNN；
- Ultralytics；
- GPU；
- NVIDIA Driver；
- 生成时间。

如果某项真实资料中无法确认，写 `null` 或明确标记 unknown，不要编造。

---

## 11. 创建 README_REPRODUCE.md

这份 README 要以“未来换一台 AutoDL 服务器重新运行”为目标。

至少说明：

### Experiment Identity
- 这是哪个 Baseline；
- 使用什么模型；
- 最佳结果；
- best checkpoint 是哪个。

### Dataset
- 官方数据不包含在包中；
- 未来应放到什么相对结构；
- 如何用 dataset manifest 验证数据一致性。

### Classes / Label Mapping
完整说明：
- Official label IDs；
- Ignore；
- YOLO training IDs；
- official ↔ YOLO 映射。

### Split
- split 版本；
- Train / Val 数；
- Validation fold；
- 如何验证 split hash。

### Environment
- 实际训练环境；
- 如何创建新 venv；
- 不建议直接复制旧 `.venv`；
- 如何根据 requirements-lock 恢复依赖。

### Model
- 初始 pretrained checkpoint；
- 来源信息；
- SHA-256；
- 为什么一并保存在 bundle 中。

### Training
根据真实代码/config给出可执行训练命令。

### Resume
说明如何从 `last.pt` 恢复。

### Validation
说明如何重新跑固定 Fold0，并按比赛官方 8-class mIoU 评估。

### Test1 Inference
说明系统开放提交后如何：
- 用 `best.pt`；
- 运行 inference；
- 运行 submission validator。

明确：
当前备份中没有正式 Test1 prediction。

### Final Metrics
写入真实：
- best epoch；
- mIoU；
- 8 类 IoU；
- pixel accuracy（如有）。

### Reproducibility Limits
明确说明：
即使：
- code
- config
- split
- seed
- checkpoint
- dependency versions
- dataset SHA

全部冻结，

不同：
- GPU
- driver
- CUDA
- cuDNN
- PyTorch kernel

仍可能导致极小数值差异。

目标是实验级高度可复现，不承诺不同硬件上逐 bit 完全一致。

---

## 12. 生成内部 MANIFEST.sha256

staging 完成后，对 bundle 内所有正式文件生成 SHA-256。

要求：

- 相对路径；
- 稳定排序；
- 不包含 `MANIFEST.sha256` 自身；
- 不跟随到 bundle 外部的数据 symlink。

生成后执行：

`sha256sum -c MANIFEST.sha256`

必须全部 PASS。

如有任何 FAIL，不要进入打包步骤。

---

## 13. 服务器打包前验收

在打包前自动检查：

- README_REPRODUCE.md 存在；
- EXPERIMENT_SUMMARY.json 存在；
- MANIFEST.sha256 存在；
- 完整正式训练代码存在；
- 自定义 semantic Trainer/Validator 依赖存在；
- inference 代码存在；
- submission validator 存在；
- pretrained checkpoint 存在；
- best.pt 存在；
- last.pt 存在；
- split v1 存在；
- 正式 metrics 存在；
- 环境 lock 存在；
- 日志存在。

同时检查 bundle 总大小和最大文件。

确认没有：

- 6996 张 Train images；
- 6996 张 masks；
- 500 张 Test1 images；
- `.venv`；
- cache；
- credential。

如果发现这些被误打入 staging，只清理 staging，不碰正式项目。

---

## 14. 服务器创建归档

在服务器的 AIC `backups/` 下创建：

`yolo26l_sem_baseline_v1_repro.tar.gz`

要求：

- archive 内顶层只有 `yolo26l_sem_baseline_v1_repro/`；
- 不写绝对路径；
- 不把整个 AIC 项目打包；
- 不跟随外部数据 symlink。

生成后：

1. 记录 archive size；
2. 计算 archive SHA-256；
3. 创建对应 `.sha256` sidecar；
4. `gzip -t`；
5. `tar -tzf` 抽查内容。

---

## 15. 服务器解包复验

打包后不要直接认为成功。

创建一个仅位于 `backups/` 下的临时验证目录。

将 archive 解压进去。

进入解压后的 bundle 根目录执行：

`sha256sum -c MANIFEST.sha256`

全部必须 PASS。

同时重新读取 `EXPERIMENT_SUMMARY.json`，确认它对应正确的 Baseline v1。

验证完成后可以删除这个临时验证目录，但不要删除正式 staging 或 archive。

---

## 16. 下载到 Windows 本地

服务器验证通过后，将：

- `yolo26l_sem_baseline_v1_repro.tar.gz`
- `yolo26l_sem_baseline_v1_repro.tar.gz.sha256`

安全下载到：

`D:\aic\backups\`

如果目录不存在则创建。

继续使用安全 SSH/SCP/SFTP 方式。

不要在命令行暴露密码。

---

## 17. 本地 archive SHA-256 验证

下载完成后，在 Windows 本地重新计算 archive SHA-256。

可以使用：

- PowerShell `Get-FileHash`；
- 或 Python `hashlib`。

必须与服务器 archive SHA-256 完全一致。

如果不同：

- 当前下载视为失败；
- 不进行后续“成功”报告；
- 重新下载并再次验证。

---

## 18. 本地解包并验证内部 manifest

本地解压后，应得到：

`D:\aic\backups\yolo26l_sem_baseline_v1_repro\`

如果需要临时验证目录可以使用，但最终希望同时保留：

1. `.tar.gz` 长期归档；
2. 解压后的可浏览目录。

在 Windows 本地重新验证 bundle 内 `MANIFEST.sha256`。

需要正确处理 Windows 路径分隔符。

全部正式文件必须 PASS。

至少额外确认：

- pretrained model 存在；
- best.pt 存在；
- last.pt 存在；
- train code 存在；
- custom semantic code 存在；
- inference 存在；
- submission validator 存在；
- split 存在；
- training metrics 存在；
- environment lock 存在；
- README_REPRODUCE.md 存在；
- EXPERIMENT_SUMMARY.json 存在。

---

## 19. 本地实验身份复核

从本地解压后的：

`EXPERIMENT_SUMMARY.json`

重新读取。

确认至少：

- model；
- task；
- Train / Validation 数；
- split version；
- best epoch；
- best mIoU；

与服务器打包前确认的真实实验一致。

不要依赖 Prompt 中的历史数字做最终身份判断。

服务器真实产物和本地 bundle 内容必须相互一致。

---

## 20. 禁止事项

整个任务期间禁止：

- 重新训练；
- resume 正式训练；
- 运行正式 Test1 推理；
- 生成 submission.zip；
- 修改官方 Train images；
- 修改 masks；
- 修改 Test1；
- 修改 split v1；
- 修改正式训练代码；
- 修改 best.pt；
- 修改 last.pt；
- 删除正式训练结果；
- 下载额外数据集；
- 保存 SSH 凭据；
- 将 credential 打入 archive。

本任务是纯：

**读取 → 验收 → 复制 → hash → 打包 → 下载 → 验证**

---

## 21. 最终报告

任务完成后输出一份简洁但完整的报告。

至少包含：

### Server Validation
- 实际服务器；
- GPU；
- Python；
- PyTorch；
- CUDA；
- cuDNN；
- Ultralytics；
- 找到的正式 Baseline v1 路径；
- best epoch；
- best mIoU；
- best.pt size + SHA；
- last.pt size + SHA；
- pretrained checkpoint size + SHA；
- split assignment SHA；
- dataset manifest 统计；
- Test1 manifest 统计。

### Bundle
- staging path；
- archive path；
- archive size；
- server archive SHA；
- internal MANIFEST 验证结果；
- server extract verification。

### Local Backup
- local archive path；
- local SHA；
- server/local SHA 是否一致；
- local extracted directory；
- local internal MANIFEST 是否 PASS。

### Critical Files
逐项标明 PASS/FAIL：
- training code
- custom semantic implementation
- inference
- submission validator
- pretrained model
- best.pt
- last.pt
- split
- metrics
- logs
- environment lock
- README
- EXPERIMENT_SUMMARY

### Safety
明确：
- Official Train modified: NO
- Official Test1 modified: NO
- Split modified: NO
- Training resumed: NO
- Test1 inference executed: NO
- SSH credential persisted: NO

### Final Status

只有下面全部满足：

1. 正确 Baseline v1 身份已确认；
2. server internal MANIFEST 全部通过；
3. server archive 解包复验通过；
4. server/local archive SHA 完全一致；
5. local internal MANIFEST 全部通过；

才允许：

`SUCCESS`

否则：

`FAILED`

并说明失败步骤。

---

现在开始执行。

优先利用你此前已经掌握的 AIC 项目上下文，以及服务器上的真实训练产物来自行判断和整理，不要因为本 Prompt 没有硬编码某个具体文件名就遗漏必要内容。
