# Qwen3-VL 图像 / mask 标签只读审查：Windows 本地版

版本：1.1.0（Windows v2）。Python 3.10 及以上。

默认使用你的本地目录和已提供的 `qwen3-vl-plus` 业务空间接口。程序只读取原图与原 mask，生成审查视图、调用 API、保存每张图的主观标签可信度和人工复核建议；不会重标、删除或覆盖原始数据。

**运行数量只需修改 `config.json` 顶部的 `sample_size`：正整数表示最多选择该数量；`"all"` 表示选择全部。默认 20。** 默认运行不联网，只有 `--run` 才调用接口并可能产生费用。

## 1. 先修改这里

`config.json` 已写入以下值（这里只展示部分配置，不要用它替换整个文件）：

```json
{
  "image_dir": "D:/aic/dataset/train/train/images",
  "mask_dir": "D:/aic/dataset/train/train/masks",
  "sample_size": 20,
  "allow_directory_review": true
}
```

JSON 中使用 `/` 与 Windows 的 `\` 路径指向相同位置，不需要改回反斜线。若自行用反斜线，JSON 中必须写成 `D:\\aic\\...`。

### 审查 20 张

```json
"sample_size": 20
```

### 审查 100 张

```json
"sample_size": 100
```

### 全量审查

```json
"sample_size": "all"
```

数值不带引号；`"all"` 必须有英文双引号。`0`、负数、`null`、`true`、带引号的 `"100"` 都不是有效数量。配置文件是标准 JSON，不能加入 `#` 或 `//` 注释，也不能在最后一项后多写逗号。

数量表示“本次选中的最多图片数”，一张原图与其同名 mask 算一个样本，不是发送给 API 的视图张数。实际图片不足时只选择现有图片；缺失 mask 或文件无效会单独记录失败，不补抽其他图片凑足成功数。

### 选中哪些图片？

默认 `shuffle=true`、`seed=42`，采用固定随机顺序。目录和筛选条件不变时，20 张是 100 张的前缀；仅扩大数量不会更换先前选中的样本。改成 `shuffle=false` 则按文件名排序选择前 N 张。

`sample_size=100` **不是每次再新增 100 张**。保持输入、模型、提示词、视图参数和输出目录不变，成功结果会复用。先完成 20 张，再改成 100 张，一般只需再请求其余 80 张。改成 `"all"` 后继续处理其余样本。输入目录内容、seed 或清单改变时，选择的前缀也可能改变。

### 目录范围和训练划分

你已明确要求审查这两个本地目录，所以本版配套 `config.json` 的 `allow_directory_review=true`，不要求先准备额外名单即可开始只读审查。

**但目录名为 train 不代表已自动排除 Fold0。** 如果该目录中仍保存了包含验证折的全部图片，`"all"` 就会选择整个目录；本程序不改变标签与训练/验证划分。只有明确筛选后才能称为“仅训练折”。

需要只审查部分文件时，仍支持：

- `include_list`：训练或试验白名单，一行一个图片文件名；设置后只在名单里选择。
- `exclude_list`：要排除的名单，例如 Fold0；设置后先排除，再选择数量。
- 清单支持 TXT、JSON 字符串数组、CSV。JSON 对象需要 `include_key` / `exclude_key` 指向数组；CSV 列名由 `list_column` 指定。程序不会猜测或自动过滤 CSV 的 fold 列。
- 文件名应相对 `image_dir`，例如 `0000.png`；可使用唯一匹配的不带扩展名字符串，但必须保留前导零。

## 2. Windows 安装与运行

解压到任意独立代码目录。例如解压在 `D:\aic` 后，PowerShell 中进入包内目录：

```powershell
cd D:\aic\qwen3_vl_label_audit_windows_v2
python -m pip install -r requirements.txt
```

必须保留主脚本、`config.json`、`Label.txt` 在包内；无需修改主脚本中的路径。相对配置路径（例如 output_dir）以配置文件所在文件夹为基准，不受 PowerShell 当前工作目录影响。

### 第一次先本地预览 3 张，不收费

```powershell
python audit_qwen3_vl.py --dry-run --limit 3
```

打开 `outputs\local_audit_v2\index.html`，确认原图、彩色 mask、overlay 的对应关系。这个步骤不需要 API Key，也不会发出请求。

### 在当前 PowerShell 中设置密钥（输入不回显）

```powershell
$secret = Read-Host "输入 DASHSCOPE_API_KEY" -AsSecureString
$env:DASHSCOPE_API_KEY = [System.Net.NetworkCredential]::new("", $secret).Password
Remove-Variable secret
```

密钥保存在当前进程的环境变量中，供 Python 客户端读取。不要把密钥发给聊天、写进 JSON、脚本或分享的截图。关闭终端后，再开终端通常需要重新设置。使用 Spyder/IDE 时，已有进程不一定获得后来在另一个终端设置的变量；首次测试建议直接使用上述 PowerShell。

### 按配置文件中的数量真实调用 API

```powershell
python audit_qwen3_vl.py --run
```

以后只需修改 `config.json` 中的 `sample_size`，再次运行同一条命令。不带 `--run` 时仍然仅做本地预览。

### 临时覆盖数量，不编辑配置

```powershell
python audit_qwen3_vl.py --run --limit 10
python audit_qwen3_vl.py --run --limit 100
python audit_qwen3_vl.py --run --all
```

上面是三个独立用法示例，不要一次全部执行。**命令行 `--limit` / `--all` 优先于 config.json。** `--limit` 与 `--all` 不能同时使用。

`config.windows.json` 是完全相同的备用配置；正常使用默认 `config.json` 即可，不需要两份都修改。

## 3. 全量不会再被固定的 100 次请求上限挡住

本版配置默认：

```json
"max_api_calls_per_run": "auto"
```

该项位于 `api` 对象中。程序会在选择图片之后计算本次最大请求数：

```text
选中图片数 × (1 + max_retries)
```

这只是有限的请求次数上限，不代表一定会发出这么多请求，也不是费用上限。没有重试时，每个需要审查的有效样本通常发一次请求；缓存成功、全 Ignore、输入错误等情况不请求。

因此仅把 `sample_size` 改成 `"all"` 就能安排全量，不必同时记得提高隐藏的 100 次请求限制。费用、账号限流、连续错误、人工中断仍可能导致停止；全量选中不保证全量成功。

需要更严格的次数保护时，可将该项改为正整数，或临时使用：

```powershell
python audit_qwen3_vl.py --run --max-api-calls 50
```

达到上限时保存已完成结果，未完成项目保留为 pending/budget_deferred；同配置再运行可继续。网络重试也占请求次数，且可能再次收费。程序默认最多重试 2 次，连续 3 张失败会停止。

## 4. 审查内容与分数

类别从包内原始 `Label.txt` 读取：0 Ignore、1 Background、2 Building、3 Road、4 Water、5 Barren、6 Vegetation、7 Agricultural、8 Vehicle。不会混用训练内部重新编号。

每张有效样本默认发送 4 张审查视图：未标记的 RGB 图像、彩色 mask、overlay、固定类别图例。原图和 mask 不在本地缩小，前三张主视图同尺寸同坐标；原始类别 mask 不转成普通灰度图猜标签。图像以 Base64 Data URI 发到接口，不用上传到公开图床，但这仍是向第三方服务传输数据，不是本地推理。

本地计算各类别像素数量与占比，模型输出：

- `confidence`：0～1 的未校准“有效标签整体可信度”，越高表示模型认为可见标注越一致；**不是像素正确率或统计概率**。
- `assessment_certainty`：模型对审查结论的把握，low/medium/high，与质量分数分开。
- `class_reviews`：实际出现的每个有效类别的评分和评语。
- `issues`：疑似问题位置、可见证据、建议人工复核什么。

Ignore 不计入分数；全 Ignore 不调用 API。API 失败、结果不合格或无法评估时保留空分数，不用 0 代替失败。

Label.txt 只提供类别名称。没有明确规范时，不会擅自规定休耕农田、施工地等必须归为某类。可通过 `rules_file` 添加已经确认的标注规范；`rules_template.txt` 只是模板，不是比赛规则。

默认关闭思考、使用流式最终回答，并校验 JSON；本版本没有改动上版 API 请求协议、模型、业务空间和审查提示词。

## 5. 结果与续跑

默认输出在包内的 `outputs/local_audit_v2/`，不是原图或 mask 目录：

```text
index.html                    人工浏览入口
results.csv                   每张图的分数、状态和意见
class_reviews.csv             逐类结果
results.jsonl                 完整结构化结果
manual_review_template.csv    人工复核模板
run_summary.latest.json       当前选中数量、请求数、停止原因、返回的token用量
items/                        每张图的视图、独立结果和响应
runs/                         每次运行的配置快照、选中文件清单和汇总
```

人工填写前将模板另存为 `manual_review.csv`，模板会重建，但另存的人工记录不会被覆盖。CSV 汇总显示当前选择的样本；改变数量后重建当前选择的汇总，之前保存在 items 的其他样本结果仍保留。

保持相同模型、提示词、视图参数、源码和输入文件时，成功结果自动复用。单独修改 sample_size、请求预算、筛选顺序不改变每张图的审查指纹。更换程序版本、模型或修改原图/mask会产生新指纹，不保证复用 v1 的缓存；请勿为了复用旧分数篡改指纹。

失败样本默认不自动重试，避免重复付费；需要复查已记录失败时使用 `--retry-failed`。请求预算未轮到的项目可直接续跑。中途 Ctrl+C 会保留已完成结果，正在进行的请求可能已被计费，续跑可能再次请求。

禁止同时向同一输出目录运行两个进程。若意外退出留下 `.audit.lock`，必须确认旧进程确实结束后才能删除锁。

## 6. 测试边界

本版本通过 46 项合成数据 / 模拟接口离线测试，包含数值张数、全量、CLI覆盖、自动请求预算超过100次、限制预算后续跑、从少量扩展到全量时复用缓存、原图和mask不修改等。运行命令：

```powershell
python -m unittest -v
```

未在你的 Windows 电脑上实际执行，也未用你的真实 API Key 调用服务；不声称已验证真实接口权限、速度、费用或审查准确性。先做本地预览和 3～10 张真实请求，再扩大数量。
