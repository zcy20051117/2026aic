# 1.1.0（Windows 本地版 v2）

- 默认原图与mask路径改为用户的 D:/aic/dataset/train/train/ 下对应目录。
- config.json 顶部 sample_size 支持正整数或 "all"，默认20。
- 保留 --limit / --all 临时覆盖；数量包含已选择且可复用的缓存样本。
- 配套本地配置允许整个输入目录只读审查；提示不自动排除验证折，不改动划分。
- 默认 API 请求预算由固定100改为auto，按选中张数及重试设置计算；仍支持手动上限。
- 保留原版审查、评分、输出、缓存和只读保护；新增18项离线测试（共46项）。
- README改为以Windows PowerShell流程为主。真实API尚未调用。
