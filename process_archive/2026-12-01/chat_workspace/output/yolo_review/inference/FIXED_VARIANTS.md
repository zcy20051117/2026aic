# 固定阶段C权重：Test1推理变体

仅使用第73轮最佳权重，SHA256固定为
`8e0e0c2007b9964e3f02f33b680a92e00a22c669d39fdc630dc80369a9d9580a`。
不训练、不使用TTA或多模型集成，不读取验证标签。旧提交官方分数为0.663500。

| 方案 | 模型输入 | 还原/拼接 |
|---|---|---|
| scale1536 | 全图1536×1536 | logits还原1024后argmax |
| scale768 | 全图768×768 | logits还原1024后argmax |
| tile768 | 四个768窗口分别缩放1024 | logits还原768、softmax、三角中心权重融合 |

空间缩放复用安装版本的语义分割预测器预处理；原图和窗口均为正方形，不引入非方形letterbox裁切。
三角权重以像素中心计算，可分离乘积后设置0.01下限。

## 服务器命令

```bash
cd /root/autodl-tmp/aic/code_speedtest
source env.sh
python -u -m inference.infer_fixed_variants --check-only
python -u -m inference.infer_fixed_variants --variant all
```

完整运行也会重新执行正确性检查。支持`--variant scale1536|scale768|tile768|all`、
`--model`、`--output-root`、`--backup-root`、`--device`。本次使用CUDA设备0。

每组独立保存在`outputs/test1/stage_c_fixed_variants/<variant>`，备份到
`/root/autodl-fs/yolo26_test1_fixed_variants/<variant>`。
存在结果时只接受清单、代码/输入/模型指纹和PNG/ZIP哈希全部匹配的完整结果；
部分结果停止，不自动删除、恢复或覆盖。发生错误应先调查原因，再明确选择新的输出位置。

每组manifest记录500张输入和预测哈希、类别比例、耗时及ZIP哈希。
顶层`delivery_*.json`记录原流程对照、GPU冒烟、备份核验及权重未改变证明。
官网分数由用户分别提交后补充，不能把推理正确性测试当作提分证据。
