# DINO LoveDA 第10轮后追加5轮

初始化源：`/root/autodl-tmp/aic/code2/loveda/outputs/dino25_loveda10/last.pt`。该文件与此前test_3提交ZIP的模型指纹一致，SHA-256为`585ad77acf4aea469f0bdfd8d2fa417ab01e09784639f8cda22a7399a5c9f38a`；用户反馈对应线上成绩76.3。原文件及原提交包保留。

执行`continue5_w11.yaml`：LoveDA来源损失权重1.0→1.1，其余来源为train_no_car=0.35、train_car=0.7、trainadd=0.5。不改类别权重、模型、冻结策略、数据名单、增强或采样频率。每轮9720次访问、1215次更新，batch=2、累计4、有效batch=8。

从第10轮/global_step=12150继续第11～15轮，额外6075次更新，结束global_step=18225。完整继承模型、AdamW动量及随机状态；旧学习率计划已经结束，继续保持其最低学习率1e-6，不重新预热、不升回1e-5。配置中的基础学习率1e-5仍是旧调度器的原始基准，实际续训学习率为1e-6。

整图来源权重按既有方法归一化。新整轮平均权重为0.5621656378600823；抽样不重复应用来源损失权重。LoveDA正常8类监督，官方0忽略，没有背景/车辆合并、伪标签或部分标签处理。

不验证、不早停，只按轮覆盖新目录的`last.pt`：

```text
/root/autodl-tmp/aic/code2/loveda/outputs/dino25_loveda15_w11/last.pt
```

日志：

```bash
tail -n 40 -f /root/autodl-tmp/aic/code2/loveda/logs/continue5_w11.log
```

首次启动（已在运行时勿重复启动）：

```bash
cd /root/autodl-tmp/aic/code2/loveda
nohup bash run_continue5_w11.sh > logs/continue5_w11_launcher.log 2>&1 &
```

中断后恢复当前续训：

```bash
cd /root/autodl-tmp/aic/code2/loveda
nohup bash run_continue5_w11.sh \
  --resume /root/autodl-tmp/aic/code2/loveda/outputs/dino25_loveda15_w11/last.pt \
  > logs/continue5_w11_resume.log 2>&1 &
```

新目录只记录第11轮开始的指标，恢复时按起始轮次处理日志。若第11轮尚未完整保存，使用首次启动命令从原第10轮重新开始本阶段。旧训练入口和原config.yaml不修改。

验证报告：`checks/latest_continue5_verification.json`。真实短程验证在独立checks目录进行，不将测试权重用于正式续训。
