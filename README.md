# NLPDL HW3 · 大语言模型后训练

基于 Qwen3-0.6B，在 GSM8K 和 MATH 上比较零样本推理、Best-of-N、GRPO 与专家迭代。另附 11 维接吻数的构造程序和验证结果。

[完整实验报告](reporter.pdf) · [接吻数报告](report.pdf) · [作业说明](ASSIGNMENT.md) · [验证记录](task6_submission/validation.csv) · [LoRA 适配器](task6_submission/q9_adapter)

## 实验结果

| 实验 | 评估范围 | 结果 |
| --- | --- | --- |
| GSM8K 零样本 | 1,319 题 | 答对 88 题，准确率 6.67% |
| GSM8K Best-of-16 | 同一批 1,319 题 | pass@16 为 76.95%，Best@16 为 20.47% |
| MATH GRPO | 固定 1,024 题 | 第 18 步准确率为 37.89% |
| GSM8K GRPO | 固定 1,024 题，用于选参和评估 | 最高验证准确率为 77.54%，第 9 题提交权重为 76.17% |
| 11 维接吻数 | 整向量构造 | 582 个向量通过验证，达到范数平方为 4 的整向量构造上限 |

![同策略与离策略 GRPO 按训练步数和时间比较](figures/task6_policy.png)

## 复现

在仓库根目录运行。推理与训练使用 Linux 和 NVIDIA GPU，实验依赖见 `requirements-grpo.txt`。MATH 数据由训练脚本按需下载。可在独立 Python 环境中执行以下命令。

```bash
python -m pip install -r requirements-grpo.txt
python -m pytest tests/test_grpo.py
python zero_shot.py --output runs/zero_shot.jsonl
python best_of_n.py --baseline runs/zero_shot.jsonl --output-dir runs/best_of_n
```

复核接吻数构造只需 CPU 和 NumPy。

```bash
python data/kissing_number/verify.py
```

[完整报告的复现部分](reporter.md) 给出了 GRPO 训练配置和绘图命令。仓库已包含第 9 题的 LoRA 适配器，可从根目录直接加载，无需解压附件。基座模型为 `Qwen/Qwen3-0.6B`。

## 文件说明

- `grpo.py`、`train_grpo.py`、`grpo_sweep.py` 分别实现损失函数、MATH 训练和 GSM8K 对照实验。
- `results/` 保存推理输出、训练指标和选参记录，`figures/` 保存图表。
- `data/kissing_number/` 包含搜索、构造和验证程序。公开版 `conversation_log.json` 仅保留实验反馈与验证记录。
- 公开版已移除报告署名、学号、私人对话和机器路径，省略中间检查点、逐步采样文件、环境缓存和重复提交包。

