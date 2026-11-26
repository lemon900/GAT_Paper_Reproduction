# GAT 论文复现与消融实验结果分析

## 1. 实验设置

- 数据集：Cora
- 任务：半监督节点分类
- 指标：Test Accuracy、Test Macro-F1
- 最优检查点：按 Validation Loss 选择
- 多随机种子：42、123、2024

## 2. 实验结果汇总

| 实验 | N | Accuracy (%) | Macro-F1 (%) |
|---|---:|---:|---:|
| AttnDrop=0.0 | 1 | 82.40 | 80.99 |
| AttnDrop=0.3 | 1 | 83.10 | 81.99 |
| GAT | 3 | 83.00 ± 0.26 | 81.86 ± 0.36 |
| GCN | 3 | 82.03 ± 0.35 | 81.09 ± 0.44 |
| Heads=1 | 1 | 82.50 | 80.92 |
| Heads=2 | 1 | 83.40 | 82.09 |
| Heads=4 | 1 | 83.80 | 82.62 |
| Uniform-GAT | 3 | 82.53 ± 0.40 | 81.48 ± 0.43 |

## 3. 消融实验说明

### 3.1 多头注意力

比较 Heads=1、2、4、8 的表现。
保持第一层总隐藏维度为 64。
当前消融图采用 Seed=42 的结果。

### 3.2 注意力机制

比较 GAT、Uniform-GAT 和 GCN。
Uniform-GAT 使用邻域均匀聚合。

### 3.3 Attention Dropout

比较 Attention Dropout 为 0.0、0.3、0.6 的结果。
固定 Feature Dropout 为 0.6。

## 4. 结果解释注意事项

- 单次实验结果不能证明性能差异具有统计显著性。
- N=1 的结果没有可计算的样本标准差。
- 超参数选择应依据验证集，而非测试集。
- 实验结论需结合图表和训练曲线进行分析。

## 5. 生成图表

![Model Comparison](figures/model_comparison.png)

![Training Curves](figures/training_curves.png)

![Heads Ablation](figures/heads_ablation.png)

![Attention Dropout](figures/dropout_ablation.png)
