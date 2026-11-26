
# GAT Paper Reproduction and Ablation Experiments

基于 PyTorch 和 PyTorch Geometric 复现 Graph Attention Networks（GAT），并在 Cora 数据集上完成节点分类、模型对比、多头注意力消融、注意力机制消融及 Attention Dropout 消融实验。

## 1. 项目简介

本项目复现论文：

**Graph Attention Networks**  
Petar Veličković et al., ICLR 2018

- 原论文：https://arxiv.org/abs/1710.10903
- 论文 PDF：https://arxiv.org/pdf/1710.10903

主要工作：

1. 手动实现 GAT 核心注意力层。
2. 实现邻域 Softmax 和多头注意力聚合。
3. 构建两层 GAT 网络，完成 Cora 节点分类。
4. 实现 GCN 基线模型并比较分类性能。
5. 完成注意力头数、注意力机制和 Attention Dropout 消融。
6. 使用三个随机种子验证主要模型的稳定性。
7. 保存训练日志、实验结果，并生成可视化图表。

## 2. 项目结构

```text
GAT_Paper_Reproduction/
│
├── src/
│   ├── dataset.py
│   ├── gat_layer.py
│   ├── gat_model.py
│   ├── gcn_model.py
│   └── train.py
│
├── experiments/
│   └── analyze_results.py
│
├── results/
│   ├── all_runs.csv
│   ├── experiment_summary.csv
│   ├── analysis_report.md
│   ├── *_history_*.csv
│   ├── *_summary_*.csv
│   └── figures/
│       ├── model_comparison.png
│       ├── training_curves.png
│       ├── heads_ablation.png
│       └── dropout_ablation.png
│
├── README.md
├── requirements.txt
└── .gitignore
```

各文件主要功能：

| 文件 | 功能 |
|---|---|
| `dataset.py` | Cora 数据集加载与验证 |
| `gat_layer.py` | GAT 注意力层实现 |
| `gat_model.py` | 两层 GAT 网络 |
| `gcn_model.py` | GCN 对照模型 |
| `train.py` | 模型训练、验证、测试及结果保存 |
| `analyze_results.py` | 实验结果统计与可视化 |
| `experiment_summary.csv` | 实验均值与标准差 |
| `analysis_report.md` | 自动生成的实验结果汇总 |

## 3. GAT 核心原理

GAT（Graph Attention Network）通过可学习的注意力机制，为不同邻居分配不同的信息聚合权重。

### 3.1 节点特征变换

首先对节点特征进行线性变换：

$$
\mathbf{z}_i=W\mathbf{h}_i
$$

其中：

- $\mathbf{h}_i$：节点 $i$ 的输入特征
- $W$：可训练的权重矩阵
- $\mathbf{z}_i$：变换后的节点特征

代码对应：

```python
x = self.linear(x)
```

### 3.2 注意力分数计算

对于相邻节点 $i$ 和 $j$：

$$
e_{ij}=
\operatorname{LeakyReLU}
\left(
\mathbf{a}^{T}
[\mathbf{z}_i \Vert \mathbf{z}_j]
\right)
$$

其中 $\Vert$ 表示向量拼接。

代码中将注意力参数拆分为源节点和目标节点两部分：

```python
alpha_src = (x * self.att_src).sum(dim=-1)
alpha_dst = (x * self.att_dst).sum(dim=-1)

scores = alpha_src[src] + alpha_dst[dst]
scores = F.leaky_relu(scores, negative_slope=0.2)
```

这种写法与拼接后计算注意力分数在数学上等价。

### 3.3 邻域 Softmax

注意力分数需要在目标节点的邻域内归一化：

$$
\alpha_{ij}=
\frac{\exp(e_{ij})}
{\sum_{k\in\mathcal{N}_i}\exp(e_{ik})}
$$

代码对应：

```python
alpha = softmax(scores, dst, num_nodes=num_nodes)
```

这里按照目标节点 `dst` 进行分组，而不是对整张图执行全局 Softmax。

### 3.4 邻居信息聚合

使用注意力权重对邻居特征进行加权：

$$
\mathbf{h}'_i=
\sigma\left(
\sum_{j\in\mathcal{N}_i}
\alpha_{ij}W\mathbf{h}_j
\right)
$$

代码对应：

```python
messages = x[src] * alpha_drop.unsqueeze(-1)

out = scatter(
    messages,
    dst,
    dim=0,
    dim_size=num_nodes,
    reduce="sum"
)
```

其中 `alpha_drop` 表示经过可选 Attention Dropout 后的注意力权重。

### 3.5 多头注意力

GAT 使用多个独立的注意力头：

$$
\mathbf{h}'_i=
\mathop{\Vert}_{k=1}^{K}
\sigma\left(
\sum_{j\in\mathcal{N}_i}
\alpha_{ij}^{(k)}W^{(k)}\mathbf{h}_j
\right)
$$

隐藏层采用多头拼接：

```python
out = out.reshape(
    num_nodes,
    self.heads * self.out_channels
)
```

输出层可采用多头平均：

```python
out = out.mean(dim=1)
```

本项目默认使用 8 个隐藏层注意力头、1 个输出头。

## 4. 数据集

使用 Cora Citation Network 数据集。

数据来源：

https://linqs.soe.ucsc.edu/data

### 4.1 数据集统计

| 项目 | 数量 |
|---|---:|
| 节点数 | 2708 |
| 边数（当前双向表示） | 10556 |
| 节点特征维度 | 1433 |
| 节点类别数 | 7 |
| 训练集节点 | 140 |
| 验证集节点 | 500 |
| 测试集节点 | 1000 |

### 4.2 数据预处理

使用 PyTorch Geometric 的 Planetoid 接口：

```python
dataset = Planetoid(
    root="data/Cora",
    name="Cora",
    split="public",
    transform=NormalizeFeatures()
)
```

使用 Cora 的公开固定划分，并对节点特征进行归一化。

所有模型和消融实验使用相同的数据划分。

训练时只使用训练节点标签计算损失，验证集用于模型选择，测试集用于最终评价。

## 5. 环境配置与依赖安装

### 5.1 实验环境

本项目在 Windows 系统上完成开发和训练。

| 组件 | 版本 |
|---|---|
| Python | 3.11.18 |
| PyTorch | 2.4.0+cu121 |
| CUDA Runtime | 12.1 |
| PyTorch Geometric | 2.6.1 |
| NumPy | 1.26.4 |
| Pandas | 2.2.3 |
| Matplotlib | 3.11.2 |
| Scikit-learn | 1.9.1 |

### 5.2 创建 Conda 环境

首先安装 Anaconda 或 Miniconda。

创建 Python 3.11 环境：

```bash
conda create -n gat311 python=3.11 -y
```

激活环境：

```bash
conda activate gat311
```

### 5.3 安装 PyTorch CUDA 12.1

如果使用兼容的 NVIDIA GPU，推荐安装与原实验相同的 PyTorch 版本：

```bash
python -m pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
```

该命令使用 PyTorch 官方提供的 CUDA 12.1 安装包。

如果没有 NVIDIA GPU，可以安装 CPU 版本：

```bash
python -m pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cpu
```

仅运行本项目不需要额外安装完整 CUDA Toolkit，但 GPU 训练需要兼容的 NVIDIA 显卡驱动。

### 5.4 安装其他依赖

进入项目根目录：

```bash
cd GAT_Paper_Reproduction
```

安装依赖：

```bash
python -m pip install -r requirements.txt
```

`requirements.txt`：

```text
torch==2.4.0
torch-geometric==2.6.1
numpy==1.26.4
pandas==2.2.3
matplotlib==3.11.2
scikit-learn==1.9.1
```

本项目不依赖 DGL。

### 5.5 验证 PyTorch

检查 PyTorch 版本：

```bash
python -c "import torch; print(torch.__version__)"
```

检查 CUDA 构建版本：

```bash
python -c "import torch; print(torch.version.cuda)"
```

检查 GPU 是否可用：

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

在与原实验相同的 CUDA 环境中，预期输出：

```text
2.4.0+cu121
12.1
True
```

如果 CUDA 可用，可以查看 GPU 型号：

```bash
python -c "import torch; print(torch.cuda.get_device_name(0))"
```

也可以使用：

```bash
nvidia-smi
```

查看 NVIDIA GPU 和驱动状态。

### 5.6 验证 PyTorch Geometric

```bash
python -c "import torch_geometric; print(torch_geometric.__version__)"
```

预期输出：

```text
2.6.1
```

## 6. 模型结构与训练配置

### 6.1 GAT 模型

本项目使用两层 GAT：

| 层 | 配置 |
|---|---|
| 输入 | 1433 维节点特征 |
| 第一层 GAT | 8 个注意力头，每头 8 维 |
| 激活函数 | ELU |
| 第二层 GAT | 1 个输出头 |
| 输出 | 7 类节点分类分数 |

默认参数量：92,373。

### 6.2 训练参数

| 参数 | 数值 |
|---|---:|
| Optimizer | Adam |
| Learning Rate | 0.005 |
| Weight Decay | 0.0005 |
| Feature Dropout | 0.6 |
| Attention Dropout | 0.6 |
| Max Epochs | 300 |
| Early Stopping Patience | 50 |

训练时根据验证集 Loss 保存最优模型。

使用交叉熵损失：

$$
\mathcal{L}=
-\sum_{i\in\mathcal{V}_{train}}
\log p(y_i\mid \mathbf{x},G)
$$

评价指标：

- Accuracy
- Macro-F1

## 7. 运行方法

以下命令均在项目根目录执行。

### 7.1 数据集验证

```bash
python -m src.dataset
```

### 7.2 GAT 注意力层测试

```bash
python -m src.gat_layer
```

### 7.3 GAT 网络测试

```bash
python -m src.gat_model
```

### 7.4 GCN 网络测试

```bash
python -m src.gcn_model
```

### 7.5 训练 GAT

```bash
python -m src.train --model gat --epochs 300 --patience 50 --seed 42
```

### 7.6 训练 GCN

```bash
python -m src.train --model gcn --epochs 300 --patience 50 --seed 42
```

### 7.7 多随机种子验证

GAT：

```bash
python -m src.train --model gat --seed 123 --tag baseline
python -m src.train --model gat --seed 2024 --tag baseline
```

GCN：

```bash
python -m src.train --model gcn --seed 123 --tag baseline
python -m src.train --model gcn --seed 2024 --tag baseline
```

Uniform-GAT：

```bash
python -m src.train --model gat --attention-mode uniform --seed 42 --tag uniform_heads8
python -m src.train --model gat --attention-mode uniform --seed 123 --tag uniform_heads8
python -m src.train --model gat --attention-mode uniform --seed 2024 --tag uniform_heads8
```

### 7.8 使用 CPU 训练

如果不使用 CUDA，可以添加：

```bash
python -m src.train --model gat --epochs 300 --seed 42 --cpu
```

## 8. 基线实验结果

使用 Cora 数据集，随机种子为 42、123 和 2024。

结果采用三次运行的均值与样本标准差表示。

| 模型 | Accuracy (%) | Macro-F1 (%) |
|---|---:|---:|
| GCN | 82.03 ± 0.35 | 81.09 ± 0.44 |
| Uniform-GAT | 82.53 ± 0.40 | 81.48 ± 0.43 |
| GAT | **83.00 ± 0.26** | **81.86 ± 0.36** |

实验分析：

1. GAT 的平均准确率比 GCN 高 0.97 个百分点。
2. GAT 的平均准确率比 Uniform-GAT 高 0.47 个百分点。
3. 三种模型的结果具有一定稳定性。
4. 可学习注意力在当前实验设置下具有小幅性能优势。

由于随机种子数量有限，不能直接认定这些差异具有统计显著性。

### 模型对比可视化

![Model Comparison](results/figures/model_comparison.png)

### 训练曲线

![Training Curves](results/figures/training_curves.png)

## 9. 消融实验

### 9.1 注意力头数量消融

固定第一层总隐藏维度为 64，改变注意力头数量。

| Heads | 每头隐藏维度 | Accuracy (%) | Macro-F1 (%) |
|---|---:|---:|---:|
| 1 | 64 | 82.50 | 80.92 |
| 2 | 32 | 83.40 | 82.09 |
| 4 | 16 | **83.80** | **82.62** |
| 8 | 8 | 83.10 | 82.06 |

实验命令：

```bash
python -m src.train --model gat --heads 1 --hidden 64 --seed 42 --tag heads1
python -m src.train --model gat --heads 2 --hidden 32 --seed 42 --tag heads2
python -m src.train --model gat --heads 4 --hidden 16 --seed 42 --tag heads4
```

分析：

- 多头注意力整体表现优于单头。
- 4 个头在当前单次实验中取得最高准确率。
- 继续增加头数不一定提高性能。
- 不同头数下注意力参数量略有差异。

以上消融结果使用随机种子 42，不能直接说明 4 个头在所有情况下都是最优配置。

![Heads Ablation](results/figures/heads_ablation.png)

### 9.2 注意力机制消融

比较：

- GAT：可学习的注意力权重
- Uniform-GAT：邻域均匀权重
- GCN：固定图卷积归一化权重

在随机种子 42 下：

| 模型 | Accuracy (%) | Macro-F1 (%) |
|---|---:|---:|
| GAT | 83.10 | 82.06 |
| Uniform-GAT | 82.90 | 81.90 |
| GCN | 82.00 | 81.11 |

Uniform-GAT 将注意力分数设为相同数值，然后执行邻域 Softmax：

```python
scores = torch.zeros(
    src.size(0),
    self.heads,
    device=x.device,
    dtype=x.dtype
)

alpha = softmax(scores, dst, num_nodes=num_nodes)
```

由于同一目标节点对应的注意力分数相同，因此归一化后的邻居权重相等。

实验表明，可学习注意力带来了小幅性能改善，但均匀聚合也具有较强的表现。

### 9.3 Attention Dropout 消融

保持 Feature Dropout 为 0.6，改变 Attention Dropout。

| Attention Dropout | Accuracy (%) | Macro-F1 (%) |
|---|---:|---:|
| 0.0 | 82.40 | 80.99 |
| 0.3 | 83.10 | 81.99 |
| 0.6 | 83.10 | 82.06 |

实验命令：

```bash
python -m src.train --model gat --attn-dropout 0.0 --seed 42 --tag attndrop0
python -m src.train --model gat --attn-dropout 0.3 --seed 42 --tag attndrop03
```

分析：

- 不使用 Attention Dropout 时，测试准确率为 82.40%。
- Dropout 为 0.3 和 0.6 时，准确率均为 83.10%。
- 适当的 Attention Dropout 在本次实验中有利于模型泛化。
- 当前结果不足以证明 0.6 明显优于 0.3。

![Dropout Ablation](results/figures/dropout_ablation.png)

## 10. 实验结果统计与可视化

运行：

```bash
python -m experiments.analyze_results
```

程序会自动读取 `results` 目录中的实验 CSV 文件。

主要输出：

```text
results/
├── all_runs.csv
├── experiment_summary.csv
├── analysis_report.md
└── figures/
    ├── model_comparison.png
    ├── training_curves.png
    ├── heads_ablation.png
    └── dropout_ablation.png
```

其中：

- `all_runs.csv`：全部独立实验记录
- `experiment_summary.csv`：均值、标准差及实验次数
- `analysis_report.md`：自动生成的结果汇总
- `figures/`：模型对比和消融可视化

部分消融配置仅运行一个随机种子，因此不计算其样本标准差。

## 11. 实验结论

本项目完成了 GAT 核心方法的实现、基线比较和三组消融实验。

主要结论：

1. 手动实现的 GAT 能够完成 Cora 半监督节点分类任务。
2. GAT 在三个随机种子下的平均准确率达到 83.00%。
3. GAT 的平均性能优于 GCN 和 Uniform-GAT。
4. 多头注意力有助于改善节点特征表达，但头数并非越多越好。
5. 可学习注意力具有一定贡献，但在当前任务中的增益相对有限。
6. 适当的 Attention Dropout 有利于模型泛化。
7. 单次消融结果存在随机性，需要谨慎解释性能差异。

本项目的重点是复现 GAT 的核心计算机制，并通过实验理解其关键组成部分，而不是保证完全复现原论文中的所有数据集与数值结果。

## 12. 复现注意事项

1. 所有模型使用相同的 Cora public 数据划分。
2. 使用固定随机种子控制实验随机性。
3. 使用验证集 Loss 选择最佳检查点。
4. 测试集仅用于最终评价，不参与训练。
5. 不同硬件和软件版本可能导致细微的数值差异。
6. CUDA 不是必须条件，项目支持 CPU 训练。
7. 原始 Cora 数据由数据集接口自动下载，不包含在仓库中。
8. 模型权重不提交到 GitHub，可通过训练命令重新生成。
9. 完整实验指标和运行记录保存在 `results/` 目录中。

## 13. 参考文献

[1] Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P., and Bengio, Y. Graph Attention Networks. ICLR, 2018.

https://arxiv.org/abs/1710.10903

[2] Kipf, T. N., and Welling, M. Semi-Supervised Classification with Graph Convolutional Networks. ICLR, 2017.

https://arxiv.org/abs/1609.02907

[3] Fey, M., and Lenssen, J. E. Fast Graph Representation Learning with PyTorch Geometric. ICLR Workshop, 2019.

https://arxiv.org/abs/1903.02428

[4] PyTorch Geometric Documentation.

https://pytorch-geometric.readthedocs.io/
