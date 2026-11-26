import re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "results"
FIGURE_DIR = RESULT_DIR / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 120

PATTERN = re.compile(
    r"^(gat|gcn)_summary_seed(\d+)(?:_(.+))?\.csv$"
)

def get_experiment(model, tag):
    if model == "gcn":
        return "GCN"

    if tag.startswith("uniform"):
        return "Uniform-GAT"

    if tag.startswith("heads"):
        return f"Heads={tag[5:]}"

    if tag.startswith("attndrop"):
        value = tag.replace("attndrop", "")
        mapping = {"0": "0.0", "03": "0.3", "06": "0.6"}
        return f"AttnDrop={mapping.get(value, value)}"

    if tag in ("", "baseline"):
        return "GAT"

    return f"GAT-{tag}"


def load_results():
    records = []

    for path in sorted(RESULT_DIR.glob("*_summary_seed*.csv")):
        match = PATTERN.match(path.name)

        if match is None:
            continue

        model, seed, tag = match.groups()
        tag = tag or ""

        df = pd.read_csv(path)

        if df.empty:
            continue

        row = df.iloc[0]
        experiment = get_experiment(model, tag)

        records.append({
            "experiment": experiment,
            "model": model.upper(),
            "seed": int(seed),
            "tag": tag,
            "test_acc": float(row["test_acc"]),
            "test_f1": float(row["test_f1"]),
            "test_loss": float(row["test_loss"]),
            "best_epoch": int(row["best_epoch"]),
            "parameters": row.get("parameters", np.nan),
            "source_file": path.name
        })

    if not records:
        raise RuntimeError("没有找到有效的实验结果 CSV 文件")

    df = pd.DataFrame(records)

    duplicates = df.duplicated(
        subset=["experiment", "seed"], keep=False
    )

    if duplicates.any():
        print("发现重复的实验配置和随机种子：")
        print(df.loc[duplicates, [
            "experiment", "seed", "source_file"
        ]].to_string(index=False))
        raise RuntimeError("请检查重复实验，避免重复计入统计")

    df = df.sort_values(
        ["experiment", "seed"]
    ).reset_index(drop=True)

    df.to_csv(
        RESULT_DIR / "all_runs.csv",
        index=False, encoding="utf-8-sig"
    )

    return df

def summarize_results(df):
    summary = df.groupby("experiment").agg(
        n=("seed", "count"),
        acc_mean=("test_acc", "mean"),
        acc_std=("test_acc", "std"),
        f1_mean=("test_f1", "mean"),
        f1_std=("test_f1", "std"),
        loss_mean=("test_loss", "mean"),
        loss_std=("test_loss", "std")
    ).reset_index()

    summary.to_csv(
        RESULT_DIR / "experiment_summary.csv",
        index=False, encoding="utf-8-sig"
    )

    print("\n========== 实验统计结果 ==========")

    for _, row in summary.iterrows():
        acc = row["acc_mean"] * 100
        f1 = row["f1_mean"] * 100

        if row["n"] > 1:
            print(
                f"{row['experiment']:18s} "
                f"N={int(row['n'])} "
                f"Accuracy={acc:.2f}±{row['acc_std'] * 100:.2f}% "
                f"F1={f1:.2f}±{row['f1_std'] * 100:.2f}%"
            )
        else:
            print(
                f"{row['experiment']:18s} "
                f"N=1 Accuracy={acc:.2f}% F1={f1:.2f}%"
            )

    return summary

def plot_model_comparison(summary):
    names = ["GCN", "Uniform-GAT", "GAT"]
    data = summary.set_index("experiment")

    names = [name for name in names if name in data.index]

    if not names:
        return

    acc = [data.loc[n, "acc_mean"] * 100 for n in names]
    f1 = [data.loc[n, "f1_mean"] * 100 for n in names]

    acc_err = [
        data.loc[n, "acc_std"] * 100
        if pd.notna(data.loc[n, "acc_std"]) else 0
        for n in names
    ]

    f1_err = [
        data.loc[n, "f1_std"] * 100
        if pd.notna(data.loc[n, "f1_std"]) else 0
        for n in names
    ]

    x = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))

    bars1 = ax.bar(
        x - width / 2, acc, width,
        yerr=acc_err, capsize=4,
        label="Accuracy", color="#4472C4"
    )

    bars2 = ax.bar(
        x + width / 2, f1, width,
        yerr=f1_err, capsize=4,
        label="Macro-F1", color="#ED7D31"
    )

    for bars in [bars1, bars2]:
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f"{bar.get_height():.2f}",
                ha="center", fontsize=9
            )

    labels = [
        f"{name}\n(n={int(data.loc[name, 'n'])})"
        for name in names
    ]

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Score (%)")
    ax.set_title("Model Comparison on Cora")
    ax.set_ylim(0, 100)
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / "model_comparison.png",
        dpi=300, bbox_inches="tight"
    )
    plt.close(fig)

def plot_ablation(df, names, labels, filename, title):
    # 为公平比较，消融曲线统一使用 seed=42
    data = df[df["seed"] == 42].set_index("experiment")

    available = [
        (name, label)
        for name, label in zip(names, labels)
        if name in data.index
    ]

    if not available:
        return

    x = np.arange(len(available))

    acc = [
        data.loc[name, "test_acc"] * 100
        for name, _ in available
    ]

    f1 = [
        data.loc[name, "test_f1"] * 100
        for name, _ in available
    ]

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        x, acc, "o-", linewidth=2,
        label="Accuracy", color="#4472C4"
    )

    ax.plot(
        x, f1, "s-", linewidth=2,
        label="Macro-F1", color="#ED7D31"
    )

    for values in [acc, f1]:
        for i, value in enumerate(values):
            ax.annotate(
                f"{value:.2f}",
                (x[i], value),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center", fontsize=9
            )

    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in available])
    ax.set_ylabel("Score (%)")
    ax.set_title(title + " (Seed 42)")
    ax.set_ylim(78, 87)
    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / filename,
        dpi=300, bbox_inches="tight"
    )
    plt.close(fig)

def plot_training_curves():
    files = {
        "GAT": RESULT_DIR / "gat_history_seed42.csv",
        "GCN": RESULT_DIR / "gcn_history_seed42.csv"
    }

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    found = False

    for name, path in files.items():
        if not path.exists():
            print(f"跳过缺失文件: {path.name}")
            continue

        data = pd.read_csv(path)
        found = True

        axes[0].plot(
            data["epoch"], data["train_loss"],
            label=f"{name} Train"
        )
        axes[0].plot(
            data["epoch"], data["val_loss"],
            linestyle="--",
            label=f"{name} Validation"
        )

        axes[1].plot(
            data["epoch"], data["val_acc"] * 100,
            label=name
        )

    if not found:
        plt.close(fig)
        return

    axes[0].set_title("Training and Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.2)

    axes[1].set_title("Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()
    axes[1].grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / "training_curves.png",
        dpi=300, bbox_inches="tight"
    )
    plt.close(fig)

def generate_report(df, summary):
    lines = [
        "# GAT 论文复现与消融实验结果分析",
        "",
        "## 1. 实验设置",
        "",
        "- 数据集：Cora",
        "- 任务：半监督节点分类",
        "- 指标：Test Accuracy、Test Macro-F1",
        "- 最优检查点：按 Validation Loss 选择",
        "- 多随机种子：42、123、2024",
        "",
        "## 2. 实验结果汇总",
        "",
        "| 实验 | N | Accuracy (%) | Macro-F1 (%) |",
        "|---|---:|---:|---:|"
    ]

    for _, row in summary.iterrows():
        n = int(row["n"])

        if n > 1:
            acc = f"{row['acc_mean'] * 100:.2f} ± {row['acc_std'] * 100:.2f}"
            f1 = f"{row['f1_mean'] * 100:.2f} ± {row['f1_std'] * 100:.2f}"
        else:
            acc = f"{row['acc_mean'] * 100:.2f}"
            f1 = f"{row['f1_mean'] * 100:.2f}"

        lines.append(
            f"| {row['experiment']} | {n} | {acc} | {f1} |"
        )

    lines.extend([
        "",
        "## 3. 消融实验说明",
        "",
        "### 3.1 多头注意力",
        "",
        "比较 Heads=1、2、4、8 的表现。",
        "保持第一层总隐藏维度为 64。",
        "当前消融图采用 Seed=42 的结果。",
        "",
        "### 3.2 注意力机制",
        "",
        "比较 GAT、Uniform-GAT 和 GCN。",
        "Uniform-GAT 使用邻域均匀聚合。",
        "",
        "### 3.3 Attention Dropout",
        "",
        "比较 Attention Dropout 为 0.0、0.3、0.6 的结果。",
        "固定 Feature Dropout 为 0.6。",
        "",
        "## 4. 结果解释注意事项",
        "",
        "- 单次实验结果不能证明性能差异具有统计显著性。",
        "- N=1 的结果没有可计算的样本标准差。",
        "- 超参数选择应依据验证集，而非测试集。",
        "- 实验结论需结合图表和训练曲线进行分析。",
        "",
        "## 5. 生成图表",
        "",
        "![Model Comparison](figures/model_comparison.png)",
        "",
        "![Training Curves](figures/training_curves.png)",
        "",
        "![Heads Ablation](figures/heads_ablation.png)",
        "",
        "![Attention Dropout](figures/dropout_ablation.png)",
        ""
    ])

    report_path = RESULT_DIR / "analysis_report.md"
    report_path.write_text(
        "\n".join(lines), encoding="utf-8"
    )

    print(f"\n实验分析报告已保存: {report_path}")

def main():
    print("========== GAT 实验结果分析 ==========")

    df = load_results()
    summary = summarize_results(df)

    plot_model_comparison(summary)

    plot_ablation(
        df,
        ["Heads=1", "Heads=2", "Heads=4", "GAT"],
        ["1", "2", "4", "8"],
        "heads_ablation.png",
        "Attention Heads Ablation"
    )

    plot_ablation(
        df,
        ["AttnDrop=0.0", "AttnDrop=0.3", "GAT"],
        ["0.0", "0.3", "0.6"],
        "dropout_ablation.png",
        "Attention Dropout Ablation"
    )

    plot_training_curves()
    generate_report(df, summary)

    print("\n全部结果分析完成！")
    print("结果目录:", RESULT_DIR)
    print("图表目录:", FIGURE_DIR)

if __name__ == "__main__":
    main()
