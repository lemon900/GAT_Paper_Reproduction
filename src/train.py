
import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

from src.dataset import load_cora
from src.gat_model import GAT
from src.gcn_model import GCN


ROOT = Path(__file__).resolve().parents[1]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, data, mask):
    model.eval()
    logits = model(data.x, data.edge_index)

    loss = F.cross_entropy(
        logits[mask], data.y[mask]
    ).item()

    pred = logits[mask].argmax(dim=1).cpu().numpy()
    target = data.y[mask].cpu().numpy()

    acc = accuracy_score(target, pred)
    f1 = f1_score(
        target, pred, average="macro", zero_division=0
    )

    return loss, acc, f1


def train(args):
    set_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    )

    dataset, data = load_cora(device=device)

    model_kwargs = {
        "in_channels": dataset.num_features,
        "hidden_channels": args.hidden,
        "out_channels": dataset.num_classes,
        "heads": args.heads,
        "feat_dropout": args.feat_dropout,
        "attn_dropout": args.attn_dropout
    }

    if args.model == "gat":
        model = GAT(
            **model_kwargs,
            attention_mode=args.attention_mode
        ).to(device)
    else:
        model = GCN(**model_kwargs).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    num_params = sum(p.numel() for p in model.parameters())

    print(f"========== {args.model.upper()} 训练 ==========")
    print("Device:", device)
    print("Seed:", args.seed)
    print("Attention Heads:", args.heads)
    print("Hidden Channels:", args.hidden)
    print("Attention Mode:", args.attention_mode if args.model == "gat" else "N/A")
    print("Model Parameters:", num_params)
    print("Experiment Tag:", args.tag if args.tag else "baseline")

    result_dir = ROOT / "results"
    checkpoint_dir = ROOT / "checkpoints"

    result_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    run_tag = f"_{args.tag}" if args.tag else ""
    run_name = f"{args.model}_seed{args.seed}{run_tag}"

    checkpoint_path = checkpoint_dir / f"{run_name}.pt"
    history_path = result_dir / f"{args.model}_history_seed{args.seed}{run_tag}.csv"
    summary_path = result_dir / f"{args.model}_summary_seed{args.seed}{run_tag}.csv"

    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()

        logits = model(data.x, data.edge_index)

        loss = F.cross_entropy(
            logits[data.train_mask],
            data.y[data.train_mask]
        )

        loss.backward()
        optimizer.step()

        train_loss, train_acc, train_f1 = evaluate(
            model, data, data.train_mask
        )

        val_loss, val_acc, val_f1 = evaluate(
            model, data, data.val_mask
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "train_f1": train_f1,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_f1": val_f1
        })

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0

            torch.save(
                model.state_dict(),
                checkpoint_path
            )
        else:
            patience_counter += 1

        if epoch == 1 or epoch % 10 == 0:
            print(
                f"Epoch {epoch:03d} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Train Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Acc: {val_acc:.4f}"
            )

        if patience_counter >= args.patience:
            print(f"Early stopping at epoch {epoch}")
            break

    model.load_state_dict(
        torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True
        )
    )

    test_loss, test_acc, test_f1 = evaluate(
        model, data, data.test_mask
    )

    with open(
        history_path, "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=history[0].keys()
        )
        writer.writeheader()
        writer.writerows(history)

    summary = {
        "model": args.model,
        "attention_mode": args.attention_mode if args.model == "gat" else "N/A",
        "tag": args.tag,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "hidden": args.hidden,
        "heads": args.heads,
        "parameters": num_params,
        "feat_dropout": args.feat_dropout,
        "attn_dropout": args.attn_dropout,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "test_loss": test_loss,
        "test_acc": test_acc,
        "test_f1": test_f1
    }

    with open(
        summary_path, "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=summary.keys()
        )
        writer.writeheader()
        writer.writerow(summary)

    print("\n========== 最终测试结果 ==========")
    print(f"Model: {args.model.upper()}")
    print(f"Attention Mode: {summary['attention_mode']}")
    print(f"Experiment: {args.tag if args.tag else 'baseline'}")
    print(f"Best Epoch: {best_epoch}")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Test Macro-F1: {test_f1:.4f}")
    print(f"训练记录已保存: {history_path}")
    print(f"结果汇总已保存: {summary_path}")
    print(f"最佳模型已保存: {checkpoint_path}")

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model", type=str,
        default="gat", choices=["gat", "gcn"]
    )

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--hidden", type=int, default=8)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--feat-dropout", type=float, default=0.6)
    parser.add_argument("--attn-dropout", type=float, default=0.6)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--weight-decay", type=float, default=0.0005)
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument(
        "--attention-mode",
        type=str,
        default="learned",
        choices=["learned", "uniform"]
    )
    parser.add_argument("--cpu", action="store_true")

    args = parser.parse_args()
    train(args)
