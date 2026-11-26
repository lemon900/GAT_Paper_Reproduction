from pathlib import Path
import torch
from torch_geometric.datasets import Planetoid
from torch_geometric.transforms import NormalizeFeatures

def load_cora(root=None, device="cpu"):
    if root is None:
        root = Path(__file__).resolve().parents[1] / "data" / "Cora"

    dataset = Planetoid(
        root=str(root),
        name="Cora",
        split="public",
        transform=NormalizeFeatures()
    )

    data = dataset[0].to(device)
    return dataset, data

def show_dataset_info(dataset, data):
    print("========== Cora 数据集信息 ==========")
    print(f"节点数量: {data.num_nodes}")
    print(f"边数量: {data.num_edges}")
    print(f"节点特征维度: {dataset.num_features}")
    print(f"节点类别数量: {dataset.num_classes}")
    print(f"训练集节点数量: {int(data.train_mask.sum())}")
    print(f"验证集节点数量: {int(data.val_mask.sum())}")
    print(f"测试集节点数量: {int(data.test_mask.sum())}")
    print(f"特征矩阵形状: {tuple(data.x.shape)}")
    print(f"标签矩阵形状: {tuple(data.y.shape)}")
    print(f"边索引矩阵形状: {tuple(data.edge_index.shape)}")

    assert data.num_nodes == 2708
    assert dataset.num_features == 1433
    assert dataset.num_classes == 7
    assert int(data.train_mask.sum()) == 140
    assert int(data.val_mask.sum()) == 500
    assert int(data.test_mask.sum()) == 1000

    assert torch.all(
        (data.train_mask.int() + data.val_mask.int() + data.test_mask.int()) <= 1
    )

    print("\n数据集检查通过！")

if __name__ == "__main__":
    dataset, data = load_cora()
    show_dataset_info(dataset, data)
