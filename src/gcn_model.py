
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class GCN(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels,
                 heads=8, feat_dropout=0.6, attn_dropout=0.6):
        super().__init__()

        self.feat_dropout = feat_dropout

        self.conv1 = GCNConv(
            in_channels,
            hidden_channels * heads
        )

        self.conv2 = GCNConv(
            hidden_channels * heads,
            out_channels
        )

    def forward(self, x, edge_index):
        x = F.dropout(x, p=self.feat_dropout, training=self.training)
        x = self.conv1(x, edge_index)
        x = F.elu(x)

        x = F.dropout(x, p=self.feat_dropout, training=self.training)
        x = self.conv2(x, edge_index)

        return x


if __name__ == "__main__":
    torch.manual_seed(42)

    x = torch.randn(5, 4)

    edge_index = torch.tensor([
        [0, 1, 2, 3, 4, 0, 2],
        [1, 2, 3, 4, 0, 2, 0]
    ], dtype=torch.long)

    model = GCN(
        in_channels=4,
        hidden_channels=8,
        out_channels=3,
        heads=8
    )

    output = model(x, edge_index)

    print("========== GCN 模型测试 ==========")
    print("输入形状:", x.shape)
    print("输出形状:", output.shape)
    print("模型参数量:", sum(p.numel() for p in model.parameters()))

    assert output.shape == (5, 3)
    assert torch.isfinite(output).all()

    print("GCN 模型测试通过！")
