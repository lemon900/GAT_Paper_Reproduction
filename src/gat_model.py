
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.gat_layer import GATLayer


class GAT(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels,
                 heads=8, feat_dropout=0.6, attn_dropout=0.6,
                 attention_mode="learned"):
        super().__init__()

        self.feat_dropout = feat_dropout

        self.gat1 = GATLayer(
            in_channels=in_channels,
            out_channels=hidden_channels,
            heads=heads,
            concat=True,
            dropout=attn_dropout,
            attention_mode=attention_mode
        )

        self.gat2 = GATLayer(
            in_channels=hidden_channels * heads,
            out_channels=out_channels,
            heads=1,
            concat=False,
            dropout=attn_dropout,
            attention_mode=attention_mode
        )

    def forward(self, x, edge_index):
        x = F.dropout(
            x, p=self.feat_dropout, training=self.training
        )

        x = self.gat1(x, edge_index)
        x = F.elu(x)

        x = F.dropout(
            x, p=self.feat_dropout, training=self.training
        )

        x = self.gat2(x, edge_index)
        return x


if __name__ == "__main__":
    torch.manual_seed(42)

    x = torch.randn(5, 4)
    edge_index = torch.tensor([
        [0, 1, 2, 3, 4, 0, 2],
        [1, 2, 3, 4, 0, 2, 0]
    ])

    for mode in ["learned", "uniform"]:
        model = GAT(
            in_channels=4,
            hidden_channels=8,
            out_channels=3,
            heads=8,
            attention_mode=mode
        )

        model.eval()

        with torch.no_grad():
            output = model(x, edge_index)

        assert output.shape == (5, 3)

        print(f"Mode: {mode}")
        print("Output:", output.shape)
        print("Parameters:", sum(
            p.numel() for p in model.parameters()
        ))

    print("GAT 模型测试通过！")
