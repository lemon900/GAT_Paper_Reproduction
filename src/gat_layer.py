
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import add_self_loops, remove_self_loops, softmax
from torch_geometric.utils import scatter


class GATLayer(nn.Module):
    def __init__(self, in_channels, out_channels, heads=1,
                 concat=True, dropout=0.0, negative_slope=0.2,
                 attention_mode="learned"):
        super().__init__()

        if attention_mode not in ("learned", "uniform"):
            raise ValueError("Invalid attention mode")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.concat = concat
        self.dropout = dropout
        self.negative_slope = negative_slope
        self.attention_mode = attention_mode

        self.linear = nn.Linear(
            in_channels, heads * out_channels, bias=False
        )

        if attention_mode == "learned":
            self.att_src = nn.Parameter(
                torch.empty(1, heads, out_channels)
            )
            self.att_dst = nn.Parameter(
                torch.empty(1, heads, out_channels)
            )
        else:
            self.register_parameter("att_src", None)
            self.register_parameter("att_dst", None)

        output_dim = heads * out_channels if concat else out_channels
        self.bias = nn.Parameter(torch.zeros(output_dim))

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.linear.weight)

        if self.att_src is not None:
            nn.init.xavier_uniform_(self.att_src)
            nn.init.xavier_uniform_(self.att_dst)

        nn.init.zeros_(self.bias)

    def forward(self, x, edge_index, return_attention=False):
        num_nodes = x.size(0)

        edge_index, _ = remove_self_loops(edge_index)
        edge_index, _ = add_self_loops(
            edge_index, num_nodes=num_nodes
        )

        src, dst = edge_index

        x = self.linear(x)
        x = x.view(num_nodes, self.heads, self.out_channels)

        if self.attention_mode == "learned":
            alpha_src = (x * self.att_src).sum(dim=-1)
            alpha_dst = (x * self.att_dst).sum(dim=-1)

            scores = alpha_src[src] + alpha_dst[dst]
            scores = F.leaky_relu(
                scores, negative_slope=self.negative_slope
            )
        else:
            scores = torch.zeros(
                src.size(0), self.heads,
                device=x.device, dtype=x.dtype
            )

        alpha = softmax(scores, dst, num_nodes=num_nodes)

        alpha_drop = F.dropout(
            alpha, p=self.dropout, training=self.training
        )

        messages = x[src] * alpha_drop.unsqueeze(-1)

        out = scatter(
            messages, dst, dim=0,
            dim_size=num_nodes, reduce="sum"
        )

        if self.concat:
            out = out.reshape(
                num_nodes, self.heads * self.out_channels
            )
        else:
            out = out.mean(dim=1)

        out = out + self.bias

        if return_attention:
            return out, (edge_index, alpha)

        return out


if __name__ == "__main__":
    torch.manual_seed(42)

    x = torch.randn(5, 4)
    edge_index = torch.tensor([
        [0, 1, 2, 3, 4, 0, 2],
        [1, 2, 3, 4, 0, 2, 0]
    ])

    for mode in ["learned", "uniform"]:
        layer = GATLayer(
            4, 8, heads=2,
            dropout=0.0,
            attention_mode=mode
        )

        output, (edges, alpha) = layer(
            x, edge_index, return_attention=True
        )

        assert output.shape == (5, 16)
        assert torch.isfinite(output).all()

        attention_sum = scatter(
            alpha, edges[1], dim=0,
            dim_size=5, reduce="sum"
        )

        assert torch.allclose(
            attention_sum,
            torch.ones_like(attention_sum),
            atol=1e-6
        )

        if mode == "uniform":
            assert torch.allclose(
                alpha[:, 0], alpha[:, 1], atol=1e-6
            )

        output.sum().backward()
        assert layer.linear.weight.grad is not None

        print(f"{mode} 注意力测试通过")

    print("GAT 注意力层测试通过！")
