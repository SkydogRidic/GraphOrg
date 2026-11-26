"""微图上的 GNN 模型（scatter 实现，不依赖 DGL NodeFlow）。

微图 = (节点集, 诱导边, seed 位置)：L 层消息传递在整个微图上做，
输出只取 seed 行 —— 对应"社区微图作为训练执行单元"的设计。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GCNMicrograph(nn.Module):
    def __init__(self, feat_dim, hidden, n_classes, n_layers, dropout):
        super().__init__()
        self.n_layers = max(int(n_layers), 1)
        dims = [feat_dim] + [hidden] * (self.n_layers - 1) + [n_classes]
        self.layers = nn.ModuleList(
            [nn.Linear(dims[i], dims[i + 1]) for i in range(self.n_layers)])
        self.dropout = dropout

    def forward(self, feat, ei, norm_w, out_idx):
        h = feat
        for i, lin in enumerate(self.layers):
            msg = h[ei[0]] * norm_w.unsqueeze(1)
            agg = torch.zeros_like(h).index_add_(0, ei[1], msg)
            h = lin(agg)
            if i < self.n_layers - 1:
                h = F.relu(h)
                h = F.dropout(h, p=self.dropout, training=self.training)
        return h[out_idx]
