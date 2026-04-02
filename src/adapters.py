import torch
import torch.nn as nn


class Adapter(nn.Module):
    def __init__(self, hidden_dim, bottleneck_dim):
        super().__init__()
        self.down_proj = nn.Linear(hidden_dim, bottleneck_dim)
        self.activation = nn.ReLU()
        self.up_proj = nn.Linear(bottleneck_dim, hidden_dim)

    def forward(self, x):
        residual = x
        out = self.down_proj(x)
        out = self.activation(out)
        out = self.up_proj(out)
        return out + residual