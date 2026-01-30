#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
deeponet/model.py
DeepONet 模型（优化版，适配 PyTorch 2.9+）
- BranchNet / TrunkNet 使用 MLP（GELU + LayerNorm）
- DeepONetMulti 前向实现用广播与点乘（内存友好）
"""
from __future__ import annotations
import torch
import torch.nn as nn
import math

class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int, dropout: float = 0.0):
        super().__init__()
        mid = max(hidden // 2, 8)
        layers = [
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, mid),
            nn.GELU(),
            nn.LayerNorm(mid),
            nn.Dropout(dropout),
            nn.Linear(mid, out_dim)
        ]
        self.net = nn.Sequential(*layers)

        # weights init
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class BranchNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int, p: int, Q: int, dropout: float = 0.0):
        super().__init__()
        self.p = p
        self.Q = Q
        self.net = MLP(in_dim, hidden, p * Q, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, in_dim)
        out = self.net(x)  # (B, p*Q)
        B = out.shape[0]
        return out.view(B, self.Q, self.p)  # (B, Q, p)

class TrunkNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int, p: int, Q: int, dropout: float = 0.0):
        super().__init__()
        self.p = p
        self.Q = Q
        self.net = MLP(in_dim, hidden, p * Q, dropout=dropout)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        # coords: (N, in_dim)
        out = self.net(coords)  # (N, p*Q)
        N = out.shape[0]
        return out.view(N, self.Q, self.p)  # (N, Q, p)

class DeepONetMulti(nn.Module):
    """
    DeepONetMulti:
      - branch_input: (B, branch_in)
      - trunk_coords: (N, 3)
      returns: (B, N, Q)
    """
    def __init__(self, branch_in: int, trunk_in: int, hidden_b: int, hidden_t: int, p: int, Q: int, dropout: float = 0.0):
        super().__init__()
        self.branch = BranchNet(branch_in, hidden_b, p, Q, dropout=dropout)
        self.trunk = TrunkNet(trunk_in, hidden_t, p, Q, dropout=dropout)
        self.Q = Q
        self.p = p

    def forward(self, branch_input: torch.Tensor, trunk_coords: torch.Tensor) -> torch.Tensor:
        # branch_input: (B, branch_in)
        # trunk_coords: (N, 3)
        # outputs: (B, N, Q)
        branch_out = self.branch(branch_input)   # (B, Q, p)
        trunk_out = self.trunk(trunk_coords)     # (N, Q, p)
        # compute einsum-like: sum over p -> (B, Q, N) then permute
        # To save memory, compute with einsum if optimized backend available
        # branch_out: (B, Q, p), trunk_out: (N, Q, p)
        # result[b, n, q] = sum_p branch_out[b, q, p] * trunk_out[n, q, p]
        # using einsum:
        out = torch.einsum('bqp,nqp->bnq', branch_out, trunk_out)
        return out  # (B, N, Q)