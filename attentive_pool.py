"""
attentive_pool.py
----------------------------
Attentive Statistical Pooling (ASP).

Input:
  x: (B,T,D)
Optional:
  padding_mask: (B,T) where True indicates "valid" (or you can use 0/1)

Output:
  pooled: (B,2D)
Optionally returns attention weights w: (B,T,1)

MIT License
"""
from __future__ import annotations
from typing import Tuple
import torch
import torch.nn as nn


class AttentiveStatsPool(nn.Module):
    def __init__(self, D: int, hidden: int = 128, temperature: float = 1.0, eps: float = 1e-8):
        super().__init__()
        self.temperature = float(temperature)
        self.eps = float(eps)
        self.attn = nn.Sequential(
            nn.Linear(D, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None = None, return_weights: bool = False) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        if x.dim() != 3:
            raise ValueError(f"x must be (B,T,D), got {tuple(x.shape)}")

        a = self.attn(x)  # (B,T,1)

        if padding_mask is not None:
            if padding_mask.dim() != 2 or padding_mask.shape[:2] != x.shape[:2]:
                raise ValueError("padding_mask must be (B,T) and match x")
            # mask invalid positions to very negative so softmax ~ 0
            invalid = ~padding_mask.bool()
            a = a.masked_fill(invalid.unsqueeze(-1), -1e9)

        w = torch.softmax(a / self.temperature, dim=1)  # (B,T,1)

        mu = (w * x).sum(dim=1)  # (B,D)
        var = (w * (x - mu.unsqueeze(1)) ** 2).sum(dim=1)
        std = torch.sqrt(var.clamp_min(self.eps))
        pooled = torch.cat([mu, std], dim=-1)

        if return_weights:
            return pooled, w
        return pooled
