"""
gtcn.py 
------------------
Gated TCN with options:
- depthwise separable conv (optional)
- residual scaling
- return intermediate activations for debug

MIT License
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Dict, Any
import torch
import torch.nn as nn


@dataclass
class GTCNConfig:
    C: int = 256
    blocks_per_stack: int = 8
    stacks: int = 3
    kernel: int = 3
    dropout: float = 0.0
    use_tanh: bool = False
    depthwise: bool = False
    res_scale: float = 1.0


class GatedTCNBlock(nn.Module):
    def __init__(self, C: int, kernel: int, dilation: int, dropout: float, use_tanh: bool, depthwise: bool, res_scale: float):
        super().__init__()
        pad = (kernel - 1) * dilation // 2
        self.res_scale = float(res_scale)
        self.use_tanh = bool(use_tanh)

        if depthwise:
            self.conv = nn.Sequential(
                nn.Conv1d(C, C, kernel_size=kernel, dilation=dilation, padding=pad, groups=C),
                nn.Conv1d(C, 2 * C, kernel_size=1),
            )
        else:
            self.conv = nn.Conv1d(C, 2 * C, kernel_size=kernel, dilation=dilation, padding=pad)

        self.proj = nn.Conv1d(C, C, kernel_size=1)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.GroupNorm(1, C)

    def forward(self, x: torch.Tensor, return_debug: bool = False):
        res = x
        y = self.conv(x)
        a, g = y.chunk(2, dim=1)
        if self.use_tanh:
            a = torch.tanh(a)
        y = a * torch.sigmoid(g)
        y = self.dropout(y)
        y = self.proj(y)
        out = self.norm(res + self.res_scale * y)

        if return_debug:
            return out, {"a": a, "g": g, "y": y}
        return out


class StackedGatedTCN(nn.Module):
    def __init__(self, cfg: GTCNConfig = GTCNConfig()):
        super().__init__()
        self.cfg = cfg
        layers = []
        for _ in range(cfg.stacks):
            for b in range(cfg.blocks_per_stack):
                layers.append(GatedTCNBlock(
                    C=cfg.C, kernel=cfg.kernel, dilation=2**b,
                    dropout=cfg.dropout, use_tanh=cfg.use_tanh,
                    depthwise=cfg.depthwise, res_scale=cfg.res_scale
                ))
        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor, return_debug: bool = False):
        dbg = []
        for layer in self.layers:
            if return_debug:
                x, info = layer(x, return_debug=True)
                dbg.append(info)
            else:
                x = layer(x, return_debug=False)
        if return_debug:
            return x, dbg
        return x
