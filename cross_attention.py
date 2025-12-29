"""
cross_attention.py
-----------------------------
Cross-attention refiner.

- Query: speaker embedding (B,D) -> (B,1,D)
- Key/Value: mixture frames (B,T,D)
- Optional: return attention weights for analysis/visualization

MIT License
"""
from __future__ import annotations
from typing import Tuple
import torch
import torch.nn as nn


class CrossAttentionRefiner(nn.Module):
    def __init__(self, D: int, nhead: int = 4, mlp_hidden: int = 256, dropout: float = 0.0):
        super().__init__()
        self.mha = nn.MultiheadAttention(D, nhead, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(D, mlp_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, D),
        )
        self.ln1 = nn.LayerNorm(D)
        self.ln2 = nn.LayerNorm(D)

    def forward(self, spk_emb: torch.Tensor, mix_frames: torch.Tensor, key_padding_mask: torch.Tensor | None = None, return_attn: bool = False):
        """
        spk_emb: (B,D)
        mix_frames: (B,T,D)
        key_padding_mask: (B,T) with True meaning "ignore" in torch MHA (注意：torch里mask语义是ignore=True)
        """
        if spk_emb.dim() != 2:
            raise ValueError(f"spk_emb must be (B,D), got {tuple(spk_emb.shape)}")
        if mix_frames.dim() != 3:
            raise ValueError(f"mix_frames must be (B,T,D), got {tuple(mix_frames.shape)}")

        q = spk_emb.unsqueeze(1)  # (B,1,D)
        attn_out, attn_w = self.mha(q, mix_frames, mix_frames, key_padding_mask=key_padding_mask, need_weights=True, average_attn_weights=True)
        x = self.ln1(q + attn_out)
        y = self.ffn(x)
        x = self.ln2(x + y)

        refined = x.squeeze(1)  # (B,D)
        if return_attn:
            return refined, attn_w  # attn_w: (B, 1, T)
        return refined
