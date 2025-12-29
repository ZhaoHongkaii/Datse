"""
multiscale_encoder.py
--------------------------------
Multi-scale speech encoder + scale-aware attention.

- 3 parallel Conv1d encoders: short/mid/long windows
- stride = L1/2 (50% overlap on shortest scale)
- ReLU on encoder outputs (Conv-TasNet-style nonnegative latent)

Important practical detail:
Different kernel sizes yield different number of frames K. We must align K across scales
to stack them. This implementation supports:
- align="trim": trim all to min(K)
- align="pad":  pad all to max(K) with zeros

Outputs:
- M:   (B,3,N,K) raw (aligned) multi-scale features
- M_w: (B,3,N,K) weighted features after scale attention
- W:   (B,3,1,1) scale weights

MIT License
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Literal, Tuple, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F


AlignMode = Literal["trim", "pad"]


@dataclass
class MultiScaleConfig:
    N: int = 256
    L1: int = 16
    L2: int = 32
    L3: int = 64
    align: AlignMode = "trim"   # "trim" or "pad"

    def stride(self) -> int:
        return max(1, self.L1 // 2)


class SEScaleAttention(nn.Module):
    """
    SE-style attention over scale dimension S.

    Given M: (B,S,N,K)
      z = mean over (N,K) -> (B,S)
      w = sigmoid(FC2(ReLU(FC1(z)))) -> (B,S)
    """
    def __init__(self, S: int = 3, reduction: int = 1):
        super().__init__()
        hidden = max(1, S // reduction)
        self.fc1 = nn.Linear(S, hidden)
        self.fc2 = nn.Linear(hidden, S)

    def forward(self, M: torch.Tensor) -> torch.Tensor:
        if M.dim() != 4:
            raise ValueError(f"M must be (B,S,N,K), got {tuple(M.shape)}")
        z = M.mean(dim=(2, 3))                   # (B,S)
        w = self.fc2(F.relu(self.fc1(z)))        # (B,S)
        return torch.sigmoid(w).unsqueeze(-1).unsqueeze(-1)  # (B,S,1,1)


def _align_K(Ms: torch.Tensor, Mm: torch.Tensor, Ml: torch.Tensor, mode: AlignMode):
    Ks, Km, Kl = Ms.size(-1), Mm.size(-1), Ml.size(-1)
    if mode == "trim":
        K = min(Ks, Km, Kl)
        return Ms[..., :K], Mm[..., :K], Ml[..., :K]
    elif mode == "pad":
        K = max(Ks, Km, Kl)
        def pad_to(x, K):
            pad = K - x.size(-1)
            return F.pad(x, (0, pad)) if pad > 0 else x
        return pad_to(Ms, K), pad_to(Mm, K), pad_to(Ml, K)
    else:
        raise ValueError(f"Unknown align mode: {mode}")


class MultiScaleEncoder(nn.Module):
    """
    Multi-scale Conv encoder.

    Notes:
    - input x expected as waveform (B,T) or (B,1,T)
    - if you feed normalized waveform (e.g., RMS normalize), training is often more stable.
    """
    def __init__(self, cfg: MultiScaleConfig = MultiScaleConfig()):
        super().__init__()
        self.cfg = cfg
        N, L1, L2, L3 = cfg.N, cfg.L1, cfg.L2, cfg.L3
        stride = cfg.stride()

        self.enc_s = nn.Conv1d(1, N, kernel_size=L1, stride=stride, bias=False)
        self.enc_m = nn.Conv1d(1, N, kernel_size=L2, stride=stride, bias=False)
        self.enc_l = nn.Conv1d(1, N, kernel_size=L3, stride=stride, bias=False)

        self.scale_attn = SEScaleAttention(S=3, reduction=1)

    def forward(self, x: torch.Tensor, return_debug: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor] | Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        if x.dim() != 3 or x.size(1) != 1:
            raise ValueError(f"x must be (B,T) or (B,1,T), got {tuple(x.shape)}")

        Ms = F.relu(self.enc_s(x))  # (B,N,Ks)
        Mm = F.relu(self.enc_m(x))  # (B,N,Km)
        Ml = F.relu(self.enc_l(x))  # (B,N,Kl)

        Ms_a, Mm_a, Ml_a = _align_K(Ms, Mm, Ml, self.cfg.align)

        M = torch.stack([Ms_a, Mm_a, Ml_a], dim=1)  # (B,3,N,K)
        W = self.scale_attn(M)                      # (B,3,1,1)
        M_w = M * W                                 # (B,3,N,K)

        if not return_debug:
            return M, M_w, W
        dbg = {"Ms": Ms, "Mm": Mm, "Ml": Ml, "Ms_a": Ms_a, "Mm_a": Mm_a, "Ml_a": Ml_a}
        return M, M_w, W, dbg
