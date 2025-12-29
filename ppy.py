"""
losses.py
--------------------
- SI-SDR
- Multi-scale weighted SI-SDR + alpha * CE

Returns:
  loss, stats dict with per-scale SI-SDR and CE.

MIT License
"""
from __future__ import annotations
from typing import Dict, Tuple
import torch
import torch.nn as nn


def si_sdr(est: torch.Tensor, ref: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    if est.shape != ref.shape:
        raise ValueError(f"est/ref shape mismatch: {tuple(est.shape)} vs {tuple(ref.shape)}")
    if est.dim() != 2:
        raise ValueError("SI-SDR expects (B,T)")
    ref_energy = (ref**2).sum(dim=1, keepdim=True).clamp_min(eps)
    proj = (est * ref).sum(dim=1, keepdim=True) * ref / ref_energy
    e_noise = est - proj
    ratio = (proj**2).sum(dim=1) / (e_noise**2).sum(dim=1).clamp_min(eps)
    return 10.0 * torch.log10(ratio.clamp_min(eps))


class MultiScaleLoss(nn.Module):
    def __init__(self, delta: float = 0.15, gamma: float = 0.2, alpha: float = 0.15):
        super().__init__()
        self.delta = float(delta)
        self.gamma = float(gamma)
        self.alpha = float(alpha)
        self.ce = nn.CrossEntropyLoss()

    def forward(self, s1, s2, s3, gt, logits, spk_id) -> Tuple[torch.Tensor, Dict[str, float]]:
        w1 = 1.0 - self.delta - self.gamma

        si1 = si_sdr(s1, gt)
        si2 = si_sdr(s2, gt)
        si3 = si_sdr(s3, gt)

        l_si = -(w1 * si1 + self.delta * si2 + self.gamma * si3).mean()
        l_ce = self.ce(logits, spk_id)
        loss = l_si + self.alpha * l_ce

        stats = {
            "loss": float(loss.detach().cpu().item()),
            "l_si": float(l_si.detach().cpu().item()),
            "l_ce": float(l_ce.detach().cpu().item()),
            "sisdr_s1": float(si1.mean().detach().cpu().item()),
            "sisdr_s2": float(si2.mean().detach().cpu().item()),
            "sisdr_s3": float(si3.mean().detach().cpu().item()),
        }
        return loss, stats
