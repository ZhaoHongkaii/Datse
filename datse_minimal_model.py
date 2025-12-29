"""
datse_minimal_model.py
---------------------------------
Runnable DATSE-style skeleton with:
- multi-scale encoder
- speaker encoder
- cross-attention refiner
- gTCN separator
- FiLM conditioning
- 3 masks + 3 decoders
- speaker classification head

This is meant for reproduction + ablation friendliness:
- return_debug=True will return intermediates
- mask activation can be sigmoid/relu/softplus

MIT License
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any, Literal, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from multiscale_encoder import MultiScaleEncoder, MultiScaleConfig
from attentive_pool import AttentiveStatsPool
from cross_attention import CrossAttentionRefiner
from gtcn import StackedGatedTCN, GTCNConfig


MaskAct = Literal["sigmoid", "relu", "softplus"]


@dataclass
class ModelConfig:
    N: int = 256
    C: int = 256
    num_spk: int = 1000
    spk_feat: int = 128
    spk_emb: int = 256
    mask_act: MaskAct = "sigmoid"


class SpeakerEncoder(nn.Module):
    def __init__(self, feat: int = 128, emb: int = 256):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, feat, 5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv1d(feat, feat, 3, stride=1, padding=1),
            nn.ReLU(),
        )
        self.pool = AttentiveStatsPool(D=feat, hidden=128)
        self.proj = nn.Sequential(
            nn.Linear(2 * feat, emb),
            nn.ReLU(),
            nn.Linear(emb, emb),
        )

    def forward(self, wav: torch.Tensor):
        if wav.dim() == 2:
            wav = wav.unsqueeze(1)
        h = self.conv(wav)            # (B,feat,T')
        frames = h.transpose(1, 2)    # (B,T',feat)
        pooled = self.pool(frames)    # (B,2feat)
        emb = self.proj(pooled)       # (B,emb)
        emb = F.normalize(emb, p=2, dim=-1)
        return emb, frames


class FiLM(nn.Module):
    def __init__(self, spk_dim: int, C: int):
        super().__init__()
        self.fc = nn.Linear(spk_dim, 2 * C)

    def forward(self, x: torch.Tensor, spk: torch.Tensor):
        gb = self.fc(spk)          # (B,2C)
        gamma, beta = gb.chunk(2, dim=-1)
        return gamma.unsqueeze(-1) * x + beta.unsqueeze(-1)


class SimpleDecoder(nn.Module):
    def __init__(self, N: int, kernel: int, stride: int):
        super().__init__()
        self.deconv = nn.ConvTranspose1d(N, 1, kernel_size=kernel, stride=stride, bias=False)

    def forward(self, z: torch.Tensor):
        return self.deconv(z).squeeze(1)


def _mask_nl(name: MaskAct):
    if name == "sigmoid":
        return torch.sigmoid
    if name == "relu":
        return F.relu
    if name == "softplus":
        return F.softplus
    raise ValueError(f"Unknown mask_act={name}")


class DATSEMinimal(nn.Module):
    def __init__(self, mcfg: ModelConfig = ModelConfig(), ecfg: MultiScaleConfig = MultiScaleConfig(), tcfg: GTCNConfig | None = None):
        super().__init__()
        self.mcfg = mcfg
        self.ecfg = ecfg
        self.mask_act = _mask_nl(mcfg.mask_act)

        self.encoder = MultiScaleEncoder(ecfg)
        self.spk_enc = SpeakerEncoder(mcfg.spk_feat, mcfg.spk_emb)
        self.refiner = CrossAttentionRefiner(D=mcfg.spk_emb, nhead=4, mlp_hidden=256, dropout=0.0)

        self.mix_proj = nn.Conv1d(mcfg.N, mcfg.C, 1)

        if tcfg is None:
            tcfg = GTCNConfig(C=mcfg.C, blocks_per_stack=8, stacks=3, kernel=3, dropout=0.0)
        self.separator = StackedGatedTCN(tcfg)

        self.film = FiLM(mcfg.spk_emb, mcfg.C)

        self.mask1 = nn.Conv1d(mcfg.C, mcfg.N, 1)
        self.mask2 = nn.Conv1d(mcfg.C, mcfg.N, 1)
        self.mask3 = nn.Conv1d(mcfg.C, mcfg.N, 1)

        stride = ecfg.stride()
        self.dec1 = SimpleDecoder(mcfg.N, ecfg.L1, stride)
        self.dec2 = SimpleDecoder(mcfg.N, ecfg.L2, stride)
        self.dec3 = SimpleDecoder(mcfg.N, ecfg.L3, stride)

        self.cls = nn.Linear(mcfg.spk_emb, mcfg.num_spk)

        # optional projection to match D for mix_frames
        self.mixframe_proj = nn.Linear(mcfg.N, mcfg.spk_emb)

    def forward(self, mix: torch.Tensor, ref: torch.Tensor, return_debug: bool = False):
        debug: Dict[str, Any] = {}

        M, M_w, W = self.encoder(mix)   # (B,3,N,K)
        Ms, Mm, Ml = M_w[:, 0], M_w[:, 1], M_w[:, 2]
        debug["W"] = W

        spk, spk_frames = self.spk_enc(ref)   # spk: (B,D)
        debug["spk_raw"] = spk

        # Build mixture frames from Ms: (B,K,N) -> project to D
        mix_frames = self.mixframe_proj(Ms.transpose(1, 2))   # (B,K,D)

        spk_ref = self.refiner(spk, mix_frames)               # (B,D)
        debug["spk_ref"] = spk_ref

        logits = self.cls(spk_ref)

        x = self.mix_proj(Ms)          # (B,C,K)
        x = self.separator(x)          # (B,C,K)
        x = self.film(x, spk_ref)      # (B,C,K)

        m1 = self.mask_act(self.mask1(x))
        m2 = self.mask_act(self.mask2(x))
        m3 = self.mask_act(self.mask3(x))

        z1, z2, z3 = Ms * m1, Mm * m2, Ml * m3

        s1 = self.dec1(z1)
        s2 = self.dec2(z2)
        s3 = self.dec3(z3)

        if not return_debug:
            return s1, s2, s3, logits

        debug.update({"m1": m1, "m2": m2, "m3": m3, "z1": z1, "z2": z2, "z3": z3})
        return s1, s2, s3, logits, debug
