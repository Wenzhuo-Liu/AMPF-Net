"""Round-Robin Cross-Attention Fusion Module."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .dataset import MODALITIES


class R2F(nn.Module):
    """Round-robin fusion layer."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        if heads < 1 or dim % heads:
            raise ValueError("r2f_heads must be a positive divisor of fusion_dim.")
        self.cross_attn = nn.ModuleDict({
            name: nn.MultiheadAttention(dim, heads, batch_first=True)
            for name in MODALITIES
        })
        self.norm = nn.ModuleDict({name: nn.LayerNorm(dim) for name in MODALITIES})

    def forward(self, features: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        updated = {}
        for name in MODALITIES:
            query = features[name]
            kv = torch.cat([features[m] for m in MODALITIES if m != name], dim=1)
            context, _ = self.cross_attn[name](query, kv, kv, need_weights=False)
            updated[name] = self.norm[name](query + context)
        return updated


class GTM(nn.Module):
    """Global Temporal Module."""

    def __init__(
        self, seq_len: int, dim: int, heads: int, layers: int, ffn_ratio: float
    ) -> None:
        super().__init__()
        if heads < 1 or dim % heads:
            raise ValueError("gtm_heads must be a positive divisor of the feature width.")
        if layers < 1:
            raise ValueError("gtm_layers must be positive.")
        self.seq_len = seq_len
        self.dim = dim
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.dropout = nn.Dropout(0.2)
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=int(dim * ffn_ratio),
            dropout=0.2,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, layers, norm=nn.LayerNorm(dim), enable_nested_tensor=False
        )

    def _positional_encoding(self, x: torch.Tensor, pos: nn.ParameterDict) -> torch.Tensor:
        steps = torch.arange(self.seq_len, device=x.device, dtype=x.dtype)
        centers = (steps + 0.5) * (10.0 / self.seq_len)
        times = F.pad(centers, (1, 0))
        angles = times[:, None] * pos["frequencies"] + pos["phases"]
        fourier = torch.cat((angles.sin(), angles.cos()), dim=-1)
        weight = pos["proj"]
        return F.linear(fourier.to(weight.dtype), weight).to(x.dtype)

    def forward(self, x: torch.Tensor, pos: nn.ParameterDict) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1:] != (self.seq_len, self.dim):
            raise ValueError(
                f"Expected (batch, {self.seq_len}, {self.dim}), got {tuple(x.shape)}."
            )
        cls = self.cls_token.expand(x.size(0), -1, -1)
        sequence = torch.cat((cls, x), dim=1) + self._positional_encoding(x, pos)
        return self.encoder(self.dropout(sequence))[:, 0]


class RCFM(nn.Module):
    """Round-Robin Cross-Attention Fusion Module."""

    def __init__(
        self,
        gtm: nn.ModuleDict,
        *,
        r2f_layers: int = 2,
        r2f_heads: int = 8,
        fusion_dim: int | None = None,
    ) -> None:
        super().__init__()
        if set(gtm) != set(MODALITIES):
            raise ValueError("RCFM requires a GTM for each of eeg, ecg, eda, and gaze.")
        if r2f_layers < 1:
            raise ValueError("r2f_layers must be positive.")
        self.gtm = gtm
        dim = gtm["eeg"].dim
        if any(module.dim != dim for module in gtm.values()):
            raise ValueError("Shared positional features require equal GTM widths.")
        if fusion_dim is None:
            fusion_dim = dim
        if fusion_dim < 1:
            raise ValueError("fusion_dim must be positive.")
        self.in_proj = nn.ModuleDict({
            name: nn.Linear(dim, fusion_dim) for name in MODALITIES
        })
        self.out_proj = nn.ModuleDict({
            name: nn.Identity() if fusion_dim == dim else nn.Linear(fusion_dim, dim)
            for name in MODALITIES
        })
        self.r2f = nn.ModuleList(
            R2F(fusion_dim, r2f_heads) for _ in range(r2f_layers)
        )

        self.pos = nn.ParameterDict()
        self.pos["frequencies"] = torch.linspace(math.log(0.25), math.log(8.0), 16).exp()
        self.pos["phases"] = torch.zeros(16)
        self.pos["proj"] = nn.Linear(32, dim, bias=False).weight
        self.pos["modality_embedding"] = nn.init.normal_(torch.empty(4, dim), std=0.02)
        self.dim = 4 * dim

    def forward(self, features: dict[str, torch.Tensor]) -> torch.Tensor:
        x = {name: self.in_proj[name](features[name]) for name in MODALITIES}
        for layer in self.r2f:
            x = layer(x)
        summaries = [
            self.gtm[name](self.out_proj[name](x[name]), self.pos)
            for name in MODALITIES
        ]
        return torch.cat(summaries, dim=-1)
