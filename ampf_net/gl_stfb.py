"""Global-Local Spatio-Temporal Feature Extraction Backbone."""

from __future__ import annotations

import torch
from torch import nn


class ScaleBranch(nn.Sequential):
    def __init__(
        self,
        channels: int,
        filters: int,
        kernel: int,
        temporal_kernel: int,
        depth_multiplier: int,
        pool1: int,
        pool2: int,
    ) -> None:
        dim = filters * depth_multiplier
        super().__init__(
            nn.Conv2d(1, filters, (1, kernel), padding="same", bias=False),
            nn.BatchNorm2d(filters),
            nn.Conv2d(filters, dim, (channels, 1), groups=filters, bias=False),
            nn.BatchNorm2d(dim),
            nn.ELU(),
            nn.AvgPool2d((1, pool1)),
            nn.Dropout(0.2),
            nn.Conv2d(
                dim, dim, (1, temporal_kernel), padding="same", groups=dim, bias=False
            ),
            nn.BatchNorm2d(dim),
            nn.ELU(),
            nn.AvgPool2d((1, pool2)),
            nn.Dropout(0.2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x).squeeze(2).transpose(1, 2).contiguous()


class LMSM(nn.Module):
    """Local Multi-Scale Spatio-Temporal Encoding Module."""

    def __init__(
        self,
        channels: int,
        kernels: tuple[int, ...],
        filters: tuple[int, ...],
        temporal_kernel: int,
        depth_multiplier: int,
        pool1: int,
        pool2: int,
    ) -> None:
        super().__init__()
        if not kernels or len(kernels) != len(filters):
            raise ValueError("Provide one filter count for each kernel.")
        if min(*kernels, *filters, temporal_kernel, depth_multiplier) < 1:
            raise ValueError("Kernel sizes and filter counts must be positive.")
        if len(set(filters)) != 1:
            raise ValueError("Scale attention requires equal widths across branches.")
        self.num_scales = len(kernels)
        self.branches = nn.ModuleList(
            ScaleBranch(channels, count, kernel, temporal_kernel, depth_multiplier, pool1, pool2)
            for kernel, count in zip(kernels, filters)
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = x.unsqueeze(1)
        return [branch(x) for branch in self.branches]


class ScaleAttention(nn.Module):
    """Apply self-attention across scales at each time step."""

    def __init__(self, scale_dim: int, heads: int) -> None:
        super().__init__()
        if heads < 1 or scale_dim % heads:
            raise ValueError("csim_heads must be a positive divisor of the scale width.")
        self.attn = nn.MultiheadAttention(scale_dim, heads, dropout=0.2, batch_first=True)
        self.norm = nn.LayerNorm(scale_dim)
        self.dropout = nn.Dropout(0.2)

    def forward(self, branches: list[torch.Tensor]) -> tuple[torch.Tensor, ...]:
        x = torch.stack(branches, dim=2)
        batch, steps, scales, dim = x.shape
        x = x.reshape(batch * steps, scales, dim)
        attended, _ = self.attn(x, x, x, need_weights=False)
        x = self.norm(x + self.dropout(attended))
        return x.reshape(batch, steps, scales, dim).unbind(dim=2)


class DGASW(nn.Module):
    """Dual-Granularity Adaptive Scale Weighting."""

    def __init__(self, num_scales: int, scale_dim: int) -> None:
        super().__init__()
        dim = num_scales * scale_dim
        hidden = max(1, dim // 4)
        self.gate = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, num_scales),
        )
        self.dropout = nn.Dropout(0.2)
        self.modality_logits = nn.Parameter(torch.zeros(num_scales))

    def modality_weights(self) -> torch.Tensor:
        return self.modality_logits.softmax(dim=-1)

    def forward(self, branches: tuple[torch.Tensor, ...]) -> torch.Tensor:
        pooled = torch.cat(branches, dim=-1).mean(dim=1)
        sample_weights = self.gate(self.dropout(pooled)).softmax(dim=-1)
        joint_weights = sample_weights * self.modality_weights()
        joint_weights = joint_weights / (joint_weights.sum(dim=-1, keepdim=True) + 1e-8)
        return torch.cat(
            [x * joint_weights[:, i, None, None] for i, x in enumerate(branches)],
            dim=-1,
        )


class CSIM(nn.Module):
    """Cross-Scale Interaction Module."""

    def __init__(self, num_scales: int, scale_dim: int, heads: int) -> None:
        super().__init__()
        self.attention = ScaleAttention(scale_dim, heads)
        self.dgasw = DGASW(num_scales, scale_dim)

    def forward(self, branches: list[torch.Tensor]) -> torch.Tensor:
        return self.dgasw(self.attention(branches))


class GLSTFB(nn.Module):
    """Global-Local Spatio-Temporal Feature Extraction Backbone."""

    def __init__(
        self,
        channels: int,
        samples: int,
        *,
        kernels: tuple[int, ...] = (15, 31, 63, 125),
        filters: tuple[int, ...] = (9, 9, 9, 9),
        temporal_kernel: int = 15,
        depth_multiplier: int = 2,
        pool1: int = 8,
        pool2: int = 7,
        csim_heads: int = 2,
    ) -> None:
        super().__init__()
        if min(channels, pool1, pool2) < 1 or samples < pool1 * pool2:
            raise ValueError("Signal dimensions must support both pooling stages.")
        self.input_shape = (channels, samples)
        self.lmsm = LMSM(
            channels, kernels, filters, temporal_kernel, depth_multiplier, pool1, pool2
        )
        self.csim = CSIM(self.lmsm.num_scales, filters[0] * depth_multiplier, csim_heads)
        self.seq_len, self.dim = self._infer_shape()

    @torch.no_grad()
    def _infer_shape(self) -> tuple[int, int]:
        self.lmsm.eval()
        try:
            branches = self.lmsm(torch.zeros(1, *self.input_shape))
        finally:
            self.lmsm.train()
        features = self.csim(branches)
        return features.shape[1], features.shape[2]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1:] != self.input_shape:
            raise ValueError(
                f"Expected (batch, {self.input_shape[0]}, {self.input_shape[1]}), "
                f"got {tuple(x.shape)}."
            )
        return self.csim(self.lmsm(x))
