"""AMPF-Net for driver cognitive workload recognition."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from .dataset import CL_DRIVE_SHAPES, MODALITIES
from .gl_stfb import GLSTFB
from .rcfm import GTM, RCFM


class Classifier(nn.Module):
    def __init__(self, dim: int, num_classes: int, hidden_ratio: float) -> None:
        super().__init__()
        hidden = max(1, round(dim * hidden_ratio))
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AMPFNet(nn.Module):
    """Attention-Guided Multimodal Physiological Signal Fusion Network.

    input_shapes specifies (channels, samples) for EEG, ECG, EDA, and gaze.
    """

    def __init__(
        self,
        input_shapes: dict[str, tuple[int, int]] | None = None,
        *,
        num_classes: int = 2,
        kernels: tuple[int, ...] = (15, 31, 63, 125),
        filters: tuple[int, ...] = (9, 9, 9, 9),
        csim_heads: int = 2,
        r2f_heads: int = 8,
        r2f_layers: int = 2,
        gtm_heads: int = 8,
        gtm_layers: int = 2,
        fusion_dim: int | None = None,
        hidden_ratio: float = 0.5,
        temporal_kernel: int = 15,
        depth_multiplier: int = 2,
        pool1: int = 8,
        pool2: int = 7,
        ffn_ratio: float = 2.0,
    ) -> None:
        super().__init__()
        if input_shapes is None:
            input_shapes = CL_DRIVE_SHAPES
        elif input_shapes.keys() != CL_DRIVE_SHAPES.keys():
            raise ValueError("input_shapes must contain exactly eeg, ecg, eda, and gaze.")
        if num_classes < 2:
            raise ValueError("num_classes must be at least 2.")
        self.backbones = nn.ModuleDict()
        gtm = nn.ModuleDict()

        for name in MODALITIES:
            shape = input_shapes[name]
            if not isinstance(shape, (tuple, list)) or len(shape) != 2:
                raise ValueError(f"Expected (channels, samples) for {name}, got {shape}.")
            backbone = GLSTFB(
                *shape,
                kernels=kernels,
                filters=filters,
                temporal_kernel=temporal_kernel,
                depth_multiplier=depth_multiplier,
                pool1=pool1,
                pool2=pool2,
                csim_heads=csim_heads,
            )
            self.backbones[name] = backbone
            gtm[name] = GTM(backbone.seq_len, backbone.dim, gtm_heads, gtm_layers, ffn_ratio)

        self.rcfm = RCFM(gtm, r2f_layers=r2f_layers, r2f_heads=r2f_heads, fusion_dim=fusion_dim)
        self.classifier = Classifier(self.rcfm.dim, num_classes, hidden_ratio)

    def __repr__(self) -> str:
        return (
            f"AMPFNet(r2f_layers={len(self.rcfm.r2f)}, "
            f"num_classes={self.classifier.net[-1].out_features})"
        )

    def forward(
        self,
        eeg: torch.Tensor,
        ecg: torch.Tensor,
        eda: torch.Tensor,
        gaze: torch.Tensor,
    ) -> torch.Tensor:
        """Return logits for inputs shaped (batch, channels, samples)."""
        inputs = {"eeg": eeg, "ecg": ecg, "eda": eda, "gaze": gaze}
        if any(not isinstance(x, torch.Tensor) or x.ndim != 3 for x in inputs.values()):
            raise ValueError("Expected signals shaped (batch, channels, samples).")
        if len({x.size(0) for x in inputs.values()}) != 1:
            raise ValueError("All modalities must have the same batch size.")
        features = {name: self.backbones[name](x) for name, x in inputs.items()}
        return self.classifier(self.rcfm(features))


def load_checkpoint(source: str | Path | dict) -> dict[str, torch.Tensor]:
    """Return the weights from a saved checkpoint or a bare state dictionary."""
    if isinstance(source, (str, Path)):
        source = torch.load(source, map_location="cpu", weights_only=True)
    if isinstance(source, dict):
        state = source.get("state_dict", source)
        if isinstance(state, dict) and state and all(
            isinstance(value, torch.Tensor) for value in state.values()
        ):
            return state
    raise TypeError("Expected a state dictionary or a checkpoint containing 'state_dict'.")
