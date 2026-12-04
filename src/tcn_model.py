"""Causal temporal convolutional network for next-day AQI categories."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class CausalConv1d(nn.Module):
    """Left-padded 1D convolution; timestep t cannot depend on t+1 or later."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 dilation: int = 1):
        super().__init__()
        self.left_padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size,
                              dilation=dilation, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.left_padding, 0)))


class TemporalResidualBlock(nn.Module):
    """Two causal dilated convolutions with a projected residual path."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 dilation: int, dropout: float):
        super().__init__()
        self.conv1 = CausalConv1d(in_channels, out_channels, kernel_size, dilation)
        self.conv2 = CausalConv1d(out_channels, out_channels, kernel_size, dilation)
        self.dropout = nn.Dropout(dropout)
        self.residual = (nn.Identity() if in_channels == out_channels
                         else nn.Conv1d(in_channels, out_channels, kernel_size=1))
        self.activation = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.dropout(self.activation(self.conv1(x)))
        y = self.dropout(self.activation(self.conv2(y)))
        return self.activation(y + self.residual(x))


class AQITCN(nn.Module):
    """Sequence classifier with dilations 1, 2, 4, 8 and end-step pooling."""

    def __init__(self, input_features: int = 76, num_classes: int = 6,
                 channels: tuple[int, ...] = (16, 16, 16, 16),
                 kernel_size: int = 3, dropout: float = 0.2):
        super().__init__()
        if not channels:
            raise ValueError("At least one TCN residual block is required")
        blocks = []
        in_channels = input_features
        for i, out_channels in enumerate(channels):
            blocks.append(TemporalResidualBlock(in_channels, out_channels, kernel_size,
                                                dilation=2 ** i, dropout=dropout))
            in_channels = out_channels
        self.network = nn.Sequential(*blocks)
        self.classifier = nn.Linear(in_channels, num_classes)
        self.input_features = input_features
        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Accept [batch, time, features], classify from the final time step."""
        if x.ndim != 3 or x.shape[-1] != self.input_features:
            raise ValueError(f"Expected [batch, time, {self.input_features}] input")
        temporal = self.network(x.transpose(1, 2))
        return self.classifier(temporal[:, :, -1])
