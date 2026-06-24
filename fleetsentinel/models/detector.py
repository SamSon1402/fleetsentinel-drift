"""Deployed contamination detector.

A small CNN that classifies a frame as contaminated vs clean. Its penultimate
embedding is the signal FleetSentinel monitors for drift — production drift
detection works in feature space, not raw pixels, because that is where the model
actually "sees".
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class ContaminationDetector(nn.Module):
    def __init__(self, in_channels: int = 3, width: int = 32, embed_dim: int = 128,
                 n_classes: int = 2) -> None:
        super().__init__()
        self.features = nn.Sequential(
            _block(in_channels, width),
            _block(width, width * 2),
            _block(width * 2, width * 4),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Linear(width * 4, embed_dim)
        self.head = nn.Linear(embed_dim, n_classes)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        z = self.pool(self.features(x)).flatten(1)
        return torch.relu(self.proj(z))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(x))
