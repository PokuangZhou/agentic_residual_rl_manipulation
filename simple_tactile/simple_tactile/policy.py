"""Feeding the tactile map to a policy: flat features or a small CNN encoder.

    obs = env.observe()                                   # obs["tactile"]: (N, 1, rows, cols), 0 / 1
    x = flat_tactile(obs, pool=4)                         # (N, 64) for 32 x 32: concatenate to the proprio vector
    enc = TactileEncoder((32, 32), out_dim=64)            # or learn features end to end
    z = enc(obs["tactile"])                               # (N, 64)
"""
from __future__ import annotations

import torch
from torch import nn


def flat_tactile(obs, key: str = "tactile", pool: int = 1) -> torch.Tensor:
    """(N, rows*cols / pool^2) vector; pool > 1 averages pool x pool taxel blocks (contact fraction per block)."""
    x = obs[key] if isinstance(obs, dict) else obs
    if pool > 1:
        x = nn.functional.avg_pool2d(x, pool, ceil_mode=True)
    return x.flatten(1)


class TactileEncoder(nn.Module):
    """Small CNN: (N, 1, rows, cols) binary map -> (N, out_dim) features."""

    def __init__(self, resolution=(32, 32), out_dim: int = 64, channels=(8, 16)):
        super().__init__()
        c1, c2 = channels
        self.conv = nn.Sequential(nn.Conv2d(1, c1, 5, stride=2, padding=2), nn.ELU(),
                                  nn.Conv2d(c1, c2, 3, stride=2, padding=1), nn.ELU(), nn.Flatten())
        with torch.no_grad():
            n = self.conv(torch.zeros(1, 1, *resolution)).shape[1]
        self.head = nn.Sequential(nn.Linear(n, out_dim), nn.ELU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.conv(x))
