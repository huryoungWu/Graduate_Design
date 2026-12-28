"""Inference adapter for an existing clipped-input RevIN or Dual checkpoint."""
import torch
from torch import nn


class DriftRecovery(nn.Module):
    def __init__(self, backbone, lo, hi, strength=1., window=15):
        super().__init__()
        self.backbone = backbone
        self.window = int(window)
        if self.window < 1 or self.window % 2 == 0 or not 0 <= strength <= 1:
            raise ValueError("Use a positive odd window and strength in [0,1]")
        self.strength = strength
        self.register_buffer("lo", torch.as_tensor(lo, dtype=torch.float32))
        self.register_buffer("hi", torch.as_tensor(hi, dtype=torch.float32))
        if self.lo.ndim != 1 or self.lo.shape != self.hi.shape or not torch.all(self.lo <= self.hi):
            raise ValueError("Expected ordered per-channel bounds")

    def forward(self, x):
        # Input is clean standardized history BEFORE the additional quantile clip.
        if x.size(1) < self.window or x.size(-1) != self.lo.numel():
            raise ValueError("History length or number of channels does not match")
        bounded = x.clamp(self.lo, self.hi)
        excess = x[:, -self.window:] - bounded[:, -self.window:]
        offset = excess.median(dim=1, keepdim=True).values
        return self.backbone(bounded) + self.strength * offset
