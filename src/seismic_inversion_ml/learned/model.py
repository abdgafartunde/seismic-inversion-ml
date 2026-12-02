"""Compact, original InversionNet-style learned inverse; optional PyTorch."""

import torch
from torch import nn
from torch.nn import functional as F


def block(cin, cout, kernel, stride):
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel, stride=stride, padding=(kernel[0] // 2, kernel[1] // 2)),
        nn.GroupNorm(4, cout),
        nn.SiLU(),
    )


class CompactInversionNet(nn.Module):
    """Map (B,5,1000,70) to (B,1,70,70), in normalized units."""

    architecture = "compact-inversionnet-v1"

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            block(5, 16, (9, 3), (4, 1)),
            block(16, 24, (5, 3), (4, 2)),
            block(24, 32, (3, 3), (2, 2)),
            block(32, 48, (3, 3), (2, 2)),
            block(48, 64, (3, 3), (2, 2)),
        )
        # Encoder produces 64 x 8 x 5; preserve the ordered shot/receiver features.
        self.bottleneck = nn.Sequential(nn.Flatten(), nn.Linear(64 * 8 * 5, 64 * 9 * 9), nn.SiLU())
        self.dec1 = block(64, 32, (3, 3), (1, 1))
        self.dec2 = block(32, 16, (3, 3), (1, 1))
        self.dec3 = block(16, 8, (3, 3), (1, 1))
        self.out = nn.Conv2d(8, 1, 3, padding=1)

    def forward(self, x):
        if x.ndim != 4 or tuple(x.shape[1:]) != (5, 1000, 70):
            raise ValueError("expected (batch,5,1000,70) input")
        z = self.bottleneck(self.encoder(x)).reshape(x.shape[0], 64, 9, 9)
        for size, decoder in ((18, self.dec1), (35, self.dec2), (70, self.dec3)):
            z = decoder(F.interpolate(z, size=(size, size), mode="bilinear", align_corners=False))
        return torch.sigmoid(self.out(z))
