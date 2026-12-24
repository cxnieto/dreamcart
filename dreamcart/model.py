"""The network that replaces the game: last four frames and a button in, next frame out."""

import torch
from torch import nn

from .game import COLORS

CONTEXT = 4
ACTIONS = 3


def block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1),
        nn.GELU(),
        nn.Conv2d(cout, cout, 3, padding=1),
        nn.GELU(),
    )


class DreamNet(nn.Module):
    def __init__(self, width: int = 32):
        super().__init__()
        w = width
        self.d1 = block(CONTEXT * COLORS + ACTIONS, w)
        self.d2 = block(w, w * 2)
        self.d3 = block(w * 2, w * 3)
        self.mid = block(w * 3, w * 3)
        self.u3 = block(w * 6, w * 2)
        self.u2 = block(w * 4, w)
        self.u1 = block(w * 2, w)
        self.out = nn.Conv2d(w, COLORS, 1)
        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")

    def forward(self, frames: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """frames: (B, 4, 48, 48) color indices, action: (B,) 0..2. Returns logits (B, 4, 48, 48)."""
        b, _, h, w = frames.shape
        colors = torch.arange(COLORS, device=frames.device).view(1, 1, COLORS, 1, 1)
        x = (frames.unsqueeze(2) == colors).float().view(b, CONTEXT * COLORS, h, w)
        acts = torch.arange(ACTIONS, device=frames.device).view(1, ACTIONS, 1, 1)
        a = (action.view(b, 1, 1, 1) == acts).float().expand(b, ACTIONS, h, w)
        s1 = self.d1(torch.cat([x, a], 1))
        s2 = self.d2(self.pool(s1))
        s3 = self.d3(self.pool(s2))
        m = self.mid(self.pool(s3))
        y = self.u3(torch.cat([self.up(m), s3], 1))
        y = self.u2(torch.cat([self.up(y), s2], 1))
        y = self.u1(torch.cat([self.up(y), s1], 1))
        return self.out(y)
