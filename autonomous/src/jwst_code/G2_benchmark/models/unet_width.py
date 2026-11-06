"""Group 2's UNet layout at another width: a smaller (or larger) segmenter for distillation, so the inspector segments
each image faster.

UNetWidth(nc, width) is group2_nets.UNet with every level's channels scaled: width is the first level's (Group 2's
UNet is 32), the others 2x, 4x and 8x of it. The attribute names are UNet's, so at width 32 the two state dicts are
interchangeable. It is built fresh (the trainer's --width): no Group 2 checkpoint has its shapes. Checkpoints record
it as arch {"class": "UNetWidth", "kwargs": {"nc": ..., "width": ...}}, which every loader reads.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from G2_benchmark.models.group2_nets import conv


class UNetWidth(nn.Module):
    def __init__(self, nc, width: int = 32):
        super().__init__()
        w = int(width)
        if w < 1:
            raise ValueError(f"UNet width must be a positive number of channels, not {width!r}")
        self.width = w
        self.d1 = conv(3, w); self.d2 = conv(w, 2 * w); self.d3 = conv(2 * w, 4 * w)
        self.b = conv(4 * w, 8 * w)
        self.u3 = nn.ConvTranspose2d(8 * w, 4 * w, 2, 2); self.c3 = conv(8 * w, 4 * w)
        self.u2 = nn.ConvTranspose2d(4 * w, 2 * w, 2, 2); self.c2 = conv(4 * w, 2 * w)
        self.u1 = nn.ConvTranspose2d(2 * w, w, 2, 2); self.c1 = conv(2 * w, w)
        self.out = nn.Conv2d(w, nc, 1)
        self.p = nn.MaxPool2d(2)

    def forward(self, x):
        d1 = self.d1(x); d2 = self.d2(self.p(d1)); d3 = self.d3(self.p(d2))
        b = self.b(self.p(d3))
        x = self.c3(torch.cat([self.u3(b), d3], 1))
        x = self.c2(torch.cat([self.u2(x), d2], 1))
        x = self.c1(torch.cat([self.u1(x), d1], 1))
        return self.out(x)
