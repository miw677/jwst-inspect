"""Group 2's UNet and DeepLabV3-ResNet50 network classes, extracted so their checkpoints load without the trainer.

Source: Group 2 benchmark release 30ed5c82, src/perception/perception_baseline.py (sha256 4b9bc533c866...),
lines 846-868 (conv, UNet; copied verbatim) and 871-904 (DeepLabR50). The trainer cannot be imported (POSIX-only
modules, shared output paths and MLflow at import time; reference/perception_baseline.py). Change: DeepLabR50 drops
the backbone-weights branch (lines 888-901), so building it does no file I/O; every Group 2 checkpoint holds the
whole network, so the branch only ever chose an initialisation that the checkpoint overwrites. Attribute names are
unchanged, so state-dict keys are the checkpoints' own (tests/G2_benchmark/test_group2_nets.py checks them against
the reference source and the six checkpoints).
"""
from __future__ import annotations

import torch
import torch.nn as nn


def conv(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, nc):
        super().__init__()
        self.d1 = conv(3, 32); self.d2 = conv(32, 64); self.d3 = conv(64, 128)
        self.b = conv(128, 256)
        self.u3 = nn.ConvTranspose2d(256, 128, 2, 2); self.c3 = conv(256, 128)
        self.u2 = nn.ConvTranspose2d(128, 64, 2, 2); self.c2 = conv(128, 64)
        self.u1 = nn.ConvTranspose2d(64, 32, 2, 2); self.c1 = conv(64, 32)
        self.out = nn.Conv2d(32, nc, 1)
        self.p = nn.MaxPool2d(2)

    def forward(self, x):
        d1 = self.d1(x); d2 = self.d2(self.p(d1)); d3 = self.d3(self.p(d2))
        b = self.b(self.p(d3))
        x = self.c3(torch.cat([self.u3(b), d3], 1))
        x = self.c2(torch.cat([self.u2(x), d2], 1))
        x = self.c1(torch.cat([self.u1(x), d1], 1))
        return self.out(x)


class DeepLabR50(nn.Module):
    """torchvision DeepLabV3-ResNet50 (output stride 8, no aux head) with the ASPP image-pool BN swapped for GroupNorm.

    Group 2 swapped that BN because it normalises a 1x1 map, which PyTorch refuses at batch 1 in train mode; the rest
    of the network is torchvision's. Logits are upsampled to the input size inside torchvision.
    """
    def __init__(self, nc):
        super().__init__()
        from torchvision.models.segmentation import deeplabv3_resnet50
        self.m = deeplabv3_resnet50(weights=None, weights_backbone=None, num_classes=nc, aux_loss=False)
        pool = self.m.classifier[0].convs[-1]
        pool[2] = nn.GroupNorm(32, pool[1].out_channels)

    def forward(self, x):
        return self.m(x)["out"]
