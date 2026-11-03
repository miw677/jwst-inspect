"""DeepLabV3+ on Group 2's DeepLab: the same dilated ResNet-50 and ASPP, plus a stride-4 decoder for small parts.

The backbone (output stride 8, layer3/layer4 dilated) and the ASPP (rates 12/24/36, image-pool norm swapped for
GroupNorm exactly as in group2_nets.DeepLabR50) have the parameter shapes of Group 2's checkpoint, so
checkpoints.init_deeplabv3plus copies them strictly. New: a 1x1 projection of layer1 (stride 4, 256 -> 48 channels),
two 3x3 convolutions over [upsampled ASPP, projection] and a 1x1 classifier, all normalised by GroupNorm: with the
backbone's BatchNorm frozen by default, freshly initialised BN layers would only act as an identity affine, and
GroupNorm does not depend on the one-view micro-batch. Channel 9 (Inspector) stays in the output, as in the originals.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50
from torchvision.models._utils import IntermediateLayerGetter
from torchvision.models.segmentation.deeplabv3 import ASPP


ASPP_RATES = (12, 24, 36)
ASPP_CHANNELS = 256
BACKBONE_CHANNELS = {"low": 256, "out": 2048}   # layer1 at stride 4, layer4 at stride 8


class DeepLabV3Plus(nn.Module):
    """Dilated ResNet-50 + ASPP + decoder at output stride 4; logits are upsampled to the input size."""
    def __init__(self, nc=10, low_channels=48, decoder_channels=256):
        super().__init__()
        resnet = resnet50(weights=None, replace_stride_with_dilation=[False, True, True])
        self.backbone = IntermediateLayerGetter(resnet, {"layer1": "low", "layer4": "out"})
        self.aspp = ASPP(BACKBONE_CHANNELS["out"], list(ASPP_RATES), ASPP_CHANNELS)
        self.aspp.convs[-1][2] = nn.GroupNorm(32, ASPP_CHANNELS)
        self.low_proj = nn.Sequential(nn.Conv2d(BACKBONE_CHANNELS["low"], low_channels, 1, bias=False),
                                      nn.GroupNorm(16, low_channels), nn.ReLU(inplace=True))
        self.decoder = nn.Sequential(
            nn.Conv2d(ASPP_CHANNELS + low_channels, decoder_channels, 3, padding=1, bias=False),
            nn.GroupNorm(32, decoder_channels), nn.ReLU(inplace=True),
            nn.Conv2d(decoder_channels, decoder_channels, 3, padding=1, bias=False),
            nn.GroupNorm(32, decoder_channels), nn.ReLU(inplace=True))
        self.classifier = nn.Conv2d(decoder_channels, nc, 1)

    def forward(self, x):
        features = self.backbone(x)
        low = features["low"]
        context = F.interpolate(self.aspp(features["out"]), size=low.shape[-2:], mode="bilinear", align_corners=False)
        y = self.classifier(self.decoder(torch.cat([context, self.low_proj(low)], 1)))
        return F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)

