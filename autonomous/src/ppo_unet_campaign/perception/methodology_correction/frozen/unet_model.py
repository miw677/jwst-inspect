"""Inference-only copy of the campaign U-net constructor, with explicit normalization."""
import json
import torch
from torch import nn

ARCHITECTURE = "unet-32-64-128-256-transpose-v1"


def validate_architecture(value):
    expected = {"id": ARCHITECTURE, "channels": [32, 64, 128, 256], "input_channels": 3,
                "num_classes": 10, "norm": value.get("norm"), "groups": value.get("groups")}
    if json.dumps(value, sort_keys=True) != json.dumps(expected, sort_keys=True) or any(type(v) is not int for v in value.get("channels", [])) or type(value.get("num_classes")) is not int or type(value.get("input_channels")) is not int:
        raise ValueError("Unsupported or incomplete U-net architecture contract")
    if value["norm"] == "batch" and value["groups"] is None:
        return
    if value["norm"] == "group" and type(value["groups"]) is int and value["groups"] == 8:
        return
    raise ValueError("Only the tested BatchNorm or GroupNorm with eight groups is supported")


def conv(i, o, norm, groups):
    def normalization():
        return nn.BatchNorm2d(o) if norm == "batch" else nn.GroupNorm(groups, o)
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), normalization(), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1), normalization(), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, architecture):
        super().__init__()
        validate_architecture(architecture)
        nc, norm, groups = architecture["num_classes"], architecture["norm"], architecture["groups"]
        self.d1 = conv(3, 32, norm, groups); self.d2 = conv(32, 64, norm, groups); self.d3 = conv(64, 128, norm, groups)
        self.b = conv(128, 256, norm, groups)
        self.u3 = nn.ConvTranspose2d(256, 128, 2, 2); self.c3 = conv(256, 128, norm, groups)
        self.u2 = nn.ConvTranspose2d(128, 64, 2, 2); self.c2 = conv(128, 64, norm, groups)
        self.u1 = nn.ConvTranspose2d(64, 32, 2, 2); self.c1 = conv(64, 32, norm, groups)
        self.out = nn.Conv2d(32, nc, 1)
        self.p = nn.MaxPool2d(2)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 3 or x.shape[-2] % 8 or x.shape[-1] % 8:
            raise ValueError("Raw U-net expects N×3×H×W with H and W divisible by eight; no padding or skip interpolation is performed")
        d1 = self.d1(x); d2 = self.d2(self.p(d1)); d3 = self.d3(self.p(d2))
        b = self.b(self.p(d3))
        x = self.c3(torch.cat([self.u3(b), d3], 1))
        x = self.c2(torch.cat([self.u2(x), d2], 1))
        x = self.c1(torch.cat([self.u1(x), d1], 1))
        return self.out(x)
