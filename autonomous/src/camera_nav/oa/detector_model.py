"""CompactLandmarks, copied unchanged from iteration-2 pose/detector.py so a retrained
detector is architecturally identical to the one that flew (only the landmark count changes)."""
import torch
from torch import nn
from torch.nn import functional as F


class CompactLandmarks(nn.Module):
    def __init__(self, landmark_count):
        super().__init__()

        def block(a, b, stride=1):
            return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1), nn.GroupNorm(8, b), nn.SiLU(),
                                 nn.Conv2d(b, b, 3, 1, 1), nn.GroupNorm(8, b), nn.SiLU())
        self.low = nn.Sequential(block(3, 24, 2), block(24, 40, 2))
        self.context = nn.Sequential(block(40, 64, 2), block(64, 96, 2))
        self.fuse = block(136, 64)
        self.heatmap = nn.Conv2d(64, landmark_count, 1)
        self.visibility = nn.Linear(96, landmark_count)

    def forward(self, rgb):
        low = self.low(rgb); context = self.context(low)
        context_up = F.interpolate(context, size=low.shape[-2:], mode='bilinear', align_corners=False)
        heat = self.heatmap(self.fuse(torch.cat([low, context_up], dim=1)))
        visibility = self.visibility(context.mean(dim=(2, 3)))
        return heat, visibility


def init_from_torchscript(model, ts_path, n_old=98):
    """Copy all weights from an older TorchScript detector; heads keep their first n_old rows."""
    old = torch.jit.load(str(ts_path), map_location="cpu").state_dict()
    new = model.state_dict()
    for k, v in old.items():
        if k not in new:
            continue
        if new[k].shape == v.shape:
            new[k] = v.clone()
        elif k.startswith(("heatmap.", "visibility.")) and new[k].shape[0] > v.shape[0] == n_old:
            new[k][:n_old] = v
    model.load_state_dict(new)
    return model
