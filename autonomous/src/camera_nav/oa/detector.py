"""Landmark heatmap detector on GPU, with a vectorised version of the old decode.

The TorchScript model is the trained iteration-2 detector (run-D147,
sha256 e404630e...). The decode reproduces pose/detector.py:decode exactly:
5x5 peak-local weighted centroid, confidence = vis * min(1, peak/0.25),
sigma clipped to [1, 20] px.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

DETECTOR_SHA = "e404630eb6285d5fb4fd6bbd7345d662201e7e46439d1711a73c215e61e08f12"


def load_landmarks(path):
    d = json.loads(Path(path).read_text())
    lm = sorted(d["landmarks"], key=lambda r: r["index"])
    ids = [r["id"] for r in lm]
    pts = np.array([r["point_jwst_m"] for r in lm], dtype=float)
    return ids, pts


class Detector:
    def __init__(self, path, device="cuda", sha=DETECTOR_SHA):
        data = Path(path).read_bytes()
        got = hashlib.sha256(data).hexdigest()
        if sha and got != sha:
            raise ValueError(f"detector sha mismatch: {got}")
        self.sha = got
        self.device = device
        self.model = torch.jit.load(str(path), map_location=device).eval()

    @torch.inference_mode()
    def predict(self, rgb):
        """rgb: uint8 (H, W, 3) at native 1232x1028. Returns uv_px (98,2), confidence (98,), sigma_px (98,)."""
        h, w = rgb.shape[:2]
        t = torch.from_numpy(np.ascontiguousarray(rgb)).to(self.device)
        t = t.permute(2, 0, 1).unsqueeze(0).float() / 255.0
        heat, vis = self.model(t)
        return self.decode(heat, vis, w, h)

    @staticmethod
    def decode(heat_logits, vis_logits, width, height):
        heat = torch.sigmoid(heat_logits)[0]            # (L, h, w)
        vis = torch.sigmoid(vis_logits)[0]              # (L,)
        L, hh, ww = heat.shape
        sx, sy = width / ww, height / hh
        flat = heat.reshape(L, -1)
        peak, idx = flat.max(dim=1)
        v = idx // ww
        u = idx % ww
        # 5x5 window, clipped at borders like the original.
        pad = F.pad(heat.unsqueeze(0), (2, 2, 2, 2), value=float("nan"))[0]
        ar = torch.arange(5, device=heat.device)
        rows = (v[:, None] + ar[None, :])                # padded coords
        cols = (u[:, None] + ar[None, :])
        patch = pad[torch.arange(L, device=heat.device)[:, None, None], rows[:, :, None], cols[:, None, :]]  # (L,5,5)
        valid = ~torch.isnan(patch)
        pmin = torch.where(valid, patch, torch.full_like(patch, float("inf"))).amin(dim=(1, 2))
        mass = torch.where(valid, torch.clamp(patch - pmin[:, None, None], min=0) + 1e-8, torch.zeros_like(patch))
        yy = (v[:, None, None] - 2 + ar[None, :, None]).float() + 0.5
        xx = (u[:, None, None] - 2 + ar[None, None, :]).float() + 0.5
        den = mass.sum(dim=(1, 2))
        px = (mass * xx).sum(dim=(1, 2)) / den
        py = (mass * yy).sum(dim=(1, 2)) / den
        var = (mass * ((xx - px[:, None, None]) ** 2 * sx * sx + (yy - py[:, None, None]) ** 2 * sy * sy)).sum(dim=(1, 2)) / den / 2
        uv = torch.stack([px * sx, py * sy], dim=1)
        conf = vis * torch.clamp(peak / 0.25, max=1.0)
        sigma = torch.clamp(torch.sqrt(var), 1.0, 20.0)
        return {"uv_px": uv.double().cpu().numpy(),
                "confidence": conf.double().cpu().numpy(),
                "sigma_px": sigma.double().cpu().numpy()}
