"""Damage sites from Group 1's fault pack, telescope triangles from the flown scene, and line-of-sight tests.

The Option A scene (space_supported.usdc) and the fault pack's base (jwst_inspect_scene v2) share one frame:
segment and sunshield prims have identical bounds (checked 31 Oct), so site coordinates are used as published.
"""
import csv
import json
from pathlib import Path

import numpy as np

FAULT_PACK = '/data/shared/assets/digital_twin/jwst_anomaly_scenes/versions/v3'


def load_sites(labels_csv, scene='combined_full'):
    """Drawn damage sites of one fault-pack scene: key, family, position, unit normal, size."""
    out = []
    for r in csv.DictReader(open(labels_csv)):
        if r['scene'] != scene or r['drawn'] != 'True':
            continue
        n = np.array([float(r['normal_x']), float(r['normal_y']), float(r['normal_z'])])
        out.append(dict(key=r['anomaly_key'], family=r['family_class'], location=r['location'],
                        p=np.array([float(r['x_m']), float(r['y_m']), float(r['z_m'])]),
                        n=n / np.linalg.norm(n), size=float(r['characteristic_size_m']),
                        g1_observability=json.loads(r['observability'] or '{}')))
    return out


def extract_triangles(usd_path, out_npz, skip=('/World/Inspector',)):
    """World-space triangles (n,3,3) of every visible mesh outside `skip`. Needs pxr."""
    from pxr import Usd, UsdGeom
    st = Usd.Stage.Open(str(usd_path))
    cache = UsdGeom.XformCache()
    tris = []
    for prim in st.Traverse():
        path = str(prim.GetPath())
        if not prim.IsA(UsdGeom.Mesh) or any(path.startswith(s) for s in skip):
            continue
        if UsdGeom.Imageable(prim).ComputeVisibility() != UsdGeom.Tokens.inherited:
            continue
        m = UsdGeom.Mesh(prim)
        pts, cnt, ind = m.GetPointsAttr().Get(), m.GetFaceVertexCountsAttr().Get(), m.GetFaceVertexIndicesAttr().Get()
        if not pts or not cnt:
            continue
        M = np.array(cache.GetLocalToWorldTransform(prim))           # row-vector convention
        P = np.c_[np.asarray(pts, float), np.ones(len(pts))] @ M
        P = P[:, :3] / P[:, 3:]
        ind = np.asarray(ind); k = 0
        for c in cnt:                                                   # fan triangulation
            f = ind[k:k + c]; k += c
            for j in range(1, c - 1):
                tris.append(P[[f[0], f[j], f[j + 1]]])
    tris = np.asarray(tris, np.float32)
    np.savez_compressed(out_npz, tris=tris, source=str(usd_path))
    return tris


class Occluder:
    """Brute-force GPU ray casting (Moller-Trumbore) against all telescope triangles."""

    def __init__(self, tris, device='cuda'):
        import torch
        self.torch = torch
        t = torch.as_tensor(np.asarray(tris), dtype=torch.float32, device=device)
        self.v0, self.e1, self.e2 = t[:, 0], t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        self.device = device

    def blocked(self, origins, targets, end_margin=0.03, chunk=4096):
        """True where the segment origin->target hits a triangle before target - end_margin metres."""
        torch = self.torch
        o = torch.as_tensor(np.asarray(origins), dtype=torch.float32, device=self.device)
        tg = torch.as_tensor(np.asarray(targets), dtype=torch.float32, device=self.device)
        d = tg - o; L = d.norm(dim=1, keepdim=True); d = d / L
        out = torch.zeros(len(o), dtype=torch.bool, device=self.device)
        tri_chunk = max(1, 2 ** 26 // max(1, min(chunk, len(o))))
        for i in range(0, len(o), chunk):
            oi, di, Li = o[i:i + chunk, None], d[i:i + chunk, None], L[i:i + chunk]
            hit = torch.zeros(len(oi), dtype=torch.bool, device=self.device)
            for j in range(0, len(self.v0), tri_chunk):
                v0, e1, e2 = self.v0[None, j:j + tri_chunk], self.e1[None, j:j + tri_chunk], self.e2[None, j:j + tri_chunk]
                p = torch.cross(di.expand(-1, e2.shape[1], -1), e2.expand(len(oi), -1, -1), dim=2)
                det = (e1 * p).sum(2)
                inv = 1.0 / torch.where(det.abs() < 1e-12, torch.full_like(det, 1e-12), det)
                s = oi - v0
                u = (s * p).sum(2) * inv
                q = torch.cross(s, e1.expand(len(oi), -1, -1), dim=2)
                v = (di * q).sum(2) * inv
                t = (e2 * q).sum(2) * inv
                h = (det.abs() > 1e-12) & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-4) & (t < Li - end_margin)
                hit |= h.any(1)
            out[i:i + chunk] = hit
        return out.cpu().numpy()
