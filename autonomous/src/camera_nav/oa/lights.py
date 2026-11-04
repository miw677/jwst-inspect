"""Inspection floodlights (oa-v3): the four Inspector floodlights already in the
physical scene (assets/mission_scene_flat.usdc), switched on for navigation.

Geometry is read from the USD in the Inspector body frame. Per capture the
lights are moved with the body pose. The PT arm uses the USD lights themselves
(tools/render_route_pt.py --floods); the FAST arm models them as spot lights
without shadows (tools/make_headlight_renderer.py).
"""
from pathlib import Path

import numpy as np

FLOODLIGHTS = [f"/World/Inspector/{s}ArmPivot/Arm/Floodlights/{b}/Pan/Tilt/Light"
               for s in ("Left", "Right") for b in ("Top", "Bottom")]


def flood_geometry(o2="/root/o2"):
    """[(pos_body (3,), dir_body (3,))] for the four floodlights."""
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(str(Path(o2) / "assets/mission_scene_flat.usdc"))
    tc = Usd.TimeCode.Default()
    M_b = np.array(UsdGeom.Xformable(stage.GetPrimAtPath("/World/Inspector")).ComputeLocalToWorldTransform(tc))
    R_b, t_b = M_b[:3, :3], M_b[3, :3]          # USD row-vector convention: world = local @ R + t
    out = []
    for lp in FLOODLIGHTS:
        M = np.array(UsdGeom.Xformable(stage.GetPrimAtPath(lp)).ComputeLocalToWorldTransform(tc))
        pos_w, fwd_w = M[3, :3], -M[2, :3] / np.linalg.norm(M[2, :3])
        pos_b = (pos_w - t_b) @ np.linalg.inv(R_b)
        dir_b = fwd_w @ np.linalg.inv(R_b); dir_b /= np.linalg.norm(dir_b)
        out.append((pos_b, dir_b))
    return out


def world_floods(geom, p_body, R_JB, intensity, cone_deg=35.0, softness=0.3):
    """Spot-light dicts in the world frame for the FAST renderer."""
    co = float(np.cos(np.radians(cone_deg)))
    ci = float(np.cos(np.radians(cone_deg * (1 - softness))))
    out = []
    for pos_b, dir_b in geom:
        out.append({"pos": (np.asarray(p_body) + R_JB @ pos_b).tolist(), "dir": (R_JB @ dir_b).tolist(),
                    "intensity": float(intensity), "cos_outer": co, "cos_inner": ci})
    return out
