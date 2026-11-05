"""Target shadow on the inspector's solar arrays along a recorded encounter: an orthographic depth map of the target along each Sun direction, rasterized with nvdiffrast, read at every array sample point of every kept step.

The solver's illumination covers celestial bodies only. This program adds the target: for each kept step it places the
inspector's array sample points in the release frame from the recorded body origin and attitude, turns the wing points
about their hinge by the recorded wing angle, and reads the target's depth map along the Sun direction of that step's
interval. Sun directions are grouped within a declared angle so one map serves every step of a group. A point outside
the map's footprint cannot be shadowed by the target and counts as lit.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

CLUSTER_DEG = float(os.environ.get("DT_ARRAY_SHADOW_CLUSTER_DEG", "0.05"))
CHUNK = int(os.environ.get("DT_ARRAY_SHADOW_CHUNK", "4096"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True, help="the target release stage whose meshes cast the shadow")
    parser.add_argument("--trace", type=Path, required=True, help="npz of the power trace columns this program reads (step_id, time_s, origin_*_m, sun_*, rIJ, wing_angle_rad)")
    parser.add_argument("--arrays", type=Path, required=True, help="JSON of array sample points in the body frame, with each wing's hinge and axis")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    import torch

    from programs.nvdiffrast_capture import SHADOW_MAP_PX, Renderer, extract

    started = time.perf_counter()
    device = torch.device("cuda", 0)
    props = torch.cuda.get_device_properties(device)
    trace = dict(np.load(args.trace))
    rows_total = len(trace["step_id"])
    arrays = json.loads(args.arrays.read_text(encoding="utf-8"))
    print(f"[SHADOW start] stage={args.stage} trace_rows={rows_total:,} arrays={list(arrays['arrays'])} cluster_deg={CLUSTER_DEG} map_px={SHADOW_MAP_PX} device={props.name} visible={os.environ.get('CUDA_VISIBLE_DEVICES', 'unset')}", flush=True)
    scene = extract(args.stage)
    renderer = Renderer(scene, device)
    print(f"[SHADOW scene] triangles={scene['positions'].shape[0]:,} bounds_min={renderer.bounds_min.tolist()} bounds_max={renderer.bounds_max.tolist()} elapsed_s={time.perf_counter() - started:.1f}", flush=True)
    sun = np.stack([trace["sun_x"], trace["sun_y"], trace["sun_z"]], axis=1).astype(np.float64)
    sun /= np.linalg.norm(sun, axis=1, keepdims=True)
    # greedy grouping of Sun directions within the declared angle, in time order
    cos_tol = math.cos(math.radians(CLUSTER_DEG))
    groups = np.zeros(len(sun), dtype=np.int64)
    centres = [sun[0]]
    for i in range(1, len(sun)):
        if float(sun[i] @ centres[-1]) >= cos_tol:
            groups[i] = len(centres) - 1
        else:
            centres.append(sun[i])
            groups[i] = len(centres) - 1
    print(f"[SHADOW groups] sun_groups={len(centres)} rows={len(sun):,} spread_deg={math.degrees(math.acos(min(1.0, float(np.min(sun @ sun[0]))))):.4f}", flush=True)
    origin = torch.tensor(np.stack([trace["origin_x_m"], trace["origin_y_m"], trace["origin_z_m"]], axis=1), dtype=torch.float32, device=device)
    rotation = torch.tensor(np.stack([trace[f"r{i}{j}"] for i in range(3) for j in range(3)], axis=1).reshape(-1, 3, 3), dtype=torch.float32, device=device)
    wing_angle = torch.tensor(np.nan_to_num(trace["wing_angle_rad"], nan=0.0), dtype=torch.float32, device=device)
    results = {}
    for name, spec in arrays["arrays"].items():
        points = torch.tensor(spec["points_body_m"], dtype=torch.float32, device=device)
        lit = torch.zeros(rows_total, device=device)
        for g, centre in enumerate(centres):
            rows = torch.nonzero(torch.tensor(groups == g, device=device), as_tuple=False)[:, 0]
            shadow = renderer._shadow_map({"toward_light": centre.tolist(), "irradiance": [1.0, 1.0, 1.0], "angle_deg": 0.0, "normalize": True})
            for start in range(0, len(rows), CHUNK):
                idx = rows[start:start + CHUNK]
                body = points[None].expand(len(idx), -1, -1)
                if spec.get("hinge_body_m") is not None:
                    hinge = torch.tensor(spec["hinge_body_m"], dtype=torch.float32, device=device)
                    angle = (wing_angle[idx] - float(spec["rest_angle_rad"]))[:, None]
                    rel = body - hinge
                    c, s = torch.cos(angle), torch.sin(angle)
                    body = hinge + torch.stack([c * rel[..., 0] - s * rel[..., 1], s * rel[..., 0] + c * rel[..., 1], rel[..., 2]], dim=-1)
                world = origin[idx][:, None, :] + torch.einsum("nij,npj->npi", rotation[idx], body)
                flat = world.reshape(-1, 3)
                rel = flat - shadow["centre"]
                u = (rel @ shadow["right"]) / shadow["radius"]
                v = (rel @ shadow["up"]) / shadow["radius"]
                inside = (u.abs() <= 1.0) & (v.abs() <= 1.0)
                vis = torch.where(inside, renderer._visibility(shadow, flat), torch.ones_like(u))
                lit[idx] = vis.reshape(len(idx), -1).mean(dim=1)
        results[f"{name}_lit_fraction"] = lit.cpu().numpy()
        print(f"[SHADOW array] {name} points={len(spec['points_body_m'])} lit_mean={float(lit.mean()):.4f} lit_min={float(lit.min()):.4f} shadowed_rows={int((lit < 0.999).sum()):,}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.stem + ".tmp.npz")
    np.savez(tmp, step_id=trace["step_id"], time_s=trace["time_s"], **results)
    tmp.replace(args.out)
    print(f"[SHADOW done] rows={rows_total:,} out={args.out} peak_allocated_mib={torch.cuda.max_memory_allocated() / 2**20:,.0f} elapsed_s={time.perf_counter() - started:.1f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
