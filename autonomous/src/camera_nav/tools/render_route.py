"""Render FAST (classic nvdiffrast) nav frames along a recorded truth trajectory.

Scene: render/scene/space_supported.usdc (sha b787d9f6..., what the FAST arm used).
Runs inside the Isaac Sim 6.1 container's python (pxr + torch) with the
iteration-2 nvdiffrast build on sys.path. Uses the unchanged iteration-2
renderer (render/cached_raster.py + vendor/published_nvdiffrast_capture.py) and
its frozen encoding, so frames match what the FAST arm saw.

Usage: /isaac-sim/python.sh tools/render_route.py <physical-states.jsonl> <out_dir>
          --o2 /root/o2 [--every 1.0] [--t0 0] [--t1 1e9] [--npz]
Writes out_dir/rgb/NNNNNN.png and out_dir/frames.jsonl (t, png, body state).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("states"); ap.add_argument("out")
    ap.add_argument("--o2", default="/root/o2")
    ap.add_argument("--every", type=float, default=1.0)
    ap.add_argument("--t0", type=float, default=0.0); ap.add_argument("--t1", type=float, default=1e9)
    ap.add_argument("--times", default="", help="comma-separated list of times to render instead of a range")
    ap.add_argument("--headlight", type=float, default=0.0,
                    help="camera-light intensity (renderer irradiance units * m^2); 0 = off, original renderer")
    ap.add_argument("--floods", type=float, default=0.0,
                    help="inspection floodlight intensity (FAST units); 0 = off")
    ap.add_argument("--flood-cone", type=float, default=35.0)
    a = ap.parse_args()
    want = sorted(float(x) for x in a.times.split(",") if x)
    o2 = Path(a.o2)
    sys.path.insert(0, str(o2 / "native-raster-deps")); sys.path.insert(0, str(o2))
    from render.cached_raster import CachedRaster, rotation, reinhard
    from render.sensor_service import FROZEN_RASTER_UNIT_SCALE, MOUNT_CENTER, R_BODY_CAMERA
    from PIL import Image

    W, H, FX = 1232, 1028, 1066.9432974624285
    intr = {"width": W, "height": H, "fx": FX, "fy": FX, "cx": W / 2, "cy": H / 2}
    t_start = time.time()
    import os
    out_abs = Path(a.out).resolve(); states_abs = Path(a.states).resolve()
    os.chdir(o2 / "scene")   # texture paths in the scene are relative (../assets/assets/...)
    module = o2 / "render/vendor/published_nvdiffrast_capture.py"
    if a.headlight > 0 or a.floods > 0:
        module = Path("/root/v3/runs_hl_module.py")
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from make_headlight_renderer import main as make_hl
        make_hl(o2 / "render/vendor/published_nvdiffrast_capture.py", module)
    r = CachedRaster(o2 / "scene/space_supported.usdc", module)
    if a.headlight > 0:
        r.renderer.headlight = {"intensity": [a.headlight] * 3}
    flood_geom = None
    if a.floods > 0:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from oa.lights import flood_geometry, world_floods
        flood_geom = flood_geometry(o2)
    a.out, a.states = str(out_abs), str(states_abs)
    print(f"renderer ready in {time.time() - t_start:.1f}s; lights={r.scene_info['lights']}", flush=True)
    out = Path(a.out); (out / "rgb").mkdir(parents=True, exist_ok=True)
    fo = open(out / "frames.jsonl", "a")
    next_t, n, tw = a.t0, 0, time.time()
    with open(a.states) as f:
        for line in f:
            b = json.loads(line)["body"]
            t = b["t_s"]
            if want:
                if not any(abs(t - w) < 0.05 for w in want):
                    continue
            else:
                if t + 1e-6 < next_t or t > a.t1:
                    continue
                next_t = round(t + a.every, 6)
            R = rotation(b["actual_quaternion_wxyz"])
            row = {"body_state": b, "camera_position_m": (np.asarray(b["actual_position_m"]) + R @ MOUNT_CENTER).tolist(),
                   "camera_to_world_rotation": (R @ R_BODY_CAMERA).tolist(), "intrinsics": intr}
            if flood_geom is not None:
                r.renderer.floods = world_floods(flood_geom, b["actual_position_m"], R, a.floods, a.flood_cone)
            _, res, _ = r.capture(row, W, H, physical_camera={"focal_length_mm": 16.0})
            rgb = reinhard(res["HdrColor"], FROZEN_RASTER_UNIT_SCALE)
            name = f"rgb/t{int(round(t * 10)):07d}.png"   # tenths of a second; unique across runs
            Image.fromarray(rgb).save(out / name, compress_level=1)
            fo.write(json.dumps({"t": t, "png": name, "mean": float(rgb.mean()),
                                 "p": b["actual_position_m"], "q_wxyz": b["actual_quaternion_wxyz"],
                                 "clear": b.get("clearance_lower_bound_m")}) + "\n")
            n += 1
            if n % 200 == 0:
                print(f"{n} frames, t={t:.0f}s, {(time.time() - tw) / n:.3f}s/frame", flush=True)
    fo.close()
    print(f"done: {n} frames, {(time.time() - tw) / max(n, 1):.3f}s/frame", flush=True)


if __name__ == "__main__":
    main()
