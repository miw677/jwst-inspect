"""Generate labelled FAST nav frames (with inspection floodlights) for detector training.

Poses are random, NOT taken from any study route:
  camera at landmark-centroid + r*u, r ~ U[11, 25] m, u uniform on the sphere;
  boresight toward a random landmark + N(0, 1.5 m) offset; roll ~ U[0, 2pi);
  rejected if any (non-inspector) mesh vertex is within 2.5 m of the body.
Floodlight intensity is jittered x U[0.7, 1.4] around the flight value.
--dr (29 Oct): appearance randomization per frame (see sample_dr and tools/make_headlight_renderer.py);
floodlight jitter widens to x logU[0.5, 2]. Ranges come from the real telescope's materials and the light
the raster omits, never from PT images.
Labels per landmark: uv_px (pixel-edge coordinates, centres at +0.5), visible
(in image with 2 px margin, in front, and unoccluded per the rendered distance buffer).
Each row also records body_state and fl_gain (31 Oct) so tools/render_poses_pt.py can render the same
frames in PT for the matched R2P perception study.

Usage: /root/isaacpy.sh tools/make_dataset.py <out_dir> --n 6000 --seed 1 [--floods 3e6]
       /root/isaacpy.sh tools/make_dataset.py <out_dir> --states final001=<run>/trajectory.jsonl,... [--every 5]   (L1)
Writes out_dir/img/NNNNNN.png and out_dir/labels.jsonl.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oa.camera import NavCamera  # noqa: E402
from oa.detector import load_landmarks  # noqa: E402
from oa.geom import R_to_quat  # noqa: E402
from oa.lights import flood_geometry, world_floods  # noqa: E402

O2 = Path("/root/o2")


def sample_dr(rng, M, sunE, device):
    """Random appearance for one frame: per material (M) colour mix toward a random colour (half the
    materials), gain 0.6-1.6 with a +-15% per-channel tint, roughness x0.5-2, metallic +-0.3 (half);
    environment seen in specular surfaces: mostly black space with one bright patch (directions within
    25-90 deg of a random axis), peak 0-0.3 x (sun irradiance / pi); indirect light 0-0.06 x (sun / pi).
    A uniform 0-0.8 environment washed every frame out (aluminised sunshield is mirror-like), 29 Oct."""
    import colorsys
    import torch
    t = lambda a: torch.tensor(np.asarray(a, np.float32), device=device)  # noqa: E731
    logu = lambda lo, hi, n=None: np.exp(rng.uniform(np.log(lo), np.log(hi), n))  # noqa: E731
    unit = lambda: (lambda u: u / np.linalg.norm(u))(rng.normal(size=3))  # noqa: E731
    tint = lambda: np.array(colorsys.hsv_to_rgb(rng.random(), rng.uniform(0, 0.35), 1.0))  # noqa: E731
    mix = np.where(rng.random(M) < 0.5, rng.uniform(0, 0.7, M), 0.0)
    mix_color = [colorsys.hsv_to_rgb(rng.random(), rng.uniform(0, 0.7), rng.uniform(0.15, 1.0)) for _ in range(M)]
    return dict(mix=t(mix), mix_color=t(mix_color), gain=t(logu(0.6, 1.6, M)[:, None] * rng.uniform(0.85, 1.15, (M, 3))),
                rough_mul=t(logu(0.5, 2.0, M)), metal_add=t(rng.uniform(-0.3, 0.3, M) * (rng.random(M) < 0.5)),
                env_c0=float(-np.cos(np.radians(rng.uniform(25, 90)))), env_dir=t(unit()),
                env_rgb=t(rng.uniform(0, 0.3) * sunE / np.pi * tint()),
                amb_c0=float(rng.uniform(0.2, 1.0)), amb_dir=t(unit() * rng.uniform(0, 1.0)),
                amb_rgb=t(rng.uniform(0, 0.06) * sunE / np.pi * tint()))


def look_R_JC(cam_pos, target, roll):
    z = target - cam_pos; z /= np.linalg.norm(z)
    a = np.array([0, 0, 1.0]) if abs(z[2]) < 0.9 else np.array([1.0, 0, 0])
    x = np.cross(a, z); x /= np.linalg.norm(x); y = np.cross(z, x)
    R = np.stack([x, y, z], axis=1)
    c, s = np.cos(roll), np.sin(roll)
    return R @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--n", type=int, default=6000); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--floods", type=float, default=3e6); ap.add_argument("--flood-cone", type=float, default=35.0)
    ap.add_argument("--landmarks", default="/root/v3/data/landmarks-v5.json")
    ap.add_argument("--dr", action="store_true", help="appearance randomization (training data only)")
    ap.add_argument("--dr-parts", default="mat,env,amb,fl", help="which randomization parts are on (ablation)")
    ap.add_argument("--dr-v2", action="store_true",
                    help="v2 (29 Oct, after looking at PT development flights): 30%% of materials lose texture and "
                         "base colour entirely (flat colour, half of them near-white/grey)")
    ap.add_argument("--states", default="",
                    help="L1 (31 Oct): NAME=trajectory.jsonl[,NAME=...] of recorded missions; render their poses every "
                         "--every s instead of random poses (flight floodlight gain, no randomization, every frame kept)")
    ap.add_argument("--every", type=float, default=5.0)
    a = ap.parse_args()
    out = Path(a.out).resolve(); (out / "img").mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(O2 / "native-raster-deps")); sys.path.insert(0, str(O2))
    from render.cached_raster import CachedRaster, reinhard
    from render.sensor_service import FROZEN_RASTER_UNIT_SCALE
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from make_headlight_renderer import main as make_hl
    from PIL import Image
    import torch
    module = out / "nvdr_lights.py"; make_hl(O2 / "render/vendor/published_nvdiffrast_capture.py", module)
    geom = flood_geometry(O2)
    os.chdir(O2 / "scene")
    r = CachedRaster(O2 / "scene/space_supported.usdc", module)
    cam = NavCamera(); ids, L = load_landmarks(a.landmarks); c0 = L.mean(axis=0)
    mesh = r.renderer.pos[~r.body_mask].reshape(-1, 3)[::3].contiguous()
    sunE = max(float(np.max(np.asarray(l["irradiance"]))) for l in r.renderer.lights)
    rng = np.random.default_rng(a.seed)
    W, H = cam.width, cam.height
    intr = {"width": W, "height": H, "fx": cam.fx, "fy": cam.fy, "cx": W / 2, "cy": H / 2}
    fo = open(out / "labels.jsonl", "a")
    done = sum(1 for _ in open(out / "labels.jsonl")) if (out / "labels.jsonl").exists() else 0
    tw, k, tries = time.time(), done, 0
    if a.states:
        # L1 perception 2x2 (plan Revision 2): the same labels as random frames, at the poses of recorded missions
        # (trajectory.jsonl, one row per 1 s), so tools/render_poses_pt.py can render the same frames in PT.
        from render.cached_raster import rotation
        seen = {json.loads(l)["image"] for l in open(out / "labels.jsonl")} if done else set()
        step = int(round(a.every * 10))
        for spec in a.states.split(","):
            tag, path = spec.split("=", 1)
            for line in open(path):
                tr = json.loads(line)
                name = f"img/{tag}-t{tr['tick']:06d}.png"
                if tr["tick"] % step or name in seen:
                    continue
                seen.add(name)
                p = np.asarray(tr["p"], float); R_JB = rotation(tr["q"]); cam_pos = p + R_JB @ cam.t_B
                body = {"actual_position_m": p.tolist(), "actual_quaternion_wxyz": list(tr["q"])}
                r.renderer.floods = world_floods(geom, p, R_JB, a.floods, a.flood_cone)
                row = {"body_state": body, "camera_position_m": cam_pos.tolist(),
                       "camera_to_world_rotation": (R_JB @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])).tolist(), "intrinsics": intr}
                _, res, _ = r.capture(row, W, H, physical_camera={"focal_length_mm": 16.0})
                rgb = reinhard(res["HdrColor"], FROZEN_RASTER_UNIT_SCALE)
                dist = res["distance_to_camera"]
                P_C = ((L - p) @ R_JB - cam.t_B) @ cam.R_B_C
                uv = cam.project(P_C)
                inimg = np.isfinite(uv[:, 0]) & cam.in_image(np.nan_to_num(uv, nan=-1), 2)
                rngm = np.linalg.norm(P_C, axis=1)
                vis = np.zeros(len(L), bool)
                for i in np.flatnonzero(inimg):
                    uu, vv = int(uv[i, 0]), int(uv[i, 1])
                    patch = dist[max(0, vv - 1):vv + 2, max(0, uu - 1):uu + 2]
                    vis[i] = np.min(np.abs(patch - rngm[i])) < 0.03 + 0.005 * rngm[i]
                Image.fromarray(rgb).save(out / name, compress_level=1)
                fo.write(json.dumps({"image": name, "uv_px": np.nan_to_num(uv, nan=-1.0).round(3).tolist(),
                                     "visible": vis.astype(int).tolist(), "split": "FINAL", "mean": round(float(rgb.mean()), 2),
                                     "body_state": body, "fl_gain": 1.0, "start": tag, "t": tr["t"]}) + "\n")
                k += 1
                if k % 250 == 0:
                    fo.flush()
                    print(f"{k} frames, {(time.time() - tw) / (k - done):.3f}s/frame", flush=True)
        fo.close()
        print("done", k, flush=True)
        return
    while k < a.n:
        tries += 1
        u = rng.normal(size=3); u /= np.linalg.norm(u)
        cam_pos = c0 + rng.uniform(11, 25) * u
        target = L[rng.integers(len(L))] + rng.normal(0, 1.5, 3)
        R_JC = look_R_JC(cam_pos, target, rng.uniform(0, 2 * np.pi))
        R_JB = R_JC @ cam.R_B_C.T
        p = cam_pos - R_JB @ cam.t_B
        dmin = torch.cdist(torch.tensor(p[None], dtype=torch.float32, device=mesh.device), mesh).min().item()
        if dmin < 2.5:
            continue
        q = R_to_quat(R_JB)                    # xyzw
        body = {"actual_position_m": p.tolist(), "actual_quaternion_wxyz": [q[3], q[0], q[1], q[2]]}
        fl_gain = np.exp(rng.uniform(np.log(0.5), np.log(2.0))) if a.dr else rng.uniform(0.7, 1.4)
        if a.dr and "fl" not in a.dr_parts:
            fl_gain = 1.0
        r.renderer.floods = world_floods(geom, p, R_JB, a.floods * fl_gain, a.flood_cone)
        r.renderer.dr_params = sample_dr(rng, len(r.renderer.materials), sunE, mesh.device) if a.dr else None
        if a.dr and a.dr_v2:
            d = r.renderer.dr_params; M = len(r.renderer.materials)
            drop = torch.tensor(rng.random(M) < 0.3, device=mesh.device)
            pale = torch.tensor(np.stack([np.full(3, v) for v in rng.uniform(0.5, 1.0, M)]), dtype=torch.float32, device=mesh.device)
            use_pale = torch.tensor(rng.random(M) < 0.5, device=mesh.device)[:, None]
            d["mix"] = torch.where(drop, torch.ones_like(d["mix"]), d["mix"])
            d["mix_color"] = torch.where(drop[:, None] & use_pale, pale, d["mix_color"])
        if a.dr:
            d = r.renderer.dr_params
            if "mat" not in a.dr_parts:
                d["mix"] *= 0; d["gain"] = d["gain"] * 0 + 1; d["rough_mul"] = d["rough_mul"] * 0 + 1; d["metal_add"] *= 0
            if "env" not in a.dr_parts:
                d["env_rgb"] *= 0
            if "amb" not in a.dr_parts:
                d["amb_rgb"] *= 0
        row = {"body_state": body, "camera_position_m": cam_pos.tolist(),
               "camera_to_world_rotation": (R_JB @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])).tolist(), "intrinsics": intr}
        _, res, _ = r.capture(row, W, H, physical_camera={"focal_length_mm": 16.0})
        rgb = reinhard(res["HdrColor"], FROZEN_RASTER_UNIT_SCALE)
        if rgb.mean() < 1.0:                  # nothing in view
            continue
        dist = res["distance_to_camera"]
        P_C = ((L - p) @ R_JB - cam.t_B) @ cam.R_B_C
        uv = cam.project(P_C)
        inimg = np.isfinite(uv[:, 0]) & cam.in_image(np.nan_to_num(uv, nan=-1), 2)
        rngm = np.linalg.norm(P_C, axis=1)
        vis = np.zeros(len(L), bool)
        for i in np.flatnonzero(inimg):
            uu, vv = int(uv[i, 0]), int(uv[i, 1])
            patch = dist[max(0, vv - 1):vv + 2, max(0, uu - 1):uu + 2]
            vis[i] = np.min(np.abs(patch - rngm[i])) < 0.03 + 0.005 * rngm[i]
        name = f"img/{a.seed:02d}{k:06d}.png"
        Image.fromarray(rgb).save(out / name, compress_level=1)
        fo.write(json.dumps({"image": name, "uv_px": np.nan_to_num(uv, nan=-1.0).round(3).tolist(),
                             "visible": vis.astype(int).tolist(), "split": "DEV" if rng.random() < 0.05 else "TRAIN",
                             "mean": round(float(rgb.mean()), 2),
                             "body_state": body, "fl_gain": round(float(fl_gain), 6)}) + "\n")   # for matched PT renders
        k += 1
        if k % 250 == 0:
            fo.flush()
            print(f"{k}/{a.n} frames, {(time.time() - tw) / (k - done):.3f}s/frame, accept {k / tries:.2f}", flush=True)
    fo.close()
    print("done", k, flush=True)


if __name__ == "__main__":
    main()
