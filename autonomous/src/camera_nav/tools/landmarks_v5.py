"""Extend the 98-landmark catalog (landmarks-v4) with corners on the structure the
camera sees when it is on the shadowed side (bus, solar array, sunshield back,
supports). Runs on a GPU inside the Isaac Sim container (/root/isaacpy.sh).

Method
1. Candidates: mesh vertices of non-inspector instances where incident face
   normals differ by > 60 degrees (geometric corners), de-duplicated at 2 cm.
2. Poses: truth1462 poses inside the measured blind spans, every 5 s.
   Visibility per candidate per pose: in image (12 px margin), in front, and not
   occluded (rendered distance at the pixel within 3 cm + 0.5% of range).
3. Greedy cover: repeatedly add the candidate that is visible in the most poses
   that still have fewer than `need` visible landmarks (v4 + chosen), keeping
   0.5 m minimum spacing. Stop at `max_new` or when every coverable pose is covered.
Output: landmarks-v5.json (v4 rows unchanged, then new rows with index 98..).

Usage: /root/isaacpy.sh tools/landmarks_v5.py <physical-states.jsonl> <route.npz> <out.json> [--max-new 60] [--need 8]
"""
import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oa.camera import NavCamera  # noqa: E402
from oa.geom import quat_to_R  # noqa: E402

O2 = Path("/root/o2")


def corner_candidates(scene, min_angle_deg=60.0, dedup=0.02):
    pos = scene["positions"].reshape(-1, 3, 3)
    inst = np.asarray(scene["instance_ids"])
    keep_inst = {i for i, r in enumerate(scene["instances"]) if not r["prim"].startswith("/World/Inspector/")}
    tri_ok = np.isin(inst, list(keep_inst))
    P = pos[tri_ok]; I = inst[tri_ok]
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    ln = np.linalg.norm(n, axis=1); ok = ln > 1e-10
    P, I, n = P[ok], I[ok], n[ok] / ln[ok, None]
    verts = P.reshape(-1, 3); vinst = np.repeat(I, 3); vn = np.repeat(n, 3, axis=0)
    key = np.round(verts / dedup).astype(np.int64)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    # min dot between incident normals per unique vertex: use extreme normals per vertex
    order = np.argsort(inv)
    inv_s, vn_s = inv[order], vn[order]
    bounds = np.flatnonzero(np.diff(inv_s)) + 1
    groups = np.split(np.arange(len(inv_s)), bounds)
    cos_thr = np.cos(np.radians(min_angle_deg))
    cand, cand_inst = [], []
    first = np.zeros(len(uniq), dtype=np.int64); first[inv[order][np.r_[0, bounds]]] = order[np.r_[0, bounds]]
    for g in groups:
        normals = vn_s[g]
        if len(normals) < 2:
            continue
        sub = normals[:: max(1, len(normals) // 16)]
        if (sub @ sub.T).min() < cos_thr:
            v = order[g[0]]
            cand.append(verts[v]); cand_inst.append(int(vinst[v]))
    return np.array(cand), np.array(cand_inst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("states"); ap.add_argument("route_npz"); ap.add_argument("out")
    ap.add_argument("--max-new", type=int, default=60); ap.add_argument("--need", type=int, default=8)
    ap.add_argument("--every", type=float, default=5.0); ap.add_argument("--headlight", type=float, default=1.5e6)
    a = ap.parse_args()
    states, out = Path(a.states).resolve(), Path(a.out).resolve()
    sys.path.insert(0, str(O2 / "native-raster-deps")); sys.path.insert(0, str(O2))
    from render.cached_raster import CachedRaster, rotation
    from render.sensor_service import MOUNT_CENTER, R_BODY_CAMERA
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from make_headlight_renderer import main as make_hl
    os.chdir(O2 / "scene")
    module = Path("/root/v3/runs_hl_module.py"); make_hl(O2 / "render/vendor/published_nvdiffrast_capture.py", module)
    spec = importlib.util.spec_from_file_location("nvdr_scene", module); m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m; spec.loader.exec_module(m)
    scene = m.extract(O2 / "scene/space_supported.usdc")
    cand, cinst = corner_candidates(scene)
    names = [scene["instances"][i]["prim"] for i in cinst]
    print("corner candidates:", len(cand), flush=True)
    r = CachedRaster(O2 / "scene/space_supported.usdc", module)
    r.renderer.headlight = {"intensity": [a.headlight] * 3}
    cam = NavCamera()
    v4 = json.loads((O2 / "pose/landmarks-v4.json").read_text())
    L4 = np.array([x["point_jwst_m"] for x in sorted(v4["landmarks"], key=lambda x: x["index"])])

    route = np.load(a.route_npz); blind_t = set(np.round(route["t"][route["good"] < 3]).astype(int).tolist())
    W, H, FX = 1232, 1028, cam.fx
    intr = {"width": W, "height": H, "fx": FX, "fy": FX, "cx": W / 2, "cy": H / 2}
    vis_c, vis_4, pose_t = [], [], []
    next_t = 0.0
    for line in open(states):
        b = json.loads(line)["body"]; t = b["t_s"]
        if t + 1e-6 < next_t:
            continue
        next_t = t + a.every
        if int(round(t)) not in blind_t:
            continue
        R = rotation(b["actual_quaternion_wxyz"])
        row = {"body_state": b, "camera_position_m": (np.asarray(b["actual_position_m"]) + R @ MOUNT_CENTER).tolist(),
               "camera_to_world_rotation": (R @ R_BODY_CAMERA).tolist(), "intrinsics": intr}
        _, res, _ = r.capture(row, W, H, physical_camera={"focal_length_mm": 16.0})
        dist = res["distance_to_camera"]
        Rb = quat_to_R([b["actual_quaternion_wxyz"][i] for i in (1, 2, 3, 0)]); p = np.asarray(b["actual_position_m"])
        def visible(Pts):
            P_C = ((Pts - p) @ Rb - cam.t_B) @ cam.R_B_C
            uv = cam.project(P_C)
            ok = np.isfinite(uv[:, 0]) & cam.in_image(np.nan_to_num(uv, nan=-1), 12)
            rng_ = np.linalg.norm(P_C, axis=1)
            vis = np.zeros(len(Pts), bool)
            for i in np.flatnonzero(ok):
                u, v = int(uv[i, 0]), int(uv[i, 1])
                patch = dist[max(0, v - 1):v + 2, max(0, u - 1):u + 2]
                vis[i] = np.min(np.abs(patch - rng_[i])) < 0.03 + 0.005 * rng_[i]
            return vis
        vis_c.append(visible(cand)); vis_4.append(visible(L4)); pose_t.append(t)
    vis_c, vis_4 = np.array(vis_c), np.array(vis_4)
    print(f"blind poses: {len(pose_t)}; v4 visible per pose: median {np.median(vis_4.sum(1)):.0f}", flush=True)
    count = vis_4.sum(1).astype(int)
    chosen = []
    for _ in range(a.max_new):
        deficit = count < a.need
        if not deficit.any():
            break
        gain = vis_c[deficit].sum(0).astype(float)
        for j in chosen:
            gain[j] = -1
        if chosen:
            dmin = np.min(np.linalg.norm(cand[:, None] - cand[chosen][None], axis=2), axis=1)
            gain[dmin < 0.5] = -1
        j = int(np.argmax(gain))
        if gain[j] <= 0:
            break
        chosen.append(j); count += vis_c[:, j]
    print(f"chose {len(chosen)} new landmarks; poses with >= {a.need} visible: before {np.mean(vis_4.sum(1) >= a.need):.3f}, "
          f"after {np.mean(count >= a.need):.3f}; median visible after {np.median(count):.0f}", flush=True)
    rows = sorted(v4["landmarks"], key=lambda x: x["index"])
    for k, j in enumerate(chosen):
        rows.append({"id": f"dark_{k:02d}", "index": 98 + k, "primitive": names[j], "point_jwst_m": cand[j].tolist(),
                     "selection_rule": "corner (incident normals > 60 deg) chosen by greedy cover of blind-span poses (oa-v3 tools/landmarks_v5.py)"})
    v5 = dict(v4); v5["landmarks"] = rows; v5["revision"] = "v5"; v5["status"] = "oa-v3 extension for camera-light navigation"
    out.write_text(json.dumps(v5, indent=1))
    print("wrote", out, len(rows), "landmarks; new by primitive:",
          sorted({names[j].split('/')[2] if names[j].count('/') > 2 else names[j] for j in chosen}))


if __name__ == "__main__":
    main()
