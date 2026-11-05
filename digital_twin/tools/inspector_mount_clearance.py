#!/usr/bin/env python3
"""G1-08 mount clearance of the published inspector: no declared sensor mount is enclosed by the vehicle's geometry, judged by rays over the full sphere because the exterior meshes are open shells, its boresight is clear of the vehicle, and the fraction of its field of view the vehicle blocks is measured, with NVIDIA Warp mesh queries on the composed stage inside a GPU allocation."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "src"))

import warp as wp  # noqa: E402
from pxr import Usd, UsdGeom  # noqa: E402


def knob(name: str, default: str) -> str:
    """Read one environment knob with a documented default."""
    return os.environ.get(name, default)


MODE = knob("DT_RUN_MODE", "full")  # full is the run of record; test samples a sparser field-of-view grid
INSPECTOR = Path(knob("DT_INSPECTOR_PACKAGE", "/data/shared/assets/digital_twin/inspector_microsat/versions/v2"))  # published inspector version
SPEC = PACKAGE / knob("DT_INSPECTOR_SPEC", "interface/v2/inspector_spec_v1_1.yaml")  # measurement specification naming the thermal mount
FOV_GRID = int(knob("DT_MOUNT_FOV_GRID", "65" if MODE == "full" else "9"))  # rays per field-of-view axis, an odd count so the boresight is one of them
MAX_RAY_M = float(knob("DT_MOUNT_MAX_RAY_M", "100.0"))  # ray length beyond which the vehicle cannot be hit
WINDING_INSIDE = float(knob("DT_MOUNT_WINDING_INSIDE", "0.5"))  # generalized winding number above which Warp reports a point inside (negative sign)
SPHERE_RAYS = int(knob("DT_MOUNT_SPHERE_RAYS", "16384" if MODE == "full" else "1024"))  # Fibonacci directions of the enclosure test
NEAR_HIT_M = float(knob("DT_MOUNT_NEAR_HIT_M", "0.05"))  # a field-of-view ray hitting the vehicle closer than this is the mount's own housing
GATE_FOV_BLOCKED_MAX = float(knob("DT_MOUNT_FOV_BLOCKED_MAX", "0.05"))  # largest field-of-view fraction the vehicle may block for a mount to pass
OUT = Path(knob("DT_MOUNT_OUT", str(Path(knob("DT_ATTEMPT_ROOT", ".")) / "outputs")))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def process_vram_mib() -> float | None:
    """VRAM this process holds on the device, read from nvidia-smi, or None when the driver hides it."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    for line in out.splitlines():
        pid, _, used = line.partition(",")
        if pid.strip() == str(os.getpid()):
            return float(used)
    return None


def stage_triangles(stage: Usd.Stage) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Every mesh of the stage as world-space float32 points and triangle indices, with the prim of each triangle."""
    points, indices, owners, offset = [], [], [], 0
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        mesh = UsdGeom.Mesh(prim)
        local = np.asarray(mesh.GetPointsAttr().Get() or [], dtype=np.float64)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get() or [], dtype=np.int64)
        verts = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], dtype=np.int64)
        if not len(local) or not len(counts):
            continue
        matrix = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=np.float64)
        world = np.c_[local, np.ones(len(local))] @ matrix
        tris, start = [], 0
        for count in counts:
            face = verts[start:start + count]
            tris += [(face[0], face[k], face[k + 1]) for k in range(1, count - 1)]
            start += count
        points.append(world[:, :3])
        indices.append(np.asarray(tris, dtype=np.int64) + offset)
        owners += [str(prim.GetPath())] * len(tris)
        offset += len(local)
    return np.concatenate(points).astype(np.float32), np.concatenate(indices).astype(np.int32).ravel(), owners


@wp.kernel
def winding(mesh: wp.uint64, query: wp.array(dtype=wp.vec3), threshold: float, out_w: wp.array(dtype=float), out_d: wp.array(dtype=float), out_f: wp.array(dtype=int)):
    tid = wp.tid()
    q = wp.mesh_query_point_sign_winding_number(mesh, query[tid], 1.0e6, 2.0, threshold)
    out_w[tid] = q.sign
    out_d[tid] = wp.length(wp.mesh_eval_position(mesh, q.face, q.u, q.v) - query[tid])
    out_f[tid] = q.face


@wp.kernel
def cast(mesh: wp.uint64, origin: wp.array(dtype=wp.vec3), direction: wp.array(dtype=wp.vec3), max_t: float, out_t: wp.array(dtype=float), out_face: wp.array(dtype=int)):
    tid = wp.tid()
    hit = wp.mesh_query_ray(mesh, origin[tid], direction[tid], max_t)
    if hit.result:
        out_t[tid] = hit.t
        out_face[tid] = hit.face
    else:
        out_t[tid] = -1.0
        out_face[tid] = -1


def mounts(inspector_spec: dict, measurement_spec: dict) -> list[dict]:
    """Every declared sensor mount: the published camera mounts and the specification's thermal mount."""
    found = [{**mount, "sensor": "camera"} for mount in inspector_spec["camera"]["mounts"]]
    thermal = (measurement_spec.get("mounts") or {}).get("thermal_camera", {}).get("value")
    if isinstance(thermal, dict):
        found.append({**thermal, "sensor": "thermal_camera"})
    return found


def sphere_rays(count: int) -> np.ndarray:
    """Unit directions on a Fibonacci sphere."""
    k = np.arange(count) + 0.5
    z = 1 - 2 * k / count
    phi = math.pi * (3 - math.sqrt(5)) * k
    r = np.sqrt(1 - z * z)
    return np.c_[r * np.cos(phi), r * np.sin(phi), z]


def cast_rays(mesh: wp.Mesh, origin: np.ndarray, rays: np.ndarray, max_t: float, device) -> tuple[np.ndarray, np.ndarray]:
    """First-hit distance (negative when the ray escapes) and face of every ray from one origin."""
    n = len(rays)
    t_out, f_out = wp.zeros(n, dtype=float, device=device), wp.zeros(n, dtype=int, device=device)
    wp.launch(cast, dim=n, inputs=[mesh.id, wp.array(np.repeat(origin[None, :], n, 0), dtype=wp.vec3, device=device), wp.array(rays.astype(np.float32), dtype=wp.vec3, device=device), max_t, t_out, f_out], device=device)
    return t_out.numpy(), f_out.numpy()


def field_rays(mount: dict, hfov: float, vfov: float, grid: int) -> np.ndarray:
    """Unit ray directions in body axes over a grid spanning the field of view, the boresight at its centre."""
    axis, up = np.asarray(mount["optical_axis_body"], float), np.asarray(mount["up_body"], float)
    right = np.cross(axis, up)
    tx, ty = np.meshgrid(np.linspace(-math.tan(hfov / 2), math.tan(hfov / 2), grid), np.linspace(-math.tan(vfov / 2), math.tan(vfov / 2), grid))
    rays = axis[None, :] + tx.reshape(-1, 1) * right[None, :] + ty.reshape(-1, 1) * up[None, :]
    return rays / np.linalg.norm(rays, axis=1, keepdims=True)


def main() -> int:
    started = time.perf_counter()
    wp.init()
    device = wp.get_preferred_device()
    usd = INSPECTOR / "inspector_microsat_v2.usd"
    inspector_spec = yaml.safe_load((INSPECTOR / "inspector_spec.yaml").read_text(encoding="utf-8"))
    measurement_spec = yaml.safe_load(SPEC.read_text(encoding="utf-8"))
    print(f"[MOUNT start] device={device} name={wp.get_device(device).name} usd={usd} sha256={sha256(usd)[:16]} spec={SPEC.name} mode={MODE} fov_grid={FOV_GRID}", flush=True)
    stage = Usd.Stage.Open(str(usd))
    meters = UsdGeom.GetStageMetersPerUnit(stage)
    points, indices, owners = stage_triangles(stage)
    print(f"[MOUNT mesh] triangles={len(owners)} points={len(points)} meters_per_unit={meters} prims={len(set(owners))}", flush=True)
    mesh = wp.Mesh(points=wp.array(points, dtype=wp.vec3, device=device), indices=wp.array(indices, dtype=int, device=device), support_winding_number=True)
    hfov, vfov = float(inspector_spec["camera"]["horizontal_fov_rad"]), float(inspector_spec["camera"]["vertical_fov_rad"])
    rows, gates = [], []
    for mount in mounts(inspector_spec, measurement_spec):
        origin = np.asarray(mount["position_body_m"], np.float32) / meters
        query = wp.array([origin], dtype=wp.vec3, device=device)
        w_out, d_out, nf_out = wp.zeros(1, dtype=float, device=device), wp.zeros(1, dtype=float, device=device), wp.zeros(1, dtype=int, device=device)
        wp.launch(winding, dim=1, inputs=[mesh.id, query, WINDING_INSIDE, w_out, d_out, nf_out], device=device)
        sign, distance, nearest_face = float(w_out.numpy()[0]), float(d_out.numpy()[0]) * meters, int(nf_out.numpy()[0])
        st, _ = cast_rays(mesh, origin, sphere_rays(SPHERE_RAYS), MAX_RAY_M / meters, device)
        escape = float((st < 0).mean())
        rays = field_rays(mount, hfov, vfov, FOV_GRID)
        n = len(rays)
        t, faces = cast_rays(mesh, origin, rays, MAX_RAY_M / meters, device)
        t = t * meters
        hit = t >= 0
        centre = n // 2
        near = hit & (t < NEAR_HIT_M)
        blocked_by = sorted({owners[f] for f in faces[hit]})
        row = {
            "sensor": mount["sensor"], "mount": mount["name"], "source_prim": mount.get("source_prim", ""),
            "position_body_m": list(map(float, mount["position_body_m"])), "enclosed": escape == 0.0, "sphere_rays": SPHERE_RAYS, "sphere_escape_fraction": escape, "winding_sign_open_shell": sign,
            "nearest_surface_m": distance, "nearest_surface_prim": owners[nearest_face] if 0 <= nearest_face < len(owners) else "", "boresight_hit_m": float(t[centre]) if hit[centre] else None,
            "fov_rays": int(n), "fov_blocked_fraction": float(hit.mean()), "fov_near_fraction": float(near.mean()),
            "fov_min_hit_m": float(t[hit].min()) if hit.any() else None, "blocking_prims": blocked_by[:40],
        }
        row["passed"] = (not row["enclosed"]) and row["boresight_hit_m"] is None and row["fov_blocked_fraction"] <= GATE_FOV_BLOCKED_MAX
        rows.append(row)
        print(f"[MOUNT {mount['sensor']}] mount={mount['name']} enclosed={row['enclosed']} escape={escape:.4f} winding={sign:+.0f} nearest_surface_m={distance:.4f} nearest_prim={row['nearest_surface_prim']} boresight_hit_m={row['boresight_hit_m']} fov_blocked={row['fov_blocked_fraction']:.4f} near={row['fov_near_fraction']:.4f} min_hit_m={row['fov_min_hit_m']} blockers={len(blocked_by)} passed={row['passed']}", flush=True)
    gates.append({"id": "MC-01", "criterion": "no declared sensor mount is enclosed by the vehicle: some direction over the full sphere escapes", "passed": all(not r["enclosed"] for r in rows), "measured": ";".join(f"{r['mount']} escape {r['sphere_escape_fraction']:.4f} of {r['sphere_rays']}, nearest {r['nearest_surface_m']:.4f} m ({r['nearest_surface_prim'].rsplit('/', 1)[-1]})" for r in rows)})
    gates.append({"id": "MC-02", "criterion": "every boresight is clear of the vehicle", "passed": all(r["boresight_hit_m"] is None for r in rows), "measured": ";".join(f"{r['mount']} {r['boresight_hit_m']}" for r in rows)})
    gates.append({"id": "MC-03", "criterion": f"the vehicle blocks at most {GATE_FOV_BLOCKED_MAX} of any mount's field of view", "passed": all(r["fov_blocked_fraction"] <= GATE_FOV_BLOCKED_MAX for r in rows), "measured": ";".join(f"{r['mount']} {r['fov_blocked_fraction']:.4f}" for r in rows)})
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "mount_clearance.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[k for k in rows[0] if k != "blocking_prims"] + ["blocking_prims"])
        writer.writeheader()
        writer.writerows({**r, "blocking_prims": "|".join(r["blocking_prims"])} for r in rows)
    summary = {
        "schema": "inspector-mount-clearance-v1", "inspector_usd": str(usd), "inspector_usd_sha256": sha256(usd), "inspector_spec_sha256": sha256(INSPECTOR / "inspector_spec.yaml"),
        "measurement_spec": str(SPEC.relative_to(PACKAGE)), "measurement_spec_sha256": sha256(SPEC), "device": wp.get_device(device).name, "warp": wp.config.version,
        "triangles": len(owners), "knobs": {"fov_grid": FOV_GRID, "sphere_rays": SPHERE_RAYS, "max_ray_m": MAX_RAY_M, "winding_inside": WINDING_INSIDE, "near_hit_m": NEAR_HIT_M, "fov_blocked_max": GATE_FOV_BLOCKED_MAX, "mode": MODE},
        "mounts": rows, "gates": gates, "green": all(g["passed"] for g in gates), "slurm_job": os.environ.get("SLURM_JOB_ID", ""), "process_vram_mib": process_vram_mib(), "elapsed_s": round(time.perf_counter() - started, 2),
    }
    (OUT / "mount_clearance.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for gate in gates:
        print(f"[MOUNT gate] {gate['id']} {'PASS' if gate['passed'] else 'FAIL'} {gate['measured']}", flush=True)
    print(f"[MOUNT done] green={summary['green']} mounts={len(rows)} process_vram_mib={summary['process_vram_mib']} out={OUT / 'mount_clearance.json'} elapsed_s={summary['elapsed_s']}", flush=True)
    return 0 if summary["green"] else 1


if __name__ == "__main__":
    sys.exit(main())
