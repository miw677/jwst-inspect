"""Whole-trajectory safety scoring (plan T8): clearance from the inspector to the JWST mesh, after the flight.

The flight logs clearance to a bounding sphere (oa/plant.py: |p - C| - TARGET_RADIUS - PROBE_RADIUS), which is
conservative. This tool measures the real distance between the two bodies from the logged truth trajectory:

  build:  geometry from the physical scene (/root/o2/assets/mission_scene_flat.usdc). Telescope = every /World/*
          subtree except /World/Inspector; inspector = /World/Inspector meshes in its own frame (the frame the
          plant's p/q pose; the renderer writes translate + orient there). Both surfaces are sampled
          area-weighted (plus all vertices) and thinned to one sample per --spacing grid cell (default 2 cm).
  score:  per run, the logged 1 Hz trajectory is interpolated to the 0.1 s physics step (position linear,
          attitude nlerp; speeds are <= 0.1 m/s, so a 1 s chord is within millimetres of the path). For every
          step: centre-to-mesh distance minus PROBE_RADIUS (sphere probe vs real telescope). Then the
          inspector's real shape at its logged attitude, at the steps in ascending order of that bound until the
          bound exceeds the best shape distance (exact pruning: the shape is inside the probe sphere).

Sampling makes distances overestimates by at most about the sample gap (reported as resolution_m). Rigid
inspector at its authored pose (floodlight arms not articulated).

Usage (Isaac Sim python for build, any python with scipy for score):
  /root/isaacpy.sh tools/mesh_clearance.py build /root/o2 /root/v3/data/mesh_clearance_geom.npz
  python3 tools/mesh_clearance.py score /root/v3/data/mesh_clearance_geom.npz /root/runs/pt-dev005-cf ...
Writes <run>/mesh_clearance.json and prints one line per run.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oa.plant import PROBE_RADIUS, TARGET_CENTER, TARGET_RADIUS, rotation  # noqa: E402


def sample_mesh(tris, spacing, rng):
    """Area-weighted surface samples of triangles (n,3,3), at least one per triangle, plus vertices."""
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    area = .5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    k = np.maximum(1, np.ceil(area / spacing ** 2)).astype(int)
    idx = np.repeat(np.arange(len(tris)), k)
    u, v = rng.random(len(idx)), rng.random(len(idx))
    f = u + v > 1; u[f], v[f] = 1 - u[f], 1 - v[f]
    pts = a[idx] + u[:, None] * (b - a)[idx] + v[:, None] * (c - a)[idx]
    pts, idx = np.vstack([pts, tris.reshape(-1, 3)]), np.concatenate([idx, np.repeat(np.arange(len(tris)), 3)])
    _, keep = np.unique(np.floor(pts / spacing).astype(np.int64), axis=0, return_index=True)   # one per grid cell
    return pts[keep], idx[keep], area.sum()


def build(o2, out, spacing):
    from pxr import Usd, UsdGeom
    st = Usd.Stage.Open(str(Path(o2) / 'assets/mission_scene_flat.usdc'))
    cache = UsdGeom.XformCache()
    root_inv = np.linalg.inv(np.array(cache.GetLocalToWorldTransform(st.GetPrimAtPath('/World/Inspector'))))
    groups = {'tel': [], 'insp': []}; names = []; hidden = []
    for prim in st.Traverse():
        if not prim.IsA(UsdGeom.Mesh): continue
        if UsdGeom.Imageable(prim).ComputeVisibility() != UsdGeom.Tokens.inherited:
            hidden.append(str(prim.GetPath())); continue
        m = UsdGeom.Mesh(prim); pts = m.GetPointsAttr().Get(); cnt = m.GetFaceVertexCountsAttr().Get()
        ind = m.GetFaceVertexIndicesAttr().Get()
        if not pts or not cnt: continue
        path = str(prim.GetPath()); insp = path.startswith('/World/Inspector')
        M = np.array(cache.GetLocalToWorldTransform(prim))
        if insp: M = M @ root_inv
        P = (np.c_[np.asarray(pts, float), np.ones(len(pts))] @ M)[:, :3]
        ind = np.asarray(ind); tri, o = [], 0
        for n in cnt:                                  # fan triangulation
            tri += [(ind[o], ind[o + j], ind[o + j + 1]) for j in range(1, n - 1)]; o += n
        group = path.split('/')[2]
        if not insp and group not in names: names.append(group)
        groups['insp' if insp else 'tel'].append((P[np.asarray(tri)], -1 if insp else names.index(group)))
    rng = np.random.default_rng(0)
    T = np.concatenate([t for t, _ in groups['tel']]); lab = np.concatenate([np.full(len(t), g) for t, g in groups['tel']])
    tel, ti, tel_area = sample_mesh(T, spacing, rng)
    I = np.concatenate([t for t, _ in groups['insp']])
    insp, _, insp_area = sample_mesh(I, spacing, rng)
    r_tel = np.linalg.norm(T.reshape(-1, 3) - TARGET_CENTER, axis=1)
    r_insp = np.linalg.norm(insp, axis=1)
    info = dict(spacing_m=spacing, telescope_triangles=len(T), telescope_samples=len(tel), telescope_area_m2=round(float(tel_area), 1),
                inspector_triangles=len(I), inspector_samples=len(insp), inspector_area_m2=round(float(insp_area), 1),
                telescope_max_radius_m=round(float(r_tel.max()), 4), target_radius_m=TARGET_RADIUS,
                telescope_vertices_outside_sphere=int((r_tel > TARGET_RADIUS).sum()),
                inspector_max_radius_m=round(float(r_insp.max()), 4), probe_radius_m=PROBE_RADIUS, groups=names,
                hidden_meshes_skipped=len(hidden), hidden_examples=hidden[:5])
    np.savez_compressed(out, tel=tel.astype(np.float32), tel_label=lab[ti].astype(np.int16), insp=insp.astype(np.float32),
                        info=json.dumps(info))
    print(json.dumps(info, indent=1))


def interp(T, dt=.1):
    t = np.array([r['t'] for r in T]); p = np.array([r['p'] for r in T]); q = np.array([r['q'] for r in T])
    for i in range(1, len(q)):                         # same hemisphere before interpolating
        if q[i] @ q[i - 1] < 0: q[i] = -q[i]
    ts = np.arange(t[0], t[-1] + 1e-9, dt)
    ps = np.stack([np.interp(ts, t, p[:, k]) for k in range(3)], 1)
    qs = np.stack([np.interp(ts, t, q[:, k]) for k in range(4)], 1); qs /= np.linalg.norm(qs, axis=1, keepdims=True)
    return ts, ps, qs


def score(geom, runs, workers=8):
    from scipy.spatial import cKDTree
    g = np.load(geom); info = json.loads(str(g['info'])); names = info['groups']
    tree = cKDTree(g['tel'].astype(float)); insp = g['insp'].astype(float); lab = g['tel_label']
    res = 2 * info['spacing_m']         # bound on the overestimate: sample gap + grid thinning, both surfaces
    for d in map(Path, runs):
        T = [json.loads(l) for l in open(d / 'trajectory.jsonl')]
        ts, ps, qs = interp(T)
        dc, _ = tree.query(ps, workers=workers)
        sphere = dc - PROBE_RADIUS
        best, bi, bj, n_shape = np.inf, None, None, 0
        for i in np.argsort(sphere):
            if sphere[i] >= best: break
            w = insp @ rotation(qs[i]).T + ps[i]
            dd, jj = tree.query(w, workers=workers, distance_upper_bound=best); k = int(np.argmin(dd)); n_shape += 1
            if dd[k] < best: best, bi, bj = float(dd[k]), int(i), int(jj[k])
        logged = min(r['clear'] for r in T)
        out = dict(run=d.name, steps=len(ts), dt_s=.1, resolution_m=round(res, 3),
                   min_bounding_sphere_clearance_m=round(float(logged), 3),
                   min_probe_sphere_to_mesh_m=round(float(sphere.min()), 3), t_probe_sphere_min=round(float(ts[np.argmin(sphere)]), 1),
                   min_shape_to_mesh_m=round(best, 3), t_shape_min=round(float(ts[bi]), 1),
                   component_at_min=names[int(lab[bj])], shape_steps_checked=n_shape,
                   violation_2m=bool(best < 2.0))
        (d / 'mesh_clearance.json').write_text(json.dumps(out, indent=1))
        print(json.dumps(out))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build'); b.add_argument('o2'); b.add_argument('out'); b.add_argument('--spacing', type=float, default=.02)
    s = sub.add_parser('score'); s.add_argument('geom'); s.add_argument('runs', nargs='+')
    s.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    build(a.o2, a.out, a.spacing) if a.cmd == 'build' else score(a.geom, a.runs, a.workers)
