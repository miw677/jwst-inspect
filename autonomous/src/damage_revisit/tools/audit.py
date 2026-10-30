"""Stage 1 audit (plan M1): what the inspector v3 instruments would resolve on flown Option A missions, and where a
targeted revisit could resolve each damage site.

  python tools/audit.py extract <scene.usd> <tris.npz>
  python tools/audit.py flights <damage_labels.csv> <tris.npz> <out.json> <run_dir>...
  python tools/audit.py revisit <damage_labels.csv> <tris.npz> <out.json>

flights: every 1 Hz trajectory row (true pose) and every science capture. Instruments are assumed aboard and
co-boresighted with the flown camera (v3 mounts all look along body +Y); the flights themselves are unchanged.
revisit: per site, poses at fixed ranges on a cone (default 60 deg, the incidence limit) about the surface normal, kept outside the keep-out sphere
(+ guard margin) with a clear line of sight; reports which ranges and how many directions resolve the site.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dmg import instruments as I  # noqa: E402
from dmg.observe import SAFE_RADIUS, TARGET_CENTER, look_at_quaternion, observe, rotation  # noqa: E402
from dmg.scene import Occluder, extract_triangles, load_sites  # noqa: E402

GUARD_M = 0.25           # flown clearance-guard margin beyond the keep-out sphere


def jl(p):
    return [json.loads(x) for x in open(p) if x.strip()]


def flights(labels, tris, out, runs):
    sites = load_sites(labels); occ = Occluder(np.load(tris)['tris'])
    keys = [s['key'] for s in sites]; res = {}
    for rd in map(Path, runs):
        traj = jl(rd / 'trajectory.jsonl'); caps = jl(rd / 'captures.jsonl') if (rd / 'captures.jsonl').exists() else []
        cap_t = {round(c['t']) for c in caps}
        per = {k: dict(min_range=1e9, seen={}, seen_at_capture={}) for k in keys}
        for row in traj:
            obs = observe(row['p'], row['q'], sites, occ)
            at_cap = round(row['t']) in cap_t
            for name, o in obs.items():
                for i, k in enumerate(keys):
                    per[k]['min_range'] = min(per[k]['min_range'], float(o['range'][i]))
                    if o['observable'][i]:
                        per[k]['seen'][name] = per[k]['seen'].get(name, 0) + 1
                        if at_cap:
                            per[k]['seen_at_capture'][name] = per[k]['seen_at_capture'].get(name, 0) + 1
        sc = json.loads((rd / 'score.json').read_text()) if (rd / 'score.json').exists() else {}
        res[rd.name] = dict(duration_s=traj[-1]['t'], captures=len(caps), outcome=sc.get('stop_reason') or sc.get('outcome'),
                            sites_seen_any=sorted(k for k in keys if per[k]['seen']),
                            sites_seen_at_capture=sorted(k for k in keys if per[k]['seen_at_capture']), per_site=per)
        print(rd.name, len(traj), 'rows', len(caps), 'captures | seen any', len(res[rd.name]['sites_seen_any']),
              '| at capture', len(res[rd.name]['sites_seen_at_capture']), flush=True)
    Path(out).write_text(json.dumps(dict(sites=[{k: v for k, v in s.items() if k not in ('p', 'n')} | dict(p=s['p'].tolist(), n=s['n'].tolist()) for s in sites],
                                         runs=res), indent=1))


def cone_dirs(n, half_angle_deg, k, rng):
    """k unit directions within half_angle of n (the normal itself first), uniform in solid angle."""
    a = np.radians(half_angle_deg)
    cz = rng.uniform(np.cos(a), 1, k - 1); ph = rng.uniform(0, 2 * np.pi, k - 1); sz = np.sqrt(1 - cz ** 2)
    t1 = np.cross(n, [0, 0, 1.]) if abs(n[2]) < .9 else np.cross(n, [1., 0, 0]); t1 /= np.linalg.norm(t1); t2 = np.cross(n, t1)
    d = cz[:, None] * n + sz[:, None] * (np.cos(ph)[:, None] * t1 + np.sin(ph)[:, None] * t2)
    return np.vstack([n, d])


def revisit(labels, tris, out, ranges=(30., 25., 22., 18., 15., 12.), k=256, cone_deg=60.):
    sites = load_sites(labels); occ = Occluder(np.load(tris)['tris']); rng = np.random.default_rng(50)
    tele = {I.TELEPHOTO.name, I.LWIR_ZOOM.name, I.LWIR_WIDE.name}; res = {}
    for i, s in enumerate(sites):
        rows = []
        for sign in (1., -1.):                                         # thin films can be seen from either face
            for d in cone_dirs(sign * s['n'], cone_deg, k, rng):
                for r in ranges:
                    cam = s['p'] + r * d
                    q = look_at_quaternion(cam, s['p'])
                    body = cam - rotation(q) @ np.asarray(I.TELEPHOTO.mount_B)
                    clear = np.linalg.norm(body - TARGET_CENTER) - SAFE_RADIUS
                    if clear < GUARD_M:
                        continue
                    o = observe(body, q, [s], occ, instruments=(I.TELEPHOTO, I.LWIR_ZOOM, I.LWIR_WIDE))
                    hit = [n for n in tele if o[n]['observable'][0]]
                    rows.append(dict(r=r, face=sign, clear=float(clear), ok=bool(hit), by=hit,
                                     inc=float(o[I.TELEPHOTO.name]['incidence'][0]), body=body.tolist(), q=q.tolist()))
        feas = [x for x in rows if x['ok']]
        best = max(feas, key=lambda x: (x['r'], -x['inc'])) if feas else None
        res[s['key']] = dict(family=s['family'], size_m=s['size'], location=s['location'],
                             rule_max_range_m=I.best_range(s['family'], s['size']),
                             ranges_ok={str(r): sum(1 for x in feas if x['r'] == r) for r in ranges},
                             ranges_tried={str(r): sum(1 for x in rows if x['r'] == r) for r in ranges},
                             revisitable=bool(feas), best=best, aim=s['p'].tolist(),
                             feasible=[{k: x[k] for k in ('r', 'clear', 'inc', 'body', 'by')} for x in feas])
        print(s['key'], s['family'][:12], f"size {s['size']*1e3:.2f} mm", 'revisitable' if feas else 'NOT revisitable',
              {r: res[s['key']]['ranges_ok'][str(r)] for r in ranges}, flush=True)
    Path(out).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'extract':
        t = extract_triangles(sys.argv[2], sys.argv[3]); print(len(t), 'triangles')
    elif cmd == 'flights':
        flights(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
    elif cmd == 'revisit':
        revisit(sys.argv[2], sys.argv[3], sys.argv[4], cone_deg=float(sys.argv[5]) if len(sys.argv) > 5 else 60.)
