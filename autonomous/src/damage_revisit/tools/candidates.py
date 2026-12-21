"""Revisit candidates for the Stage 3 environment: damage targets + healthy decoys, and leg lengths between them.

  python tools/candidates.py decoys <tris.npz> <targets.json> <out decoys.json> [--n 40]
  python tools/candidates.py legs <targets.json> <decoys.json> <starts.json> <out legs.npz>

decoys: healthy surface points on the same host components as the damage (mirror segments, sunshield layers 1-2),
area-weighted, at least 1 m from every damage site; each gets a revisit pose by the same rules as a target
(range drawn from the targets' ranges, clear line of sight, incidence <= 60 deg, keep-out + guard, >= 1 m clearance preferred).
legs: shell-route path length (control.shell_route, the planner the vehicle flies) between every pair of
candidate poses, HOME and the start points (coverage end positions) -> the environment's travel model.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dmg import instruments as I  # noqa: E402
from dmg.observe import SAFE_RADIUS, TARGET_CENTER, look_at_quaternion, observe, rotation  # noqa: E402
from dmg.scene import Occluder  # noqa: E402

REGIONS = dict(mirror=lambda P: (P[:, 0] > .3) & (P[:, 0] < 1.6) & (np.abs(P[:, 1]) < 3.4) & (P[:, 2] > 2.5) & (P[:, 2] < 10.),
               sunshield=lambda P: (P[:, 2] > 1.2) & (P[:, 2] < 3.2) & (np.abs(P[:, 1]) < 6.5) & (P[:, 0] > -11) & (P[:, 0] < 8))


def cone_dirs(n, half_angle_deg, k, rng):
    a = np.radians(half_angle_deg)
    cz = rng.uniform(np.cos(a), 1, k - 1); ph = rng.uniform(0, 2 * np.pi, k - 1); sz = np.sqrt(1 - cz ** 2)
    t1 = np.cross(n, [0, 0, 1.]) if abs(n[2]) < .9 else np.cross(n, [1., 0, 0]); t1 /= np.linalg.norm(t1); t2 = np.cross(n, t1)
    return np.vstack([n, cz[:, None] * n + sz[:, None] * (np.cos(ph)[:, None] * t1 + np.sin(ph)[:, None] * t2)])


def decoys(tris_npz, targets_json, out, n=40, seed=51):
    T = np.load(tris_npz)['tris'].astype(float); occ = Occluder(T, device=os.environ.get('DMG_DEVICE', 'cuda')); rng = np.random.default_rng(seed)
    targets = json.loads(Path(targets_json).read_text()); sites = np.array([t['aim'] for t in targets])
    t_ranges = [t['range_m'] for t in targets]
    c = T.mean(1); area = .5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    out_rows = []
    for region, want in (('mirror', n // 2), ('sunshield', n - n // 2)):
        idx = np.flatnonzero(REGIONS[region](c) & (area > 1e-6)); p = area[idx] / area[idx].sum(); got = 0; tries = 0
        while got < want and tries < 50 * want:
            tries += 1; i = rng.choice(idx, p=p); a, b, cc = T[i]
            u, v = rng.random(2); u, v = (1 - u, 1 - v) if u + v > 1 else (u, v)
            P = a + u * (b - a) + v * (cc - a); N = np.cross(b - a, cc - a); N /= np.linalg.norm(N)
            if np.min(np.linalg.norm(sites - P, axis=1)) < 1.0:
                continue
            site = dict(key='x', family='film_perforation', p=P, n=N, size=3e-3)   # pose-finding stand-in only
            r_pref = rng.choice(t_ranges)       # decoy ranges follow the targets' so pose geometry does not reveal health
            best = None
            for sign in (1., -1.):
                for d in cone_dirs(sign * N, 60., 64, rng):
                    for r in (30., 25., 22., 18., 15.):
                        cam = P + r * d; q = look_at_quaternion(cam, P); body = cam - rotation(q) @ np.asarray(I.TELEPHOTO.mount_B)
                        clear = np.linalg.norm(body - TARGET_CENTER) - SAFE_RADIUS
                        if clear < .25:
                            continue
                        o = observe(body, q, [site], occ, instruments=(I.TELEPHOTO,))[I.TELEPHOTO.name]
                        if o['observable'][0]:
                            cand = (clear >= 1.0, -abs(r - r_pref), -o['incidence'][0])
                            if best is None or cand > best[0]:
                                best = (cand, body, r, float(o['incidence'][0]), float(clear))
            if best is None:
                continue
            got += 1
            out_rows.append(dict(key=f'D{len(out_rows):03d}', family='healthy', region=region, aim=P.tolist(), goal=best[1].tolist(),
                                 range_m=best[2], incidence_deg=best[3], clearance_m=best[4]))
            print(out_rows[-1]['key'], region, 'range', best[2], 'clear %.2f' % best[4], flush=True)
    np.random.default_rng(52).shuffle(out_rows)                      # mix regions so index splits are balanced
    for i, x in enumerate(out_rows):
        x['key'] = f'D{i:03d}'
    Path(out).write_text(json.dumps(out_rows, indent=1))


def legs(targets_json, decoys_json, starts_json, out):
    from oa import oldstack as S
    S.setup_paths()
    from control import shell_route
    from navigation.full_ppo_public_adapter_v1 import HOME
    shell_r = 14.444008827209473 + 1.7382200551027986 + 2.0
    center = TARGET_CENTER
    nodes = [t['goal'] for t in json.loads(Path(targets_json).read_text())] + [d['goal'] for d in json.loads(Path(decoys_json).read_text())] + [list(HOME)]
    starts = json.loads(Path(starts_json).read_text())
    pts = np.array(nodes + starts, float)

    def length(a, b):
        w = [np.asarray(x, float) for x in shell_route(tuple(a), tuple(b), tuple(center), shell_r)]
        path = [a] + w + [b]
        return float(sum(np.linalg.norm(np.subtract(path[i + 1], path[i])) for i in range(len(path) - 1)))
    D = np.zeros((len(pts), len(nodes)))
    for i in range(len(pts)):
        for j in range(len(nodes)):
            D[i, j] = 0.0 if i == j else length(pts[i], pts[j])
    np.savez(out, D=D, nodes=np.array(nodes), starts=np.array(starts), n_targets=len(json.loads(Path(targets_json).read_text())))
    print('legs', D.shape)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'decoys':
        decoys(sys.argv[2], sys.argv[3], sys.argv[4], n=int(sys.argv[6]) if len(sys.argv) > 6 else 40)
    elif cmd == 'legs':
        legs(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
