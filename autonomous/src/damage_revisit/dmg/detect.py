"""Stage 2 cue at the end of coverage: how the inspection cameras saw each candidate, scored by the detector.

During coverage the telephoto and the wide LWIR look wherever the coverage policy points the vehicle. For every
revisit candidate (damage target or healthy decoy) this finds its closest look: in the telephoto frame, line of sight
clear, incidence <= 60 deg. The look's range picks the detector's range bin, 'site' (<= 30 m, the 21.6 m renders) or
'survey' (<= 50 m, the 36-48 m renders); farther or never in frame is 'unseen'. The cue is one draw from the
detector's out-of-fold scores (tools/detector.py cue_table.json) for that site and bin (a target) or for healthy
structure of the same host region and bin (a decoy); 'unseen' gives UNSEEN_CUE. A tear seen by the wide LWIR under
Group 1's leaf rule (<= 25 m) raises its cue to TEAR_LWIR_CUE.

Geometry uses the true pose (what the camera actually saw); only the cue reaches the chooser.
"""
import json
import zlib
from pathlib import Path

import numpy as np

from . import instruments as I
from .observe import R_B_C, rotation

SITE_MAX_M, SURVEY_MAX_M = 30.0, 50.0
UNSEEN_CUE = 0.5
TEAR_LWIR_CUE = 0.97
REGION = {'micrometeoroid_crater': 'mirror', 'film_perforation': 'sunshield', 'membrane_or_panel_tear': 'sunshield'}


def surface_normals(points, tris):
    """Unit normal of the triangle nearest each point (decoys carry no normal of their own)."""
    T = np.asarray(tris, float); c = T.mean(1); N = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    out = []
    for p in np.asarray(points, float):
        i = np.argsort(((c - p) ** 2).sum(1))[:64]
        a, b, cc = T[i, 0], T[i, 1], T[i, 2]             # nearest by point-triangle distance among the 64 nearest centroids
        d = [_pt_tri(p, a[k], b[k], cc[k]) for k in range(len(i))]
        n = N[i[int(np.argmin(d))]]; out.append(n / np.linalg.norm(n))
    return np.array(out)


def _pt_tri(p, a, b, c):
    n = np.cross(b - a, c - a); n /= np.linalg.norm(n) + 1e-12
    q = p - np.dot(p - a, n) * n
    inside = all(np.dot(np.cross(v1 - v0, q - v0), n) >= 0 for v0, v1 in ((a, b), (b, c), (c, a)))
    return abs(np.dot(p - a, n)) if inside else min(np.linalg.norm(p - x) for x in (a, b, c))


def candidates_geometry(cands, sites, tris):
    """Per candidate: key, point, normal, family (decoys 'healthy'), host region."""
    by_key = {s['key']: s for s in sites}
    dec = [c for c in cands if c['key'] not in by_key]
    dn = dict(zip([c['key'] for c in dec], surface_normals([c['aim'] for c in dec], tris))) if dec else {}
    out = []
    for c in cands:
        s = by_key.get(c['key'])
        out.append(dict(key=c['key'], p=np.asarray(s['p'] if s else c['aim'], float), n=s['n'] if s else dn[c['key']],
                        family=s['family'] if s else 'healthy', size=s['size'] if s else 0.0,
                        region=REGION[s['family']] if s else c.get('region', 'sunshield')))
    return out


def looks(poses, geo, occluder):
    """Closest telephoto look (m, inf if none) and wide-LWIR tear flag per candidate over coverage poses [(p, q)]."""
    P = np.array([g['p'] for g in geo]); Nn = np.array([g['n'] for g in geo])
    best = np.full(len(geo), np.inf); lwir = np.zeros(len(geo), bool)
    tear = np.array([g['family'] == 'membrane_or_panel_tear' for g in geo])
    for p_body, q in poses:
        R = rotation(q)
        for inst in (I.TELEPHOTO, I.LWIR_WIDE):
            o = np.asarray(p_body, float) + R @ np.asarray(inst.mount_B)
            v = P - o; r = np.linalg.norm(v, axis=1); d = v / r[:, None]
            inc = np.degrees(np.arccos(np.clip(np.abs((-d * Nn).sum(1)), 0, 1)))
            ok = I.in_frame(inst, ((R @ R_B_C).T @ d.T).T) & (inc <= I.MAX_INCIDENCE_DEG)
            ok &= (r < best) if inst is I.TELEPHOTO else (tear & ~lwir & (r <= I.TEAR_LWIR_MAX_RANGE_M))
            if inst is I.TELEPHOTO:
                ok &= r <= SURVEY_MAX_M
            idx = np.flatnonzero(ok)
            if not len(idx):
                continue
            clear = idx[~occluder.blocked(np.repeat(o[None], len(idx), 0), P[idx])]
            if inst is I.TELEPHOTO:
                best[clear] = r[clear]
            else:
                lwir[clear] = True
    return best, lwir


def range_bin(r):
    return 'site' if r <= SITE_MAX_M else 'survey' if r <= SURVEY_MAX_M else 'unseen'


def draw(table, geo, best, lwir, seed):
    """Cue per candidate: one draw from the detector's score pool for its bin (see module doc)."""
    rng = np.random.default_rng(seed); out = []
    for g, r, lw in zip(geo, best, lwir):
        b = range_bin(r)
        if b == 'unseen':
            cue = UNSEEN_CUE
        else:
            pool = table['site'].get(g['key'], {}).get(b) if g['family'] != 'healthy' else table['healthy'][g['region']][b]
            cue = float(rng.choice(pool)) if pool else UNSEEN_CUE
        if lw:
            cue = max(cue, TEAR_LWIR_CUE)
        out.append(dict(key=g['key'], bin=b, look_m=None if not np.isfinite(r) else round(float(r), 2), lwir=bool(lw), cue=round(cue, 4)))
    return out


def seed_for(start, cue_seed):
    return zlib.crc32(f'{start}:{cue_seed}'.encode())


def load_table(path):
    return json.loads(Path(path).read_text())
