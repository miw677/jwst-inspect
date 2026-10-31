"""Stage 2 detector data: telephoto patches at every fault-pack site from Group 1's paired damage-detection renders.

  python tools/patches.py <verdicts.csv> <pairs_dir> <out.npz> [--size 48] [--neg 24] [--jitter 3] [--seed 0]

Source: Group 1's damage_detection_v2 run of record (job 26085): for each site, range (site 21.6 m, survey 36-48 m),
lighting preset and condition, a damaged (d) and a healthy (h) path-traced frame from the inspector v3 150 mm
telephoto, the site's damage mask and Group 1's verdict (visible / below_resolution / unresolved) at the projected site
centre. Patches are cut from the linear HdrColor buffer around the projected centre (what a detector gets for a
known candidate site), and from healthy frames at random points on the structure (seams, glare, edges).

Rows: kind 'site_d' (damaged frame at the site), 'site_h' (healthy frame at the same pixel), 'bg_h' (healthy frame,
random structure point at least 3 patch widths from the site). The damaged frames are never used for random
negatives, since the combined scene can hold other damage in frame. Labels are the verdicts, never difference images.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('verdicts'); ap.add_argument('pairs'); ap.add_argument('out')
ap.add_argument('--size', type=int, default=48); ap.add_argument('--neg', type=int, default=24)
ap.add_argument('--jitter', type=int, default=3); ap.add_argument('--copies', type=int, default=4)
ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args()
rng = np.random.default_rng(a.seed); h = a.size // 2
rows = [r for r in csv.DictReader(open(a.verdicts)) if r['vehicle'] == 'v3']
X, meta = [], []


def cut(img, cy, cx):
    y0, x0 = int(round(cy)) - h, int(round(cx)) - h
    if y0 < 0 or x0 < 0 or y0 + a.size > img.shape[0] or x0 + a.size > img.shape[1]:
        return None
    return img[y0:y0 + a.size, x0:x0 + a.size, :3]


for i, r in enumerate(rows):
    d = Path(a.pairs) / r['pair']
    try:
        hd = np.load(d / f"{r['pair']}__d__HdrColor.npy", mmap_mode='r')
        hh = np.load(d / f"{r['pair']}__h__HdrColor.npy", mmap_mode='r')
        dist = np.load(d / f"{r['pair']}__h__distance_to_camera.npy", mmap_mode='r')
    except FileNotFoundError as e:
        print('missing', e); continue
    cx, cy = json.loads(r['projected_center_px'])
    base = dict(key=r['anomaly_key'], family=r['family_class'], distance=r['distance'], preset=r['preset'], condition=r['condition'],
                status=r['status'], observable=r['observable_positive'] == 'True', range_m=float(r['geometric_range_m']))
    for c in range(a.copies):            # pointing jitter: the candidate's pixel is known only to a few pixels
        jy, jx = (rng.integers(-a.jitter, a.jitter + 1, 2) if c else (0, 0))
        for kind, img in (('site_d', hd), ('site_h', hh)):
            p = cut(img, cy + jy, cx + jx)
            if p is not None:
                X.append(np.asarray(p, np.float16)); meta.append(dict(base, kind=kind, copy=c))
    rng_m = float(r['geometric_range_m'])
    ok = np.isfinite(dist) & (dist > 0) & (dist < 2.5 * rng_m)
    yy, xx = np.nonzero(ok[h:-h:4, h:-h:4]); yy = yy * 4 + h; xx = xx * 4 + h
    far = (yy - cy) ** 2 + (xx - cx) ** 2 > (3 * a.size) ** 2
    yy, xx = yy[far], xx[far]
    for j in rng.choice(len(yy), min(a.neg, len(yy)), replace=False) if len(yy) else []:
        p = cut(hh, yy[j], xx[j])
        if p is not None:
            X.append(np.asarray(p, np.float16)); meta.append(dict(base, kind='bg_h', copy=0, status='healthy', observable=False))
    if i % 20 == 0:
        print(i, len(rows), r['pair'], len(X), flush=True)

X = np.stack(X)
np.savez_compressed(a.out, X=X, meta=json.dumps(meta))
print('patches', X.shape, {k: sum(m['kind'] == k for m in meta) for k in ('site_d', 'site_h', 'bg_h')},
      'observable site_d', sum(m['kind'] == 'site_d' and m['observable'] for m in meta))
