"""Matched-pair comparison of Stage 3 missions: same start and cue file, chooser differs.

  python tools/pairs.py <missions_dir> <out.json> [--a s3-s1] [--b s3-ppo]

Pairs <a>-<start> with <b>-<start>. Only pairs where both missions reached the revisit phase count (a coverage
failure says nothing about the chooser). Per pair: confirmed damage sites, decoys visited, revisit delta-v. Learned
benefit (alignment l.1908): relative gain sum(b) / sum(a) - 1 with a paired bootstrap 95 % CI over pairs.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def load(d):
    s = json.loads((d / 'score.json').read_text()); r = s.get('revisit') or {}
    res = r.get('results', [])
    return dict(started=bool(res), confirmed=sum(x['outcome'] == 'confirmed' for x in res),
                decoys=sum(x['outcome'] == 'cleared_healthy' for x in res),
                dropped=sum(x['outcome'] == 'dropped_backoff' for x in res),
                dv=s.get('delta_v_mps', {}).get('revisit', 0.0), stop=s['stop_reason'])


ap = argparse.ArgumentParser(); ap.add_argument('missions'); ap.add_argument('out')
ap.add_argument('--a', default='s3-s1'); ap.add_argument('--b', default='s3-ppo'); ap.add_argument('--boot', type=int, default=10000)
a = ap.parse_args()
root = Path(a.missions); pairs = []
for da in sorted(root.glob(f'{a.a}-*/score.json')):
    start = da.parent.name[len(a.a) + 1:]; db = root / f'{a.b}-{start}'
    if not (db / 'score.json').exists():
        continue
    A, B = load(da.parent), load(db)
    pairs.append(dict(start=start, a=A, b=B, used=A['started'] and B['started']))
used = [p for p in pairs if p['used']]
ca = np.array([p['a']['confirmed'] for p in used], float); cb = np.array([p['b']['confirmed'] for p in used], float)
out = dict(a=a.a, b=a.b, pairs=pairs, n_used=len(used))
if used:
    rng = np.random.default_rng(0); idx = rng.integers(0, len(used), (a.boot, len(used)))
    g = cb[idx].sum(1) / np.maximum(ca[idx].sum(1), 1e-9) - 1
    out.update(confirmed_a=float(ca.mean()), confirmed_b=float(cb.mean()), gain=float(cb.sum() / ca.sum() - 1),
               gain_ci95=[float(np.percentile(g, 2.5)), float(np.percentile(g, 97.5))],
               wins_ties_losses=[int((cb > ca).sum()), int((cb == ca).sum()), int((cb < ca).sum())])
Path(a.out).write_text(json.dumps(out, indent=1))
for p in pairs:
    print(f"{p['start']:9s} {a.a} {p['a']['confirmed']:2d} ({p['a']['decoys']} decoys)  {a.b} {p['b']['confirmed']:2d} ({p['b']['decoys']} decoys)"
          + ('' if p['used'] else '  [not used: no revisit phase]'))
if used:
    print(f"n={len(used)}  mean {out['confirmed_a']:.2f} vs {out['confirmed_b']:.2f}  gain {out['gain']:+.1%}  "
          f"CI95 [{out['gain_ci95'][0]:+.1%}, {out['gain_ci95'][1]:+.1%}]  W/T/L {out['wins_ties_losses']}")
