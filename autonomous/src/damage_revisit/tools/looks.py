"""Coverage looks per revisit candidate over flown missions: the Stage 2 range bins the revisit environment samples.

  python tools/looks.py <damage_labels.csv> <tris.npz> <targets.json> <decoys.json> <out.json> <mission_dir>... [--device cpu]

For each mission, the 1 Hz true poses of trajectory.jsonl before the revisit phase (the coverage flight) give every
candidate's closest telephoto look and wide-LWIR tear flag, exactly as dmg.mission does at RETURN (dmg/detect.py).
Output: per candidate key, the list of (bin, lwir) over missions, plus the per-mission rows.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dmg import detect as D  # noqa: E402
from dmg.scene import Occluder, load_sites  # noqa: E402

ap = argparse.ArgumentParser()
for k in ('labels', 'tris', 'targets', 'decoys', 'out'):
    ap.add_argument(k)
ap.add_argument('missions', nargs='+'); ap.add_argument('--device', default='cuda')
a = ap.parse_args()
tris = np.load(a.tris)['tris']; occ = Occluder(tris, device=a.device)
cands = json.loads(Path(a.targets).read_text()) + json.loads(Path(a.decoys).read_text())
geo = D.candidates_geometry(cands, load_sites(a.labels), tris)
per_key = {g['key']: [] for g in geo}; rows = []
for m in a.missions:
    m = Path(m)
    if not (m / 'trajectory.jsonl').exists():
        continue
    ev = [json.loads(x) for x in open(m / 'events.jsonl') if x.strip()]
    t_rev = next((e['t'] for e in ev if e.get('event') == 'revisit_start'), np.inf)
    poses = []
    for x in open(m / 'trajectory.jsonl'):
        r = json.loads(x)
        if r['t'] < t_rev and r['tick'] % 10 == 0:
            poses.append((np.asarray(r['p'], float), np.asarray(r['q'], float)))
    best, lwir = D.looks(poses, geo, occ)
    row = dict(mission=m.name, poses=len(poses), t_revisit=None if not np.isfinite(t_rev) else t_rev,
               looks={g['key']: [D.range_bin(r), bool(l), None if not np.isfinite(r) else round(float(r), 2)] for g, r, l in zip(geo, best, lwir)})
    rows.append(row)
    for k, v in row['looks'].items():
        per_key[k].append(v[:2])
    tg = [g['key'] for g in geo if g['family'] != 'healthy']
    print(m.name, len(poses), 'targets site/survey/unseen',
          [sum(row['looks'][k][0] == b for k in tg) for b in ('site', 'survey', 'unseen')],
          'decoys', [sum(row['looks'][g['key']][0] == b for g in geo if g['family'] == 'healthy') for b in ('site', 'survey', 'unseen')], flush=True)
Path(a.out).write_text(json.dumps(dict(per_key=per_key, missions=rows), indent=0))
