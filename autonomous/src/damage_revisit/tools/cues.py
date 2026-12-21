"""Candidate file with cue scores for one flown Stage 3 mission (same cue model as tools/train_revisit.py).

  python tools/cues.py <targets.json> <decoys.json> <out.json> --seed 0 --auc 0.8 [--split test]

15 damage targets + 15 decoys (test decoys by default), each with its revisit pose and a cue score. Health and
family stay in the file for the scorer; the chooser reads only goal and cue.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np

TEAR_CUE = 0.97

ap = argparse.ArgumentParser(); ap.add_argument('targets'); ap.add_argument('decoys'); ap.add_argument('out')
ap.add_argument('--seed', type=int, default=0); ap.add_argument('--auc', type=float, default=.8); ap.add_argument('--split', default='test')
a = ap.parse_args()
rng = np.random.default_rng(a.seed)
T = json.loads(Path(a.targets).read_text()); D = json.loads(Path(a.decoys).read_text())
cut = int(.7 * len(D)); pool = D[:cut] if a.split == 'train' else D[cut:]
pick = [pool[i] for i in rng.choice(len(pool), min(15, len(pool)), replace=False)]
mu = math.sqrt(2) * NormalDist().inv_cdf(a.auc)
rows = []
for c, damaged in [(t, True) for t in T] + [(d, False) for d in pick]:
    z = rng.normal() + (mu if damaged else 0.0)
    cue = TEAR_CUE if c['family'] == 'membrane_or_panel_tear' else 1 / (1 + math.exp(-(mu * z - mu * mu / 2)))
    rows.append(dict(key=c['key'], goal=c['goal'], aim=c['aim'], cue=round(cue, 4), family=c['family'], damaged=damaged))
Path(a.out).write_text(json.dumps(rows, indent=1))
print(len(rows), 'candidates, auc', a.auc, 'seed', a.seed)
