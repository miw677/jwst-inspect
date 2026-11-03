"""One row per oa.loop mission: outcome, science, safety, navigation error and speed.

Usage: python tools/mission_table.py /root/runs/truth-dev003 /root/runs/fast-dev003-05hz ...
"""
import json
import sys
from pathlib import Path

import numpy as np

print(f'{"run":>22} {"stop":>28} {"t_s":>5} {"dec":>3} {"capt":>4} {"pass":>4} {"tgt":>3} {"home":>5} {"minclr":>6} '
      f'{"err50":>5} {"err_max":>7} {"nominal":>7} {"wall/s":>6}')
for d in map(Path, sys.argv[1:]):
    if not (d / 'score.json').exists():
        print(f'{d.name:>22} (running or failed)'); continue
    r = json.loads((d / 'score.json').read_text()); s = r['score']
    T = [json.loads(l) for l in open(d / 'trajectory.jsonl')]
    if any('pos_err' in t for t in T):
        e = np.array([t['pos_err'] for t in T if t.get('pos_err') is not None])
    else:
        e = np.array([np.linalg.norm(np.subtract(t['est_p'], t['p'])) for t in T if t.get('est_p') is not None])
    m = r.get('mode_ticks') or {}
    nom = m.get('NOMINAL', 0) / max(1, sum(m.values())) if m else 1.0
    met = sum(c['targets_met'] for c in s['components'].values())
    stop = str(r['stop_reason']).replace('voluntary_estimated_HOME_return', 'HOME').replace('failsoft_', '')
    print(f'{d.name:>22} {stop[:28]:>28} {r["sim_t_s"]:5.0f} {r["decisions"]:3d} {s["captures"]:4d} '
          f'{s["captures_dwell_passed"]:4d} {met:>1d}/4 {s["home_error_m"]:5.2f} {s["min_clearance_m"]:6.2f} '
          f'{np.median(e):5.3f} {e.max():7.3f} {nom:7.3f} {r["wall_per_sim_s"]:6.3f}')
