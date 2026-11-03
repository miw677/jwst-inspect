"""Tabulate a limits sweep (tools/limits_sweep.sh): one row per injected-error run.

Usage: python tools/limits_table.py /root/runs/limits-dev000-*
"""
import json
import sys
from pathlib import Path

import numpy as np

print(f'{"run":>22} {"stop":>34} {"t_s":>6} {"dec":>4} {"capt":>4} {"dwell":>5} {"targets":>7} {"home_m":>6} '
      f'{"minclr":>6} {"err_med":>7} {"err_p95":>7} ok')
for d in sorted(map(Path, sys.argv[1:]), key=lambda p: p.name):
    if not (d / 'score.json').exists():
        print(f'{d.name:>22} (running or failed)'); continue
    r = json.loads((d / 'score.json').read_text()); s = r['score']
    T = [json.loads(l) for l in open(d / 'trajectory.jsonl')]
    e = np.array([np.linalg.norm(np.subtract(t['est_p'], t['p'])) for t in T if t.get('est_p') is not None])
    met = sum(c['targets_met'] for c in s['components'].values())
    print(f'{d.name:>22} {str(r["stop_reason"])[:34]:>34} {r["sim_t_s"]:6.0f} {r["decisions"]:4d} {s["captures"]:4d} '
          f'{s["captures_dwell_passed"]:5d} {met:>5d}/4 {s["home_error_m"]:6.2f} {s["min_clearance_m"]:6.2f} '
          f'{np.median(e):7.3f} {np.percentile(e, 95):7.3f} {"Y" if s["success"] else "n"}')
