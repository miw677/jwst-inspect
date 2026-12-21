"""Revisit target list (Stage 1 known targets) from the feasibility sweep: one safe pose per revisitable site.

  python tools/plan_targets.py out/revisit60.json out/targets.json [--margin 1.2]

Pose choice: among feasible poses (clear line of sight, outside keep-out + guard, rule passes), the longest range
whose footprint is >= margin x the rule threshold (resolution margin for navigation error), then the smallest
incidence (more pointing and line-of-sight margin). Poses >= 1 m beyond the keep-out are preferred. Tears (LWIR range rule) take the longest feasible range <= 22 m. If no pose meets the margin, the
closest feasible range is used and the target is flagged.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dmg import instruments as I  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument('sweep'); ap.add_argument('out'); ap.add_argument('--margin', type=float, default=1.2)
a = ap.parse_args()
PREFER_CLEAR_M = 1.0     # beyond keep-out + guard: keeps the clearance guard (2 sigma) from firing at the pose
out = []
for k, r in json.loads(Path(a.sweep).read_text()).items():
    if not r['revisitable']:
        continue
    fam = r['family']
    rmax = 22.0 if fam == 'membrane_or_panel_tear' else I.best_range(fam, r['size_m']) / a.margin
    ok = [x for x in r['feasible'] if x['r'] <= rmax + 1e-6]
    ok = [x for x in ok if x['clear'] >= PREFER_CLEAR_M] or ok
    flag = not ok
    pool = ok or r['feasible']
    pick = max(pool, key=lambda x: (x['r'], -x['inc'])) if ok else min(pool, key=lambda x: (x['r'], x['inc']))
    out.append(dict(key=k, family=fam, size_m=r['size_m'], goal=pick['body'], aim=r['aim'], range_m=pick['r'],
                    clearance_m=pick['clear'], incidence_deg=pick['inc'], margin_met=not flag, cue=1.0,
                    n_feasible=len(r['feasible'])))
    print(k, fam[:12], 'range', pick['r'], 'clear %.2f' % pick['clear'], 'inc %.0f' % pick['inc'], '' if ok else 'MARGIN NOT MET', 'feasible', len(r['feasible']))
Path(a.out).write_text(json.dumps(out, indent=1))
print(len(out), 'targets')
