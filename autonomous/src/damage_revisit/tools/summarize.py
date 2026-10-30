"""Mission table: coverage, confirmed damage, decoys visited, delta-v and safety for every dmg.mission run.

  python tools/summarize.py <missions_dir> <out.csv>

Confirmed damage counts unique fault-pack sites resolved by any revisit capture (the target itself or another
site in view). Coverage is the evaluator's component result, reported separately.
"""
import csv
import json
import sys
from pathlib import Path

rows = []
for sc in sorted(Path(sys.argv[1]).glob('*/score.json')):
    d = json.loads(sc.read_text()); cfg = json.loads((sc.parent / 'config.json').read_text()); s = d['score']; rv = d['revisit']
    res = rv.get('results') or []
    comps = s.get('components', {})
    rows.append(dict(run=sc.parent.name, arm=d['arm'], start=cfg['start']['path'].split('start-')[-1].split('-private')[0],
                     chooser='none' if cfg.get('no_revisit') else cfg.get('chooser'), window_s=cfg.get('revisit_window_s'),
                     stop=d['stop_reason'], sim_t_s=round(d['sim_t_s']), captures=s['captures'],
                     components_met=sum(bool(v.get('targets_met')) for v in comps.values()), home_error_m=round(s['home_error_m'], 3),
                     min_clearance_m=round(s['min_clearance_m'], 3), revisit_start_s=rv['started_s'], revisits=len(res),
                     confirmed_targets=len(rv['confirmed_targets']), confirmed_damage=len(rv['confirmed_any']),
                     decoys_visited=sum(r['outcome'] == 'cleared_healthy' for r in res),
                     dropped=sum(r['outcome'] == 'dropped_backoff' for r in res),
                     dv_coverage=round(d['delta_v_mps'].get('coverage', 0), 2), dv_revisit=round(d['delta_v_mps'].get('revisit', 0), 2)))
with open(sys.argv[2], 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(len(rows), 'runs ->', sys.argv[2])
