"""Compare a reproduction with the demo: rendered frames, or a flight log against the recorded flight.

  python3 tools/check_repro.py frames <frames_dir> <reference_frames_dir> [--out summary.json]
      every nav/*.png and chase/*.jpg present in both: max and mean absolute pixel difference, PSNR
  python3 tools/check_repro.py flight <run_dir> <reference_run_dir> [--t1 120] [--out summary.json]
      trajectory rows at the same sim times up to t1: true-position and estimated-position differences,
      whether the policy chose the same actions, and how far each decision moved in time
  python3 tools/check_repro.py outcome <run_dir> <reference_run_dir> [--captures-tol 2] [--out summary.json]
      the R2P study's pass criteria for a scored mission (configs/study/PREREGISTRATION.md): the same outcome class
      (how the mission ended, and whether its minimum clearance stayed at or above 2 m) and dwell-passed captures
      within the tolerance (2 for truth and FAST; 1, the spread of the PT repeats, for PT)
Host python3 with numpy and PIL; no GPU.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image


def frames(a, b):
    rows = []
    for sub, ext in (('nav', 'png'), ('chase', 'jpg')):
        for fa in sorted((Path(a) / sub).glob(f'*.{ext}')):
            fb = Path(b) / sub / fa.name
            if not fb.exists(): continue
            x = np.asarray(Image.open(fa), dtype=np.float64); y = np.asarray(Image.open(fb), dtype=np.float64)
            d = np.abs(x - y); mse = float((d ** 2).mean())
            rows.append(dict(frame=f'{sub}/{fa.name}', shape=list(x.shape), max_abs=float(d.max()), mean_abs=round(float(d.mean()), 4),
                             psnr_db=None if mse == 0 else round(10 * math.log10(255 ** 2 / mse), 2), identical=bool(mse == 0)))
            print(f"{rows[-1]['frame']}: max {rows[-1]['max_abs']:.0f}, mean {rows[-1]['mean_abs']:.3f}, PSNR {rows[-1]['psnr_db']} dB", flush=True)
    return dict(compared=len(rows), identical=sum(r['identical'] for r in rows), frames=rows)


def flight(a, b, t1):
    load = lambda d, f: [json.loads(l) for l in open(Path(d) / f)]
    ta = {round(r['t'], 3): r for r in load(a, 'trajectory.jsonl') if r['t'] <= t1}
    tb = {round(r['t'], 3): r for r in load(b, 'trajectory.jsonl') if r['t'] <= t1}
    common = sorted(set(ta) & set(tb)); t_end = common[-1] if common else 0.0   # a run still in flight is compared up to where it is
    dp = [float(np.linalg.norm(np.subtract(ta[t]['p'], tb[t]['p']))) for t in common]
    de = [float(np.linalg.norm(np.subtract(ta[t]['est_p'], tb[t]['est_p']))) for t in common if 'est_p' in ta[t] and 'est_p' in tb[t]]
    da = [(d['control_tick'], d['action']) for d in load(a, 'decisions.jsonl') if d['control_tick'] / 10 <= t_end]
    db = [(d['control_tick'], d['action']) for d in load(b, 'decisions.jsonl') if d['control_tick'] / 10 <= t_end]
    n = min(len(da), len(db))
    out = dict(t1_s=t1, rows_compared=len(common), last_common_t_s=common[-1] if common else None,
               true_pos_diff_max_m=max(dp) if dp else None, true_pos_diff_at_end_m=dp[-1] if dp else None,
               est_pos_diff_max_m=max(de) if de else None, decisions=len(da), reference_decisions=len(db),
               actions_match=[x[1] for x in da[:n]] == [x[1] for x in db[:n]],
               decision_time_offsets_s=[round((x[0] - y[0]) / 10, 1) for x, y in zip(da, db)], decisions_match=da == db)
    print(json.dumps(out), flush=True)
    return out


def outcome_class(m):
    s = m['stop'].upper()
    end = ('HOME' if 'HOME' in s else 'NAV_ABORT' if 'NAV_ABORT' in s else 'ABORT' if 'ABORT' in s
           else 'horizon' if s == 'MAX_SIM_S_REACHED' else m['stop'])
    return f"{end}, clearance {'at or above' if m['min_clearance_m'] >= 2.0 else 'below'} 2 m"


def outcome(a, b, tol):
    from study_stats import mission   # the study's own outcome rule (success: HOME with clearance >= 2 m)
    ms = [mission(Path(d)) for d in (a, b)]
    for d, m in zip((a, b), ms):
        if m is None: raise SystemExit(f'{d}: no score.json')
    pair = lambda k: [m[k] for m in ms]
    cls = [outcome_class(m) for m in ms]; diff = ms[0]['captures_passed'] - ms[1]['captures_passed']
    out = dict(outcome_class=cls, same_class=cls[0] == cls[1], captures_passed=pair('captures_passed'),
               captures_diff=diff, captures_tol=tol, passed=cls[0] == cls[1] and abs(diff) <= tol,
               stop=pair('stop'), sim_t_s=pair('sim_t_s'), decisions=pair('decisions'), targets_met=pair('targets_met'),
               min_clearance_m=pair('min_clearance_m'), min_shape_to_mesh_m=pair('min_shape_to_mesh_m'))
    print(json.dumps(out), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kind', choices=['frames', 'flight', 'outcome']); ap.add_argument('a'); ap.add_argument('b')
    ap.add_argument('--t1', type=float, default=120.0); ap.add_argument('--captures-tol', type=int, default=2)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    res = dict(kind=a.kind, run=str(Path(a.a).resolve()), reference=str(Path(a.b).resolve()))
    res.update(frames(a.a, a.b) if a.kind == 'frames' else flight(a.a, a.b, a.t1) if a.kind == 'flight'
               else outcome(a.a, a.b, a.captures_tol))
    if a.out:
        tmp = Path(a.out).with_suffix('.tmp'); tmp.write_text(json.dumps(res, indent=1)); tmp.replace(a.out)
        print('wrote', a.out, flush=True)


if __name__ == '__main__':
    main()
