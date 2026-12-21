"""Travel model and confirmation rate for the Stage 3 environment, from flown revisit legs (plan M3 calibration).

  python tools/fit_travel.py <targets.json> <out travel.json> <starts out.json> <run_dir>...

Per leg (revisit_target -> revisit_capture): shell-route path length from where the leg began (the revisit start
position, else the previous goal) to the goal, and the leg time (flight + settle + 4 s dwell). Fit t = a + b * L
by least squares (camera-arm legs when present, else all). p_confirm = confirmed / (confirmed + not_resolved +
dropped) over camera-arm target legs. starts.json: positions where revisits began (environment start states).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oa import oldstack as S  # noqa: E402

S.setup_paths()
from control import shell_route  # noqa: E402
from dmg.observe import TARGET_CENTER  # noqa: E402

SHELL_R = 14.444008827209473 + 1.7382200551027986 + 2.0


def path_len(a, b):
    w = [np.asarray(x, float) for x in shell_route(tuple(a), tuple(b), tuple(TARGET_CENTER), SHELL_R)]
    pts = [np.asarray(a, float)] + w + [np.asarray(b, float)]
    return float(sum(np.linalg.norm(pts[i + 1] - pts[i]) for i in range(len(pts) - 1)))


def main(targets_json, out, starts_out, runs):
    targets = json.loads(Path(targets_json).read_text())
    rows, starts, outcomes = [], [], dict(camera=[], truth=[])
    for rd in map(Path, runs):
        if not (rd / 'score.json').exists():
            continue
        arm = json.loads((rd / 'config.json').read_text())['arm']
        ev = [json.loads(x) for x in open(rd / 'events.jsonl')]
        traj = [json.loads(x) for x in open(rd / 'trajectory.jsonl')]
        t0 = next((e['t'] for e in ev if e.get('event') == 'revisit_start'), None)
        if t0 is None:
            continue
        p0 = min(traj, key=lambda r: abs(r['t'] - t0))['p']; starts.append(p0)
        cur, prev = None, p0
        for e in ev:
            if e.get('event') == 'revisit_target':
                cur = e
            elif e.get('event') == 'revisit_capture' and cur is not None:
                rows.append(dict(arm=arm, L=path_len(prev, cur['goal']), t=e['leg_s'], key=e['key']))
                outcomes[arm].append(e['outcome']); prev = cur['goal']; cur = None
            elif e.get('event') == 'revisit_dropped':
                outcomes[arm].append('dropped'); cur = None
    use = [r for r in rows if r['arm'] == 'camera'] or rows
    X = np.c_[np.ones(len(use)), [r['L'] for r in use]]; y = np.array([r['t'] for r in use])
    (a, b), *_ = np.linalg.lstsq(X, y, rcond=None)
    oc = outcomes['camera'] or outcomes['truth']
    pc = sum(o == 'confirmed' for o in oc) / max(1, len(oc))
    res = dict(a=float(a), b=float(b), p_confirm=float(pc), n_legs=len(use), arm_used='camera' if outcomes['camera'] else 'truth',
               resid_sd_s=float(np.std(y - X @ np.array([a, b]))), outcomes={k: {o: v.count(o) for o in set(v)} for k, v in outcomes.items()},
               tear_mask=[t['family'] == 'membrane_or_panel_tear' for t in targets], legs=rows)
    Path(out).write_text(json.dumps(res, indent=1)); Path(starts_out).write_text(json.dumps(starts))
    print(json.dumps({k: v for k, v in res.items() if k != 'legs'}, indent=1))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
