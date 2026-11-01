"""FINAL analysis (prereg/PREREG-v1.md section 5): PPO vs S1 and vs S2 per start, from the frozen registry.

  python tools/final_pairs.py <registry.json> <missions_dir> <dv.json> <out.json> --arm truth [--boot 10000]

Primary: damage targets confirmed by revisit per mission. A start counts for a comparison when both missions have a
score.json and reached the revisit phase; the others are listed. Gain = sum(PPO) / sum(comparator) - 1, paired
bootstrap over starts (percentile 95 % CI); also per PPO seed and per decoy draw. Decision rule as pre-registered.
Secondary: confirmed including incidental resolutions, decoys visited per mission and per revisit-hour, revisit
delta-v, the in-budget count (confirmations at captures where cumulative revisit delta-v + 1.2 x the delta-v model's
HOME leg <= 1.0 m/s), minimum clearance, home error, hard events, stop reasons.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
BUDGET, RESERVE = 1.0, 1.2


def home_path():
    from oa import oldstack as S
    S.setup_paths()
    from control import shell_route
    from navigation.full_ppo_public_adapter_v1 import HOME
    from dmg.observe import SAFE_RADIUS, TARGET_CENTER

    def L(p):
        w = [np.asarray(x, float) for x in shell_route(tuple(p), tuple(HOME), tuple(TARGET_CENTER), SAFE_RADIUS)]
        pts = [np.asarray(p, float)] + w + [np.asarray(HOME, float)]
        return float(sum(np.linalg.norm(pts[i + 1] - pts[i]) for i in range(len(pts) - 1)))
    return L


def load(d, dv, Lhome):
    f = d / 'score.json'
    if not f.exists():
        return None
    s = json.loads(f.read_text()); r = s.get('revisit') or {}; res = r.get('results', [])
    out = dict(started=r.get('started_s') is not None and bool(res), stop=s['stop_reason'],
               confirmed=sum(x['outcome'] == 'confirmed' for x in res), confirmed_any=len(r.get('confirmed_any', [])),
               decoys=sum(x['outcome'] == 'cleared_healthy' for x in res), attempts=len(res),
               dv=s.get('delta_v_mps', {}).get('revisit', 0.0), min_clear=s['score'].get('min_clearance_m') if isinstance(s.get('score'), dict) else None,
               home_error=s['score'].get('home_error_m') if isinstance(s.get('score'), dict) else None,
               hard=str(s['stop_reason']).startswith('hard_event'),
               revisit_h=((s['sim_t_s'] - r['started_s']) / 3600) if r.get('started_s') else 0.0)
    if out['started'] and Lhome is not None:
        ev = [json.loads(x) for x in open(d / 'events.jsonl') if x.strip()]
        goal = {e['key']: e['goal'] for e in ev if e.get('event') == 'revisit_target'}
        n = 0
        for e in ev:
            if e.get('event') == 'revisit_capture' and 'dv_revisit_mps' in e:
                dv_home = dv['c0'] + dv['c1'] * Lhome(goal[e['key']])
                if e['dv_revisit_mps'] + RESERVE * dv_home > BUDGET:
                    break
                n += e['outcome'] == 'confirmed'
        out['confirmed_in_budget'] = n
    return out


def gain(b, a, boot, seed=0):
    b, a = np.asarray(b, float), np.asarray(a, float)
    if not len(a):
        return None
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(a), (boot, len(a)))
    g = b[idx].sum(1) / np.maximum(a[idx].sum(1), 1e-9) - 1
    lo, hi = float(np.percentile(g, 2.5)), float(np.percentile(g, 97.5))
    if a.sum() == 0:                                  # nothing confirmed by the comparator: the ratio is undefined
        return dict(n=len(a), mean_a=0.0, mean_b=float(b.mean()), gain=None, ci95=None, meets_bar=False,
                    wins_ties_losses=[int((b > a).sum()), int((b == a).sum()), int((b < a).sum())])
    return dict(n=len(a), mean_a=float(a.mean()), mean_b=float(b.mean()), gain=float(b.sum() / max(a.sum(), 1e-9) - 1), ci95=[lo, hi],
                wins_ties_losses=[int((b > a).sum()), int((b == a).sum()), int((b < a).sum())], meets_bar=bool(b.sum() / max(a.sum(), 1e-9) - 1 >= .10 and lo > 0))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('registry'); ap.add_argument('missions'); ap.add_argument('dv'); ap.add_argument('out')
    ap.add_argument('--arm', default='truth'); ap.add_argument('--boot', type=int, default=10000); ap.add_argument('--no-budget', action='store_true')
    a = ap.parse_args()
    reg = json.loads(Path(a.registry).read_text()); root = Path(a.missions)
    dv = json.loads(Path(a.dv).read_text())['fit']; Lhome = None if a.no_budget else home_path()
    by = {}
    for m in reg['missions']:
        if m['arm'] != a.arm:
            continue
        r = load(root / m['name'], dv, Lhome)
        by.setdefault(m['start'], dict(draw=m['draw']))[m['chooser'] if not m['chooser'].startswith('ppo') else 'ppo'] = r
        if m['chooser'].startswith('ppo'):
            by[m['start']]['seed'] = int(m['chooser'][3:])
    flown = {k: sum(v is not None for c, v in s.items() if c in ('s1', 's2', 'ppo')) for k, s in by.items()}
    res = dict(arm=a.arm, starts=len(by), missions_flown=int(sum(flown.values())), missions_registered=3 * len(by), comparisons={})
    for base in ('s1', 's2'):
        use = [s for s, v in by.items() if v.get('ppo') and v.get(base) and v['ppo']['started'] and v[base]['started']]
        excl = [s for s, v in by.items() if v.get('ppo') and v.get(base) and not (v['ppo']['started'] and v[base]['started'])]
        c = dict(all=gain([by[s]['ppo']['confirmed'] for s in use], [by[s][base]['confirmed'] for s in use], a.boot), excluded=excl)
        c['per_seed'] = {str(k): gain([by[s]['ppo']['confirmed'] for s in use if by[s]['seed'] == k], [by[s][base]['confirmed'] for s in use if by[s]['seed'] == k], 2000)
                         for k in sorted({by[s]['seed'] for s in use})}
        c['per_draw'] = {d: gain([by[s]['ppo']['confirmed'] for s in use if by[s]['draw'] == d], [by[s][base]['confirmed'] for s in use if by[s]['draw'] == d], 2000)
                         for d in sorted({by[s]['draw'] for s in use})}
        if not a.no_budget:
            c['in_budget'] = gain([by[s]['ppo']['confirmed_in_budget'] for s in use], [by[s][base]['confirmed_in_budget'] for s in use], a.boot)
        c['confirmed_any'] = gain([by[s]['ppo']['confirmed_any'] for s in use], [by[s][base]['confirmed_any'] for s in use], a.boot)
        res['comparisons'][f'ppo_vs_{base}'] = c
    sec = {}
    for ch in ('s1', 's2', 'ppo'):
        R = [v[ch] for v in by.values() if v.get(ch)]
        S = [r for r in R if r['started']]
        if not R:
            continue
        hours = sum(r['revisit_h'] for r in S)
        sec[ch] = dict(flown=len(R), revisit_phase=len(S), confirmed=float(np.mean([r['confirmed'] for r in S])) if S else None,
                       decoys_per_mission=float(np.mean([r['decoys'] for r in S])) if S else None,
                       decoys_per_revisit_hour=sum(r['decoys'] for r in S) / hours if hours else None,
                       dv_revisit=float(np.mean([r['dv'] for r in S])) if S else None,
                       min_clearance=min((r['min_clear'] for r in R if r['min_clear'] is not None), default=None),
                       max_home_error=max((r['home_error'] for r in R if r['home_error'] is not None), default=None),
                       hard_events=sum(r['hard'] for r in R), stops=dict(Counter(str(r['stop'])[:40] for r in R)))
    res['secondary'] = sec
    pv = [res['comparisons'][f'ppo_vs_{b}']['all'] for b in ('s1', 's2')]
    res['decision'] = None if any(x is None for x in pv) else dict(
        passes=[b for b, x in zip(('S1', 'S2'), pv) if x['meets_bar']],
        headline=min(pv, key=lambda x: x['gain'] if x['gain'] is not None else float('inf')), complete=res['missions_flown'] == res['missions_registered'])
    Path(a.out).write_text(json.dumps(res, indent=1))
    for b in ('s1', 's2'):
        x = res['comparisons'][f'ppo_vs_{b}']['all']
        if x and x['gain'] is not None:
            print(f"PPO vs {b.upper()}: n={x['n']} {x['mean_a']:.2f} -> {x['mean_b']:.2f} gain {x['gain']:+.1%} CI [{x['ci95'][0]:+.1%}, {x['ci95'][1]:+.1%}] W/T/L {x['wins_ties_losses']} bar {x['meets_bar']}")
    print('flown', res['missions_flown'], 'of', res['missions_registered'])


if __name__ == '__main__':
    main()
