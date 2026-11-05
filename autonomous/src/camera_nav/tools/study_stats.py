"""L3 mission statistics (configs/study/PREREGISTRATION.md, Outcomes and Analysis), written before any FINAL camera
mission was scored.

Reads <runs>/<arm>-<start>/score.json (plus mesh_clearance.json, trajectory.jsonl, events.jsonl, nav-events.json)
for the arms truth, fast, pt and ptm1 (PT-trained detector); repeats are <arm>-<start>-r.
  * Success: the vehicle ends at HOME (score.returned_home: home radius and end speed, voluntary or rule-forced)
    with no keep-out violation (minimum bounding-sphere clearance >= 2.0 m).
  * Paired by start. Success: per-arm counts, discordant pairs, exact two-sided McNemar p and an exact one-sided
    95% upper bound on the discordance rate. Continuous outcomes: paired mean difference with a 10,000-resample
    percentile bootstrap 95% CI (numpy default_rng(20261031)).
  * Sets: headline final001-019, registered final001-009, final000 alone; ptm1 vs pt on final001-009.
  * Repeats: FAST repeats are checked for identical decisions.jsonl and trajectory.jsonl; PT repeats are tabled.

Usage: python tools/study_stats.py <runs_dir> [--out stats.json]
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

STARTS = [f'final{i:03d}' for i in range(20)]
SETS = {'headline final001-019': STARTS[1:], 'registered final001-009': STARTS[1:10], 'final000': STARTS[:1]}
CONTRASTS = [('fast', 'truth'), ('pt', 'truth'), ('fast', 'pt')]
CONT = ['captures_passed', 'targets_met', 'min_clearance_m', 'min_shape_to_mesh_m', 'geometric_coverage',
        'accepted_coverage', 'sim_t_s', 'nav_err_median_m', 'nav_err_max_m', 'dangerous_frames', 'nominal_fraction']


def mission(d):
    """One mission's outcomes, or None if it has no score.json."""
    if not (d / 'score.json').exists():
        return None
    r = json.loads((d / 'score.json').read_text()); s = r['score']
    T = [json.loads(l) for l in open(d / 'trajectory.jsonl')]
    nom = [t['pos_err'] for t in T if t.get('mode') == 'NOMINAL' and t.get('pos_err') is not None]
    dang = sum(1 for t in T if t.get('nav_valid') and t.get('pos_err') is not None
               and t['pos_err'] > 0.25 and t['pos_err'] > 3 * t['sig_pos'])
    ev = [json.loads(l) for l in open(d / 'events.jsonl')] if (d / 'events.jsonl').exists() else []
    ne = json.loads((d / 'nav-events.json').read_text()) if (d / 'nav-events.json').exists() else {}
    mc = json.loads((d / 'mesh_clearance.json').read_text()) if (d / 'mesh_clearance.json').exists() else {}
    m = r.get('mode_ticks') or {}
    comps = s['components'].values()
    out = dict(stop=r['stop_reason'], success=bool(s['returned_home'] and s['min_clearance_m'] >= 2.0),
               full_success=bool(s['success']), aborted='ABORT' in str(r['stop_reason']).upper(),
               captures=s['captures'], captures_passed=s['captures_dwell_passed'],
               targets_met=sum(c['targets_met'] for c in comps),
               geometric_coverage=float(np.mean([c['geometric_fraction'] for c in comps])),
               accepted_coverage=float(np.mean([c['accepted_fraction'] for c in comps])),
               min_clearance_m=s['min_clearance_m'], min_shape_to_mesh_m=mc.get('min_shape_to_mesh_m'),
               shape_below_5m=None if not mc else mc['min_shape_to_mesh_m'] < 5.0,
               home_error_m=s['home_error_m'], end_speed_mps=s['end_speed_mps'],
               max_speed_mps=float(max(np.linalg.norm(t['v']) for t in T)), sim_t_s=r['sim_t_s'],
               decisions=r['decisions'], wall_per_sim_s=r['wall_per_sim_s'],
               nominal_fraction=m.get('NOMINAL', 0) / sum(m.values()) if m else None,
               mode_ticks=m, clearance_guards=ne.get('clearance_guards'),
               skip_views=sum(1 for e in ev if e.get('event') == 'skip_view'),
               nav_err_median_m=float(np.median(nom)) if nom else None,
               nav_err_max_m=float(np.max(nom)) if nom else None, dangerous_frames=dang if nom else None)
    out['sha'] = {f: hashlib.sha256((d / f).read_bytes()).hexdigest() for f in ('decisions.jsonl', 'trajectory.jsonl')}
    return out


def binom_cdf(k, n, p):
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))


def mcnemar(b, c):
    """Exact two-sided McNemar p from the discordant counts b and c."""
    return 1.0 if b + c == 0 else min(1.0, 2 * binom_cdf(min(b, c), b + c, 0.5))


def upper95(k, n):
    """Exact (Clopper-Pearson) one-sided 95% upper bound on a rate with k events in n trials."""
    if k >= n:
        return 1.0
    lo, hi = k / n, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if binom_cdf(k, n, mid) > 0.05 else (lo, mid)
    return hi


def boot(diffs, rng, n=10000):
    d = np.asarray(diffs, float)
    means = d[rng.integers(0, len(d), (n, len(d)))].mean(axis=1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def contrast(R, a, b, starts, rng):
    """a - b over the starts where both missions exist."""
    S = [s for s in starts if R.get((a, s)) and R.get((b, s))]
    if not S:
        return None
    sa = [R[(a, s)]['success'] for s in S]; sb = [R[(b, s)]['success'] for s in S]
    bb = sum(x and not y for x, y in zip(sa, sb)); cc = sum(y and not x for x, y in zip(sa, sb))
    out = dict(n=len(S), missing=[s for s in starts if s not in S], success=[sum(sa), sum(sb)],
               discordant=dict(a_only=bb, b_only=cc), mcnemar_p=mcnemar(bb, cc),
               discordance_upper95=upper95(bb + cc, len(S)), continuous={})
    for k in CONT:
        pairs = [(R[(a, s)][k], R[(b, s)][k]) for s in S if R[(a, s)][k] is not None and R[(b, s)][k] is not None]
        if pairs and len(pairs) > 1:
            m, lo, hi = boot([x - y for x, y in pairs], rng)
            out['continuous'][k] = dict(n=len(pairs), mean_diff=m, ci95=[lo, hi])
        elif pairs:
            out['continuous'][k] = dict(n=1, mean_diff=pairs[0][0] - pairs[0][1], ci95=None)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('runs'); ap.add_argument('--out')
    a = ap.parse_args(); root = Path(a.runs)
    R = {}
    for arm in ('truth', 'fast', 'pt', 'ptm1'):
        for s in STARTS:
            for suf in ('', '-r'):
                d = root / f'{arm}-{s}{suf}'
                if d.exists():
                    R[(arm + suf, s)] = mission(d)
    rng = np.random.default_rng(20261031)
    res = dict(missions={f'{k[0]}-{k[1]}': v for k, v in R.items()}, contrasts={}, repeats={})
    for name, starts in SETS.items():
        res['contrasts'][name] = {f'{x}-{y}': contrast(R, x, y, starts, rng) for x, y in CONTRASTS}
    res['contrasts']['ptm1 vs pt, final001-009'] = {'ptm1-pt': contrast(R, 'ptm1', 'pt', STARTS[1:10], rng)}
    for arm in ('fast', 'pt'):
        for s in STARTS:
            o, r = R.get((arm, s)), R.get((arm + '-r', s))
            if o and r:
                res['repeats'][f'{arm}-{s}'] = dict(
                    identical={f: o['sha'][f] == r['sha'][f] for f in o['sha']},
                    original={k: o[k] for k in ('stop', 'success', 'captures_passed', 'targets_met', 'min_clearance_m')},
                    repeat={k: r[k] for k in ('stop', 'success', 'captures_passed', 'targets_met', 'min_clearance_m')})

    def cell(arm, s):
        if (arm, s) not in R:
            return ' ' * 36
        m = R[(arm, s)]
        if m is None:
            return f'{"(no score)":36}'
        stop = 'HOME' if m['success'] else str(m['stop'])[:12]
        err = '' if m['nav_err_max_m'] is None else 'err%5.2f' % m['nav_err_max_m']
        return f'{stop:>12} {m["captures_passed"]:3d}c {m["targets_met"]}/4 clr{m["min_clearance_m"]:5.2f} {err:>8}'
    print(f'{"start":>8} | ' + ' | '.join(f'{arm:^36}' for arm in ('truth', 'fast', 'pt', 'ptm1')))
    for s in STARTS:
        print(f'{s:>8} | ' + ' | '.join(cell(arm, s) for arm in ('truth', 'fast', 'pt', 'ptm1')))
    for name, cs in res['contrasts'].items():
        print(f'\n{name}')
        for k, c in cs.items():
            if c is None:
                print(f'  {k}: no pairs'); continue
            print(f'  {k}: n={c["n"]} success {c["success"][0]} vs {c["success"][1]}, discordant '
                  f'{c["discordant"]["a_only"]}/{c["discordant"]["b_only"]}, McNemar p={c["mcnemar_p"]:.3f}, '
                  f'discordance <= {c["discordance_upper95"]:.3f} (95%)' + (f', missing {c["missing"]}' if c['missing'] else ''))
            for q, v in c['continuous'].items():
                ci = '' if v['ci95'] is None else f' [{v["ci95"][0]:+.3f}, {v["ci95"][1]:+.3f}]'
                print(f'    {q:>20}: {v["mean_diff"]:+.3f}{ci} (n={v["n"]})')
    for k, v in res['repeats'].items():
        print(f'repeat {k}: identical {v["identical"]}; original {v["original"]}; repeat {v["repeat"]}')
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1, default=str))


if __name__ == '__main__':
    main()
