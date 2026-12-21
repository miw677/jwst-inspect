"""Stage 2 detector metrics against the plan's damage-detection bars (alignment l.1909-1910), CPU only.

  python tools/detector_metrics.py <oof.json> <out.json> [<mission_dir>...] [--tau 0.5] [--boot 2000]

The detector is Group 3's stand-in for Group 2's G2-20/G2-21 detector (not started): a small CNN on 150 mm
telephoto patches of Group 1's paired damage renders (tools/detector.py), Platt-calibrated, scored out of fold with
whole sites held out. Tears are Group 1's wide-LWIR rule (<= 25 m), not the CNN.

Scored population (site range, 21.6 m, where revisit captures are taken): positives are damaged-frame patches of
sites Group 1 judged visible in that frame; negatives are healthy patches of the same host region (the same pixel in
the healthy frame, and healthy structure elsewhere). Damage below resolution or unresolved is unknown, not a miss
(l.483), and is left out. An event is one rendered frame of one site (lighting preset x condition); the four
pointing-jitter copies of a frame count once (copy 0) for event recall, and all copies for the patch-level numbers.
Alert = calibrated score >= tau (0.5: the calibrated posterior).

Metrics:
  recall per class and pooled, with the Clopper-Pearson 95 % lower bound (events) and a site-cluster bootstrap CI;
  per-class F1 (one class vs healthy patches of its host region), site-cluster bootstrap 95 % CI;
  false alerts: per healthy patch (Clopper-Pearson upper bound), and in flown missions per mission-hour: decoys whose
    RETURN cue came from a seen look and is >= tau, Poisson 95 % upper bound over the missions' total hours;
  ECE (10 equal-width bins) on the scored population, and on the flown RETURN cues of seen candidates.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

REGION = {'micrometeoroid_crater': 'mirror', 'film_perforation': 'sunshield', 'membrane_or_panel_tear': 'sunshield'}
CNN_CLASSES = ('micrometeoroid_crater', 'film_perforation')


def cp_lower(k, n, a=.05):
    return 0.0 if k == 0 else float(stats.beta.ppf(a / 2, k, n - k + 1))


def cp_upper(k, n, a=.05):
    return 1.0 if k == n else float(stats.beta.ppf(1 - a / 2, k + 1, n - k))


def ece(p, y, bins=10):
    p, y = np.asarray(p, float), np.asarray(y, float); e = 0.0; edges = np.linspace(0, 1, bins + 1)
    for i in range(bins):
        m = (p >= edges[i]) & ((p < edges[i + 1]) if i < bins - 1 else (p <= 1))
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def f1(tp, fp, fn):
    return 2 * tp / max(2 * tp + fp + fn, 1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('oof'); ap.add_argument('out'); ap.add_argument('missions', nargs='*')
    ap.add_argument('--tau', type=float, default=.5); ap.add_argument('--boot', type=int, default=2000)
    a = ap.parse_args(); tau = a.tau; rng = np.random.default_rng(0)
    rows = [r for r in json.loads(Path(a.oof).read_text()) if r['distance'] == 'site']
    pos = [r for r in rows if r['kind'] == 'site_d' and r['observable']]
    neg = [r for r in rows if r['kind'] in ('site_h', 'bg_h')]
    res = dict(tau=tau, population='site range (21.6 m), observable damage vs healthy patches of the host region', classes={})
    for fam in CNN_CLASSES:
        P = [r for r in pos if r['family'] == fam]; N = [r for r in neg if REGION[r['family']] == REGION[fam]]
        ev = [r for r in P if r['copy'] == 0]; k = sum(r['p'] >= tau for r in ev)
        tp = sum(r['p'] >= tau for r in P); fn = len(P) - tp; fp = sum(r['p'] >= tau for r in N)
        sites = sorted({r['key'] for r in P}); by = {s: [r for r in P if r['key'] == s] for s in sites}
        bs_f1, bs_rec = [], []
        for _ in range(a.boot):           # resample sites (positives) and negative patches
            pick = rng.choice(sites, len(sites)); PP = [r for s in pick for r in by[s]]
            NN = [N[i] for i in rng.integers(0, len(N), len(N))]
            t = sum(r['p'] >= tau for r in PP); f = sum(r['p'] >= tau for r in NN)
            bs_f1.append(f1(t, f, len(PP) - t)); bs_rec.append(t / max(len(PP), 1))
        res['classes'][fam] = dict(events=len(ev), events_detected=int(k), event_recall=k / len(ev), event_recall_lb95=cp_lower(k, len(ev)),
                                   sites=len(sites), patches_pos=len(P), patches_neg=len(N), tp=int(tp), fp=int(fp), fn=int(fn),
                                   precision=tp / max(tp + fp, 1), recall=tp / len(P), f1=f1(tp, fp, fn),
                                   f1_ci95=[float(np.percentile(bs_f1, 2.5)), float(np.percentile(bs_f1, 97.5))],
                                   recall_site_boot_ci95=[float(np.percentile(bs_rec, 2.5)), float(np.percentile(bs_rec, 97.5))])
    ev = [r for r in pos if r['copy'] == 0]; k = sum(r['p'] >= tau for r in ev)
    fpn = sum(r['p'] >= tau for r in neg)
    y = [1] * len(pos) + [0] * len(neg); p = [r['p'] for r in pos] + [r['p'] for r in neg]
    res['pooled_cnn'] = dict(events=len(ev), event_recall=k / len(ev), event_recall_lb95=cp_lower(k, len(ev)),
                             false_alert_per_healthy_patch=fpn / len(neg), false_alert_per_healthy_patch_ub95=cp_upper(fpn, len(neg)),
                             healthy_patches=len(neg), ece=ece(p, y))
    # class-balanced ECE: each class weighted equally (positives are 7 % of the population)
    w = np.r_[np.full(len(pos), .5 / len(pos)), np.full(len(neg), .5 / len(neg))]; pp = np.array(p); yy = np.array(y, float)
    edges = np.linspace(0, 1, 11); eb = 0.0
    for i in range(10):
        m = (pp >= edges[i]) & ((pp < edges[i + 1]) if i < 9 else (pp <= 1))
        if m.any():
            eb += w[m].sum() * abs(np.average(pp[m], weights=w[m]) - np.average(yy[m], weights=w[m]))
    res['pooled_cnn']['ece_balanced'] = float(eb)
    res['sensitivity'] = {}
    for t in (.3, .5, .7, .9):
        k_t = sum(r['p'] >= t for r in ev); f_t = sum(r['p'] >= t for r in neg); f1_t = {}
        for fam in CNN_CLASSES:
            P = [r for r in pos if r['family'] == fam]; N = [r for r in neg if REGION[r['family']] == REGION[fam]]
            tp = sum(r['p'] >= t for r in P); f1_t[fam] = f1(tp, sum(r['p'] >= t for r in N), len(P) - tp)
        res['sensitivity'][str(t)] = dict(event_recall=k_t / len(ev), event_recall_lb95=cp_lower(k_t, len(ev)),
                                          false_alert_per_healthy_patch=f_t / len(neg), f1=f1_t)
    res['tear_rule'] = 'membrane_or_panel_tear: Group 1 wide-LWIR rule (seen in LWIR at <= 25 m), not the CNN; no healthy LWIR confounders are modelled, so its precision is 1 by construction and is not a measurement'
    # flown missions: cues at RETURN
    fa, hours, nmis, seen_p, seen_y, tgt_seen, tgt_alert, tgt_n = 0, 0.0, 0, [], [], 0, 0, 0
    for m in map(Path, a.missions):
        f = m / 'score.json'
        if not f.exists():
            continue
        s = json.loads(f.read_text()); cues = (s.get('revisit') or {}).get('stage2_cues')
        if not cues:
            continue
        nmis += 1; hours += s['sim_t_s'] / 3600
        for c in cues:
            dmg = c['key'].startswith('A'); seen = c['bin'] != 'unseen'
            if not dmg and seen and not c['lwir'] and c['cue'] >= tau:
                fa += 1
            if dmg:
                tgt_n += 1; tgt_seen += c['bin'] == 'site' or c['lwir']; tgt_alert += (c['cue'] >= tau and (seen or c['lwir']))
            if seen and not c['lwir']:
                seen_p.append(c['cue']); seen_y.append(int(dmg))
    if nmis:
        res['flown'] = dict(missions=nmis, mission_hours=hours, false_alerts=fa, false_alerts_per_mission_hour=fa / hours,
                            false_alerts_per_mission_hour_ub95=float(stats.chi2.ppf(.975, 2 * fa + 2) / 2 / hours),
                            note='alerts on healthy decoys from the one RETURN look per candidate (the deployed protocol); a detector run on every frame would see more healthy patches per hour',
                            targets_with_site_range_look_or_lwir=tgt_seen / tgt_n, targets_alerted_at_return=tgt_alert / tgt_n,
                            ece_seen_cues=ece(seen_p, seen_y) if seen_p else None, seen_cues=len(seen_p))
    bars = dict(event_recall_lb95_ge_0_90=res['pooled_cnn']['event_recall_lb95'] >= .90,
                per_class_f1_ge_0_70={k: v['f1'] >= .70 for k, v in res['classes'].items()},
                ece_le_0_05=res['pooled_cnn']['ece'] <= .05,
                false_alerts_ub95_le_0_10_per_hour=None if 'flown' not in res else res['flown']['false_alerts_per_mission_hour_ub95'] <= .10)
    res['bars'] = bars
    Path(a.out).write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
