"""L1 and L2 tables (configs/study/PREREGISTRATION.md, Level 1 and Level 2), written before the L1 PT and L2 results.

Inputs (the layout of the archived study; every part is optional and skipped when missing):
  <eval_dir>/l1-<det>.jsonl       tools/eval_detectors.py on --data FAST=<fast L1> --data PT=<pt L1>, split FINAL
  <eval_dir>/pt2048-<det>.jsonl   the same detector on --data PT2048=<PT2048 frames>
  <pt2048_src>/picked.json        tools/pick_pt2048.py (hard / easy keys)
  <l1r_dir>/<renderer>-<det>-<start>/summary.json   tools/l1_replay.py
  <l2_dir>/<start>/summary.json   tools/l2_replay.py
Reported per set (headline final001-019, final000, all 20); descriptive only, no frame-independence claims:
  * 2x2 cells: consensus-ready fraction (>= 6 correct), correct per frame, recall at 8 px, wrong and false positives
    per frame, median pixel error of correct landmarks;
  * primary contrast: on PT images, consensus-ready fraction PT-trained minus FAST-trained, per seed (m1, m2);
  * R2P perception gap per detector: FAST images minus PT images;
  * PT2048 sensitivity: consensus-ready on the same 200 frames at PT128 and PT2048, hard and easy;
  * L1 navigation replay per renderer x detector; L2 changed proposals vs truth and FAST vs PT per detector.

Usage: python tools/l1_l2_tables.py --eval /root/l1/eval --pt2048 /root/l1/pt2048-src --l1r /root/l1r --l2 /root/l2
          [--out tables.json]
"""
import argparse
import json
from pathlib import Path

import numpy as np

DETS = ['dr-v2', 'fl-v1', 'fast-m1', 'fast-m2', 'pt-m1', 'pt-m2']
STARTS = [f'final{i:03d}' for i in range(20)]
SETS = {'headline final001-019': set(STARTS[1:]), 'final000': {'final000'}, 'all 20': set(STARTS)}


def start_of(key):
    return key.split('/')[-1].split('-t')[0]


def cell(rows):
    px = [x for r in rows for x in r['px_correct']]
    return dict(frames=len(rows), consensus_ready=float(np.mean([r['consensus_ready'] for r in rows])),
                correct_per_frame=float(np.mean([r['n_correct'] for r in rows])),
                recall_8px=sum(r['n_correct'] for r in rows) / max(1, sum(r['n_vis'] for r in rows)),
                wrong_per_frame=float(np.mean([r['n_wrong'] for r in rows])),
                fp_per_frame=float(np.mean([r['n_fp'] for r in rows])),
                px_median_correct=float(np.median(px)) if px else None)


def load_eval(path):
    rows = {}
    for r in map(json.loads, open(path)):
        rows.setdefault(r['data'], []).append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval'); ap.add_argument('--pt2048'); ap.add_argument('--l1r'); ap.add_argument('--l2'); ap.add_argument('--out')
    a = ap.parse_args(); res = {}

    if a.eval:
        E = {d: load_eval(Path(a.eval) / f'l1-{d}.jsonl') for d in DETS if (Path(a.eval) / f'l1-{d}.jsonl').exists()}
        for name, S in SETS.items():
            cells = {d: {data: cell([r for r in rows if start_of(r['key']) in S]) for data, rows in E[d].items()} for d in E}
            prim = {f'm{k}': cells[f'pt-m{k}']['PT']['consensus_ready'] - cells[f'fast-m{k}']['PT']['consensus_ready']
                    for k in (1, 2) if f'pt-m{k}' in cells and f'fast-m{k}' in cells}
            gap = {d: {m: (None if c['FAST'][m] is None or c['PT'][m] is None else c['FAST'][m] - c['PT'][m])
                       for m in c['FAST'] if m != 'frames'} for d, c in cells.items() if 'FAST' in c and 'PT' in c}
            res[f'L1 {name}'] = dict(cells=cells, primary_contrast_pt_minus_fast_trained_on_PT=prim,
                                     primary_mean=float(np.mean(list(prim.values()))) if prim else None, r2p_gap_fast_minus_pt=gap)
            print(f'\nL1 2x2, {name}: consensus-ready fraction (correct/frame, recall, px median)')
            for d, c in cells.items():
                print(f'  {d:>8}: ' + '  '.join(f'{data} {v["consensus_ready"]:.3f} ({v["correct_per_frame"]:.1f}, {v["recall_8px"]:.3f}, '
                                                 f'{v["px_median_correct"] or float("nan"):.2f}) n={v["frames"]}' for data, v in c.items()))
            print('  primary contrast (on PT, PT-trained - FAST-trained): ' + ', '.join(f'{k} {v:+.3f}' for k, v in prim.items()))
            print('  R2P gap (FAST - PT, consensus-ready): ' + ', '.join(f'{d} {g["consensus_ready"]:+.3f}' for d, g in gap.items()))

    if a.eval and a.pt2048 and (Path(a.pt2048) / 'picked.json').exists():
        pick = json.loads((Path(a.pt2048) / 'picked.json').read_text()); out = {}
        for d in DETS:
            f = Path(a.eval) / f'pt2048-{d}.jsonl'
            if not f.exists() or d not in E:
                continue
            hi = {r['key']: r for r in map(json.loads, open(f))}; lo = {r['key']: r for r in E[d]['PT']}
            out[d] = {cls: dict(n=len(keys), pt128=float(np.mean([lo[k]['consensus_ready'] for k in keys])),
                                pt2048=float(np.mean([hi[k]['consensus_ready'] for k in keys if k in hi])),
                                n_pt2048=sum(k in hi for k in keys),
                                agree=float(np.mean([lo[k]['consensus_ready'] == hi[k]['consensus_ready'] for k in keys if k in hi])))
                      for cls, keys in (('hard', pick['hard']), ('easy', pick['easy']))}
        res['PT2048 sensitivity'] = dict(pool=pick.get('pool'), cells=out)
        print('\nPT2048 sensitivity: consensus-ready PT128 -> PT2048 (agreement)')
        for d, c in out.items():
            print(f'  {d:>8}: ' + '  '.join(f'{cls} {v["pt128"]:.2f} -> {v["pt2048"]:.2f} ({v["agree"]:.2f}, n={v["n_pt2048"]})' for cls, v in c.items()))

    if a.l1r:
        out = {}
        for name, S in SETS.items():
            for rnd in ('fast', 'pt'):
                for d in DETS:
                    ss = [json.loads(p.read_text()) for p in (Path(a.l1r) / f'{rnd}-{d}-{s}' / 'summary.json' for s in sorted(S)) if p.exists()]
                    if ss:
                        out.setdefault(name, {})[f'{rnd}-{d}'] = dict(
                            starts=len(ss), err_median_of_medians_m=float(np.median([x['pos_err_median_m'] for x in ss])),
                            err_max_m=float(max(x['pos_err_max_m'] for x in ss)),
                            frac_valid_mean=float(np.mean([x['frac_valid'] for x in ss])),
                            frac_lost_mean=float(np.mean([x['frac_lost'] for x in ss])),
                            dangerous_while_valid=int(sum(x['dangerous_while_valid'] for x in ss)),
                            frames=int(sum(x['frames'] for x in ss)))
        res['L1 navigation replay'] = out
        for name, o in out.items():
            print(f'\nL1 navigation replay, {name}: median err (max), valid fraction, lost fraction, dangerous while valid')
            for k, v in o.items():
                print(f'  {k:>13}: {v["err_median_of_medians_m"]:.3f} ({v["err_max_m"]:.3f}) m, {v["frac_valid_mean"]:.3f}, '
                      f'{v["frac_lost_mean"]:.3f}, {v["dangerous_while_valid"]} of {v["frames"]} frames, {v["starts"]} starts')

    if a.l2:
        L = {s: json.loads((Path(a.l2) / s / 'summary.json').read_text()) for s in STARTS if (Path(a.l2) / s / 'summary.json').exists()}
        out = {}
        for name, S in SETS.items():
            ss = [L[s] for s in sorted(S) if s in L]
            if not ss:
                continue
            arms = sorted({k for x in ss for k in x['arms']})
            o = dict(starts=len(ss), decisions=sum(x['decisions'] for x in ss),
                     refly_matches_recorded=sum(bool(x['refly_matches_recorded']) for x in ss),
                     changed_vs_truth={k: sum(x['arms'][k]['changed_vs_truth'] for x in ss if k in x['arms']) for k in arms},
                     invalid_estimate={k: sum(x['arms'][k]['invalid_estimate'] for x in ss if k in x['arms']) for k in arms},
                     fast_vs_pt={d: sum(x['pairs'].get(f'fast-{d}|pt-{d}', 0) for x in ss) for d in DETS})
            out[name] = o
            print(f'\nL2 decision replay, {name}: {o["decisions"]} decisions, re-fly matched the recorded mission on '
                  f'{o["refly_matches_recorded"]}/{o["starts"]} starts')
            for d in DETS:
                print(f'  {d:>8}: changed vs truth FAST {o["changed_vs_truth"].get("fast-" + d)}, PT {o["changed_vs_truth"].get("pt-" + d)}; '
                      f'FAST vs PT {o["fast_vs_pt"][d]}; invalid estimate FAST {o["invalid_estimate"].get("fast-" + d)}, '
                      f'PT {o["invalid_estimate"].get("pt-" + d)}')
        res['L2 decision replay'] = out

    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
