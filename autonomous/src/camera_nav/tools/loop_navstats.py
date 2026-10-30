"""Summarise an oa.loop camera-arm run: nav error vs truth, landmarks, modes; compare with a truth-arm run."""
import json, sys
import numpy as np
run = sys.argv[1]; ref = sys.argv[2] if len(sys.argv) > 2 else None
T = [json.loads(l) for l in open(f'{run}/trajectory.jsonl')]
T = [r for r in T if 'pos_err' in r and abs(r['t']*10 % 10) < 1e-6]
tmax = T[-1]['t']
a = {k: np.array([r[k] if r[k] is not None else np.nan for r in T], float) for k in ('t', 'pos_err', 'att_err', 'vel_err', 'sig_pos', 'n_acc', 'lost', 'since_update_s')}
pct = lambda x, q: float(np.nanpercentile(x, q))
print(f'frames {len(T)}  t_end {tmax}')
print(f'pos err m: median {pct(a["pos_err"],50):.3f} p95 {pct(a["pos_err"],95):.3f} max {np.nanmax(a["pos_err"]):.3f}')
print(f'att err mrad: median {pct(a["att_err"],50)*1e3:.2f} p95 {pct(a["att_err"],95)*1e3:.2f} max {np.nanmax(a["att_err"])*1e3:.2f}')
print(f'vel err mm/s: median {pct(a["vel_err"],50)*1e3:.2f} p95 {pct(a["vel_err"],95)*1e3:.2f}')
print(f'sigma_pos norm m: median {pct(a["sig_pos"],50):.3f} max {np.nanmax(a["sig_pos"]):.3f}; err/sigma>3 frames: {int(np.sum(a["pos_err"] > 3*a["sig_pos"]))}')
print(f'accepted landmarks/frame: median {pct(a["n_acc"],50):.0f} p5 {pct(a["n_acc"],5):.0f} min {np.nanmin(a["n_acc"]):.0f}; frames with 0: {int(np.sum(a["n_acc"]==0))}; lost frames {int(np.nansum(a["lost"]))}')
modes = {}
for r in T: modes[r['mode']] = modes.get(r['mode'], 0) + 1
print('mode frames', modes)
ev = [json.loads(l) for l in open(f'{run}/events.jsonl')]
print('mode transitions', [(e['t'], e['old'], e['new']) for e in ev if e.get('event') == 'mode'][:40], 'n=', sum(e.get('event') == 'mode' for e in ev))
D = [json.loads(l) for l in open(f'{run}/decisions.jsonl')]; C = [json.loads(l) for l in open(f'{run}/captures.jsonl')]
print('decisions', [(d['control_tick'], d['action']) for d in D][:200])
print('captures', [(c['t'], c['view_id']) for c in C])
if ref:
    RD = [json.loads(l) for l in open(f'{ref}/decisions.jsonl')]; RC = [json.loads(l) for l in open(f'{ref}/captures.jsonl')]
    RD = [d for d in RD if d['control_tick'] <= tmax*10]; RC = [c for c in RC if c['t'] <= tmax]
    print('truth-arm same window: decisions', [(d['control_tick'], d['action']) for d in RD]); print('truth-arm captures', [(c['t'], c['view_id']) for c in RC])
    ra = [d['action'] for d in RD]; ca = [d['action'] for d in D]
    k = next((i for i, (x, y) in enumerate(zip(ra, ca)) if x != y), min(len(ra), len(ca)))
    print(f'identical action prefix: {k} of {len(ra)} truth-arm / {len(ca)} camera-arm decisions')
