"""Stage 3 environment across the pre-registered decoy draws, its delta-v-capped variant, and a replay of flown
missions (prereg/PREREG-v1.md sections 3-4).

  python tools/env_draws.py dvfit  <draws_dir> <travel.json> <out dv.json> <run_dir>...
  python tools/env_draws.py eval   <draws_dir> <travel.json> <cue_table.json> <targets.json> <out.json> <policy.pt>...
                                   [--episodes 4000] [--tau 0.2] [--dv dv.json] [--dv-budget 1.0]
  python tools/env_draws.py replay <draws_dir> <travel.json> <out.json> <policy.pt> --runs <run_dir>... [--tau 0.2]

The environment is tools/train_revisit.py's Env, unchanged, built on the draws' leg matrix (tools/decoy_draws.py
legs): the 15 targets plus one draw's decoys (every decoy a test decoy, 15 of them per episode), started from one
start set. Policies see what they see in flight (cue, leg times, time left). Episodes use common random numbers, so
every policy meets the same starts, decoys, cues and confirmation draws.

dvfit: revisit delta-v per leg, dv = c0 + c1 x L (shell-route metres), least squares over flown missions. Missions
logging dv_revisit_mps at each capture give per-leg rows; older ones give one row per mission (sum over legs + HOME).
eval --dv: the delta-v budget mask (leg dv + 1.2 x HOME dv <= dv left) on top of the time rule; the frozen policies
were trained without a budget and still see delta-v used = 0. eval --scripted-rule flight: S1/S2 decide with the
in-flight rule of dmg/choosers.py (no per-leg intercept), a sensitivity next to the pre-registered environment rule.
replay: each flown mission's own start, 30 candidates, flown Stage 2 cues and window, chooser rules as in flight
(dmg/choosers.py for S1/S2, dmg/policy.py for PPO); time advances by the travel model. Predicted confirmed = sum over
visited targets of that target's flown confirmation rate in the same arm.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train_revisit as TR  # noqa: E402
from dmg.choosers import S_PER_M  # noqa: E402
from dmg.policy import RESERVE, RevisitNet, features  # noqa: E402

DRAWS = ('K1', 'K2', 'K3', 'K4', 'K5')
REFS = ('W', 'R')


class Legs:
    def __init__(self, draws_dir):
        z = np.load(Path(draws_dir) / 'legs-draws.npz')
        self.D = z['D']; self.keys = [str(k) for k in z['keys']]; self.col = {k: i for i, k in enumerate(self.keys)}
        self.nt = int(z['n_targets']); self.starts = [str(s) for s in z['start_names']]

    def sub(self, node_keys, start_names):
        """D restricted to node_keys (+ HOME as the last column): rows nodes, HOME, then the starts."""
        cols = [self.col[k] for k in node_keys] + [self.col['HOME']]
        rows = cols + [len(self.keys) + self.starts.index(s) for s in start_names]
        return self.D[np.ix_(rows, cols)]


def draw_keys(draws_dir, name):
    return [d['key'] for d in json.loads((Path(draws_dir) / f'draw-{name}.json').read_text())]


def make_env(legs, travel, target_keys, decoy_keys, start_names, pool, dv=None):
    cls = DvEnv if dv else TR.Env
    e = cls.__new__(cls)
    e.D = legs.sub(target_keys + decoy_keys, start_names); e.nt = len(target_keys); e.nd = len(decoy_keys)
    e.nn = e.nt + e.nd + 1; e.home = e.nn - 1; e.starts = np.arange(e.nn, e.D.shape[0])
    e.decoys = np.arange(e.nt, e.nt + e.nd)
    e.a, e.b, e.pc = travel['a'], travel['b'], travel['p_confirm']; e.tear = np.array(travel['tear_mask'], bool)
    e.rng = None; e.cue_pool = pool
    if dv:
        e.dv0, e.dv1, e.dv_budget = dv['c0'], dv['c1'], dv['budget']
    return e


class DvEnv(TR.Env):
    """Env with a revisit delta-v budget and the 20 % reserve rule (prereg section 4)."""

    def reset(self, B, auc=None, T=None):
        self.dv_left = np.full(B, float(self.dv_budget))
        return super().reset(B, auc, T)

    def obs(self):
        cand, glob, mask = super().obs()
        L_go = self.D[self.cur[:, None], self.nodes]; L_back = self.D[self.nodes, self.home]
        self.dv_go = self.dv0 + self.dv1 * L_go
        mask = mask & (self.dv_go + RESERVE * (self.dv0 + self.dv1 * L_back) <= self.dv_left[:, None])
        self.mask = mask
        return cand, glob, mask

    def step(self, act):
        K = self.nodes.shape[1]; idx = np.arange(self.B)
        go = ~((act == K) | self.done | ~self.mask.any(1)); a = np.where(go, act, 0)
        self.dv_left = np.where(go, self.dv_left - self.dv_go[idx, a], self.dv_left)
        return super().step(act)


def act_flight(env, tau=-1.0):
    """S1/S2 with the in-flight feasibility rule of dmg/choosers.py: S_PER_M x (leg + 1.2 x HOME leg) <= time left."""
    L_go = env.D[env.cur[:, None], env.nodes]; L_back = env.D[env.nodes, env.home]
    ok = ~env.visited & ~env.done[:, None] & (S_PER_M * (L_go + RESERVE * L_back) <= env.t_left[:, None]) & (env.cue >= tau)
    if hasattr(env, 'dv_left'):
        ok &= env.dv0 + env.dv1 * L_go + RESERVE * (env.dv0 + env.dv1 * L_back) <= env.dv_left[:, None]
    a = np.where(ok, L_go, np.inf).argmin(1); a[~ok.any(1)] = env.nodes.shape[1]
    env.mask = env.mask | ok          # the flight rule may allow a leg the environment's rule does not
    return a


def load_ppo(paths):
    out = {}
    for p in paths:
        ck = torch.load(p, map_location='cpu', weights_only=False); net = RevisitNet(ck['hidden'])
        net.load_state_dict(ck['state_dict']); net.eval(); out[f"PPO_seed{ck['seed']}"] = net
    return out


def boot_gain(p, s, n=2000, seed=1):
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(p), (n, len(p)))
    g = p[idx].mean(1) / np.maximum(s[idx].mean(1), 1e-9) - 1
    return dict(gain=float(p.mean() / max(s.mean(), 1e-9) - 1), diff=float((p - s).mean()),
                ci95=[float(np.percentile(g, 2.5)), float(np.percentile(g, 97.5))])


def evaluate(a):
    legs = Legs(a.draws_dir); travel = json.loads(Path(a.travel).read_text())
    targets = json.loads(Path(a.targets).read_text()); tkeys = [t['key'] for t in targets]
    looks = json.loads((Path(a.draws_dir) / 'looks.json').read_text())
    # cue pool for every node, as train_revisit.detector_pool draws it (seed 2 = its test pool)
    tmp = Path(a.draws_dir) / 'all-decoys.json'
    lk = Path(a.draws_dir) / '.looks-pool.json'; lk.write_text(json.dumps(dict(per_key=looks['per_key'])))
    pool_all = TR.detector_pool(a.cue_table, str(lk), a.targets, str(tmp), seed=2); lk.unlink()
    allkeys = tkeys + [d['key'] for d in json.loads(tmp.read_text())]; prow = {k: i for i, k in enumerate(allkeys)}
    start_sets = dict(truth=['truthA', 'truthB'], camera=[f'cam{i}' for i in (6, 7, 8, 9)])
    dv = None
    if a.dv:
        dv = dict(json.loads(Path(a.dv).read_text())['fit'], budget=a.dv_budget)
    if a.scripted_rule == 'flight':
        pols = dict(S1_nearest=lambda e: act_flight(e), S2_threshold=lambda e: act_flight(e, a.tau), S3_ratio=TR.act_ratio)
    else:
        pols = dict(S1_nearest=lambda e: TR.act_nearest(e), S2_threshold=lambda e: TR.act_nearest(e, a.tau), S3_ratio=TR.act_ratio)
    pols.update(load_ppo(a.policies)); ppo = [k for k in pols if k.startswith('PPO')]
    windows = [('T1800', 1800.), ('Tmixed', None)] if not dv else [('T1800_dv%.1f' % a.dv_budget, 1800.)]
    res = dict(tau=a.tau, episodes=a.episodes, dv=dv, scripted_rule=a.scripted_rule, draws={})
    for name in DRAWS + REFS:
        dk = draw_keys(a.draws_dir, name); pool = pool_all[[prow[k] for k in tkeys + dk]]
        res['draws'][name] = {}
        for sname, snames in start_sets.items():
            env = make_env(legs, travel, tkeys, dk, snames, pool, dv)
            for wname, T in windows:
                sc = {k: TR.run(env, pol, a.episodes, 4242, None, T) for k, pol in pols.items()}
                P = np.mean([sc[k] for k in ppo], 0)
                row = {k: float(v.mean()) for k, v in sc.items()}; row['PPO_mean'] = float(P.mean())
                for base in ('S1_nearest', 'S2_threshold', 'S3_ratio'):
                    row[f'gain_vs_{base}'] = boot_gain(P, sc[base])
                row['per_seed_gain_vs_S1'] = {k: float(sc[k].mean() / sc['S1_nearest'].mean() - 1) for k in ppo}
                res['draws'][name][f'{sname}/{wname}'] = row
                print(name, sname, wname, {k: round(v, 2) for k, v in row.items() if isinstance(v, float)},
                      'vs S1 %+.1f%% [%+.1f, %+.1f]' % (100 * row['gain_vs_S1_nearest']['gain'], *[100 * x for x in row['gain_vs_S1_nearest']['ci95']]),
                      'vs S2 %+.1f%% [%+.1f, %+.1f]' % (100 * row['gain_vs_S2_threshold']['gain'], *[100 * x for x in row['gain_vs_S2_threshold']['ci95']]), flush=True)
    summ = {}
    for cond in res['draws']['K1']:
        for base in ('S1_nearest', 'S2_threshold'):
            g = [res['draws'][d][cond][f'gain_vs_{base}']['gain'] for d in DRAWS]
            lo = [res['draws'][d][cond][f'gain_vs_{base}']['ci95'][0] for d in DRAWS]
            summ[f'{cond}/vs_{base}'] = dict(mean=float(np.mean(g)), min=float(np.min(g)), max=float(np.max(g)),
                                             draws_with_ci_above_0=int(sum(x > 0 for x in lo)),
                                             draws_meeting_bar=int(sum(x >= .10 and l > 0 for x, l in zip(g, lo))))
    res['across_K'] = summ
    Path(a.out).write_text(json.dumps(res, indent=1))
    for k, v in summ.items():
        print('across K1-K5', k, {kk: round(vv, 3) if isinstance(vv, float) else vv for kk, vv in v.items()})


# ---- flown missions -----------------------------------------------------------------------------------------------
def flown(rd):
    if not (rd / 'score.json').exists():          # still flying
        return None
    s = json.loads((rd / 'score.json').read_text()); r = s.get('revisit') or {}
    if not r.get('started_s') or not r.get('stage2_cues'):
        return None
    cfg = json.loads((rd / 'config.json').read_text())
    ev = [json.loads(x) for x in open(rd / 'events.jsonl') if x.strip()]
    st = next(e for e in ev if e.get('event') == 'revisit_start')
    seq = [e['key'] for e in ev if e.get('event') == 'revisit_target']
    return dict(name=rd.name, arm=s['arm'], chooser=cfg['chooser'], cues=r['stage2_cues'], window=st['budget_end_s'] - st['t'],
                seq=seq, results=r['results'], confirmed=sum(x['outcome'] == 'confirmed' for x in r['results']),
                dv=s.get('delta_v_mps', {}).get('revisit', 0.0), events=ev)


def prefix_for(name):
    return 'R-' if name[:2] in ('e3', 'd3') else 'W-'


def start_for(f, legs):
    """Start point name in the leg matrix: the mission's own revisit start, else (first flights, no trajectory kept)
    the truth arm's start by revisit time (coverage ends in one of two places)."""
    if f['name'] in legs.starts:
        return f['name']
    if f['arm'] == 'truth':
        t0 = next(e['t'] for e in f['events'] if e.get('event') == 'revisit_start')
        return 'truthA' if t0 < 5500 else 'truthB'
    return None


def node_keys(f):
    p = prefix_for(f['name'])
    return [c['key'] if c['key'].startswith('A') else p + c['key'] for c in f['cues']]


def replay_one(Dsub, cue, T, a, b, chooser, net=None, tau=0.2):
    K = len(cue); home = K; cur = K + 1; t_left = float(T); visited = np.zeros(K, bool); seq = []
    while True:
        L_go = Dsub[cur, :K]; L_back = Dsub[:K, home]; t_go = a + b * L_go; t_back = a + b * L_back
        if chooser in ('S1', 'S2'):
            ok = ~visited & (S_PER_M * (L_go + RESERVE * L_back) <= t_left)
            if chooser == 'S2':
                ok &= cue >= tau
            if not ok.any():
                break
            k = int(np.argmin(np.where(ok, L_go, np.inf)))
        else:
            mask = ~visited & (t_go + RESERVE * t_back <= t_left)
            if not mask.any():
                break
            cand, glob = features(cue, t_go, t_back, t_left, 0.0)
            with torch.no_grad():
                lg, _ = net(torch.from_numpy(cand)[None], torch.from_numpy(glob)[None], torch.from_numpy(mask)[None])
            k = int(torch.argmax(lg[0]))
            if k == K:
                break
        seq.append(k); visited[k] = True; t_left -= t_go[k]; cur = k
    return seq


def replay(a):
    legs = Legs(a.draws_dir); travel = json.loads(Path(a.travel).read_text())
    nets = load_ppo(a.policy)
    F = [f for f in (flown(Path(r)) for r in a.runs) if f is not None]
    rate = {}
    for arm in ('truth', 'camera'):
        att, ok = {}, {}
        for f in F:
            if f['arm'] != arm:
                continue
            for x in f['results']:
                if x['key'].startswith('A') and x['outcome'] != 'dropped_backoff':
                    att[x['key']] = att.get(x['key'], 0) + 1; ok[x['key']] = ok.get(x['key'], 0) + (x['outcome'] == 'confirmed')
        rate[arm] = {k: ok[k] / att[k] for k in att}
    rows = []
    for f in F:
        s = start_for(f, legs)
        if s is None:
            continue
        keys = node_keys(f); Dsub = legs.sub(keys, [s]); cue = np.array([c['cue'] for c in f['cues']], float)
        ch = f['chooser']; kind = 'S1' if ch == 'nearest' else 'S2' if ch.startswith('threshold') else 'PPO'
        tau = float(ch.split(':')[1]) if kind == 'S2' else a.tau
        net = None
        if kind == 'PPO':
            seed = int(Path(ch.split(':', 1)[1]).stem.replace('policy-seed', '')); net = nets[f'PPO_seed{seed}']
        seq = replay_one(Dsub, cue, f['window'], travel['a'], travel['b'], kind, net, tau)
        pk = [keys[i] for i in seq]; fk = [k if k.startswith('A') else prefix_for(f['name']) + k for k in f['seq']]
        pred = sum(rate[f['arm']].get(k, travel['p_confirm']) for k in pk if k.startswith('A'))
        same = 0
        for x, y in zip(pk, fk):
            if x != y:
                break
            same += 1
        rows.append(dict(name=f['name'], arm=f['arm'], chooser=kind, start=s, flown_confirmed=f['confirmed'], pred_confirmed=round(pred, 3),
                         flown_attempts=len(fk), pred_attempts=len(pk), flown_decoys=sum(not k.startswith('A') for k in fk),
                         pred_decoys=sum(not k.startswith('A') for k in pk), same_prefix=same, flown_seq=fk, pred_seq=pk))
    out = dict(rate=rate, missions=rows, sets={})
    for setname in sorted({r['name'].split('-')[0] for r in rows}):
        R = [r for r in rows if r['name'].split('-')[0] == setname]
        by = {}
        for r in R:
            by.setdefault(r['chooser'], {})[r['name'].split('-', 2)[2]] = r
        summ = dict(n={k: len(v) for k, v in by.items()},
                    mae_confirmed={k: float(np.mean([abs(r['pred_confirmed'] - r['flown_confirmed']) for r in v.values()])) for k, v in by.items()},
                    exact_sequence={k: int(sum(r['same_prefix'] == len(r['flown_seq']) == len(r['pred_seq']) for r in v.values())) for k, v in by.items()})
        for base in ('S1', 'S2'):
            if 'PPO' in by and base in by:
                common = sorted(set(by['PPO']) & set(by[base]))
                fp = sum(by['PPO'][s]['flown_confirmed'] for s in common); fb = sum(by[base][s]['flown_confirmed'] for s in common)
                pp = sum(by['PPO'][s]['pred_confirmed'] for s in common); pb = sum(by[base][s]['pred_confirmed'] for s in common)
                summ[f'PPO_vs_{base}'] = dict(n=len(common), flown_gain=fp / max(fb, 1e-9) - 1, pred_gain=pp / max(pb, 1e-9) - 1)
        out['sets'][setname] = summ
        print(setname, json.dumps(summ))
    Path(a.out).write_text(json.dumps(out, indent=1))


def dvfit(a):
    legs = Legs(a.draws_dir); X, y = [], []; per_leg = 0
    for r in a.runs:
        f = flown(Path(r))
        if f is None:
            continue
        s = start_for(f, legs)
        if s is None:
            continue
        keys = node_keys(f); kidx = {k: i for i, k in enumerate(keys)}
        Dsub = legs.sub(keys, [s]); K = len(keys); cur = K + 1
        fk = [k if k.startswith('A') else prefix_for(f['name']) + k for k in f['seq']]
        caps = [e for e in f['events'] if e.get('event') == 'revisit_capture']
        if caps and all('dv_revisit_mps' in e for e in caps):
            prev_dv = 0.0
            for k, e in zip(fk, caps):
                j = kidx[k]; X.append([1.0, Dsub[cur, j]]); y.append(e['dv_revisit_mps'] - prev_dv); prev_dv = e['dv_revisit_mps']; cur = j
                per_leg += 1
            continue
        Ls = []
        for k in fk[:len(f['results'])]:
            j = kidx[k]; Ls.append(Dsub[cur, j]); cur = j
        Ls.append(Dsub[cur, K])                       # home leg
        X.append([len(Ls), sum(Ls)]); y.append(f['dv'])
    X, y = np.array(X), np.array(y)
    (c0, c1), *_ = np.linalg.lstsq(X, y, rcond=None); res = y - X @ np.array([c0, c1])
    out = dict(fit=dict(c0=float(c0), c1=float(c1)), rows=len(y), per_leg_rows=per_leg, resid_sd=float(res.std()),
               model='dv = c0 + c1 * L per leg (m/s, L shell-route metres); per-mission rows sum over legs incl. HOME',
               typical=dict(leg_10m=float(c0 + 10 * c1), leg_30m=float(c0 + 30 * c1)))
    Path(a.out).write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('dvfit'); p.add_argument('draws_dir'); p.add_argument('travel'); p.add_argument('out'); p.add_argument('runs', nargs='+')
    p = sp.add_parser('eval')
    for k in ('draws_dir', 'travel', 'cue_table', 'targets', 'out'):
        p.add_argument(k)
    p.add_argument('policies', nargs='+'); p.add_argument('--episodes', type=int, default=4000); p.add_argument('--tau', type=float, default=.2)
    p.add_argument('--dv', default=None); p.add_argument('--dv-budget', type=float, default=1.0)
    p.add_argument('--scripted-rule', choices=('env', 'flight'), default='env',
                   help='S1/S2 feasibility: the environment rule (pre-registered) or the in-flight rule (sensitivity)')
    p = sp.add_parser('replay'); p.add_argument('draws_dir'); p.add_argument('travel'); p.add_argument('out'); p.add_argument('policy', nargs='+')
    p.add_argument('--runs', nargs='+', required=True); p.add_argument('--tau', type=float, default=.2)
    a = ap.parse_args()
    dict(dvfit=dvfit, eval=evaluate, replay=replay)[a.cmd](a)
