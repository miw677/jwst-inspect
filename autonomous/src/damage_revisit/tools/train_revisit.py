"""Stage 3 revisit environment, scripted baselines and PPO training (plan M3).

  python tools/train_revisit.py train <legs.npz> <travel.json> <out_dir> --seed 50 [--iters 400] [--detector <cue_table.json> <looks.json> <targets.json> <decoys.json>]
  python tools/train_revisit.py eval  <legs.npz> <travel.json> <out.json> <policy.pt>... [--episodes 4000] [--detector ...]

Environment (one episode = the revisit window after the coverage mission):
  start: a coverage end position (flown); time left T ~ U(1200, 2400) s (about a 30-minute inspection window).
  candidates: the 15 revisitable damage targets + 15 healthy decoys (train decoys D000-D027, test D028-D039).
  cue: Stage 2 detector stand-in, equal-prior posterior of a Gaussian score with separation set by AUC ~ U(0.6, 0.95)
       per episode; tears carry the wide-LWIR survey flag (cue 0.97: resolved during coverage on every audited
       flight, plan M1). The policy never sees health, family or AUC.
       With --detector the cue is instead the Stage 2 detector's: each candidate draws a coverage look (range bin and
       LWIR flag) from the flown coverage missions (tools/looks.py) and a score from the detector's out-of-fold pool
       for that site or healthy region and bin (tools/detector.py), exactly as dmg/detect.py does in a mission.
  step: fly to a candidate (travel model from flown legs: t = a + b * shell-route path), dwell and capture;
        a damaged target is confirmed with probability p_confirm (flown camera-arm rate), a decoy never is.
  constraint: a candidate is allowed only if its leg + 1.2 x its return leg fits in the time left (20 % reserve).
  reward: +1 per confirmed damage (a 'confirmed actionable anomaly event').
Baselines: S1 nearest-first (all cued candidates), S2 nearest-first with cue >= tau (tau tuned on train episodes),
S3 greedy cue per second. Splits: starts and decoys are split train/test; AUC grid at evaluation.
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dmg.policy import RESERVE, RevisitNet, features  # noqa: E402

N_DECOY_EP = 15
TEAR_CUE = 0.97


def detector_pool(table_json, looks_json, targets_json, decoys_json, m=4096, seed=0):
    """(n_candidates, m) cue samples per legs node (targets then decoys, legs.npz order), as dmg/detect.py draws them."""
    from dmg import detect as D
    table = json.loads(Path(table_json).read_text()); looks = json.loads(Path(looks_json).read_text())['per_key']
    nodes = json.loads(Path(targets_json).read_text()) + json.loads(Path(decoys_json).read_text())
    rng = np.random.default_rng(seed); out = np.zeros((len(nodes), m))
    for j, c in enumerate(nodes):
        L = looks[c['key']]; dmg = c['key'] in table['site']
        region = c.get('region') or D.REGION.get(c.get('family'), 'sunshield')
        for i, k in enumerate(rng.integers(0, len(L), m)):
            b, lw = L[k]
            pool = (table['site'][c['key']] if dmg else table['healthy'][region]).get(b) if b != 'unseen' else None
            cue = float(rng.choice(pool)) if pool else D.UNSEEN_CUE
            out[j, i] = max(cue, D.TEAR_LWIR_CUE) if lw else cue
    return out


class Env:
    def __init__(self, legs, travel, split, rng, cue_pool=None):
        z = np.load(legs); self.D = z['D']; self.nt = int(z['n_targets']); self.nn = self.D.shape[1]; self.home = self.nn - 1
        self.nd = self.nn - 1 - self.nt; starts = np.arange(self.nn, self.D.shape[0])
        cut_s = max(1, int(.6 * len(starts))); cut_d = int(.7 * self.nd)
        self.starts = starts[:cut_s] if split == 'train' else starts[cut_s:]
        self.decoys = np.arange(self.nt, self.nt + cut_d) if split == 'train' else np.arange(self.nt + cut_d, self.nt + self.nd)
        self.a, self.b, self.pc = travel['a'], travel['b'], travel['p_confirm']
        self.tear = np.array(travel['tear_mask'], bool); self.rng = rng; self.cue_pool = cue_pool

    def reset(self, B, auc=None, T=None):
        r = self.rng; K = self.nt + N_DECOY_EP
        self.B = B; self.cur = r.choice(self.starts, B)
        self.nodes = np.stack([np.r_[np.arange(self.nt), r.choice(self.decoys, N_DECOY_EP, replace=False)] for _ in range(B)])
        self.y = np.zeros((B, K), bool); self.y[:, :self.nt] = True
        auc = r.uniform(.6, .95, B) if auc is None else np.full(B, auc)
        mu = math.sqrt(2) * np.array([_ppf(a) for a in auc])
        zz = r.normal(size=(B, K)) + mu[:, None] * self.y
        self.cue = 1 / (1 + np.exp(-(mu[:, None] * zz - mu[:, None] ** 2 / 2)))
        self.cue[:, :self.nt][:, self.tear] = TEAR_CUE
        if self.cue_pool is not None:
            self.cue = self.cue_pool[self.nodes, r.integers(0, self.cue_pool.shape[1], self.nodes.shape)]
        self.t_left = r.uniform(1200, 2400, B) if T is None else np.full(B, float(T))
        self.visited = np.zeros((B, K), bool); self.done = np.zeros(B, bool); self.confirmed = np.zeros(B)
        return self.obs()

    def legs_now(self):
        t_go = self.a + self.b * self.D[self.cur[:, None], self.nodes]
        t_back = self.a + self.b * self.D[self.nodes, self.home]
        return t_go, t_back

    def obs(self):
        t_go, t_back = self.legs_now()
        mask = (~self.visited) & (t_go + RESERVE * t_back <= self.t_left[:, None]) & (~self.done[:, None])
        cand, glob = features(self.cue, t_go, t_back, self.t_left, np.zeros(self.B))
        self.mask, self.t_go = mask, t_go
        return cand, glob, mask

    def step(self, act):
        """act: (B,) candidate index or K for STOP. Returns reward (B,)."""
        K = self.nodes.shape[1]; rew = np.zeros(self.B); idx = np.arange(self.B)
        stop = (act == K) | self.done | ~self.mask.any(1)
        go = ~stop
        a = np.where(go, act, 0)
        self.t_left = np.where(go, self.t_left - self.t_go[idx, a], self.t_left)
        hit = go & self.y[idx, a] & (self.rng.random(self.B) < self.pc)
        rew[hit] = 1.0; self.confirmed += rew
        self.visited[idx[go], a[go]] = True
        self.cur = np.where(go, self.nodes[idx, a], self.cur)
        self.done |= stop
        return rew


def _ppf(p):
    from statistics import NormalDist
    return NormalDist().inv_cdf(p)


# ---- scripted baselines ---------------------------------------------------------------------------------------
def act_nearest(env, tau=-1.0):
    t = np.where(env.mask & (env.cue >= tau), env.t_go, np.inf)
    a = t.argmin(1); a[~np.isfinite(t.min(1))] = env.nodes.shape[1]
    return a


def act_ratio(env):
    s = np.where(env.mask, env.cue / np.maximum(env.t_go, 1.0), -np.inf)
    a = s.argmax(1); a[~np.isfinite(s.max(1))] = env.nodes.shape[1]
    return a


def run(env, policy, B, seed, auc=None, T=None, device='cpu'):
    env.rng = np.random.default_rng(seed); env.reset(B, auc, T)
    for _ in range(env.nodes.shape[1] + 1):
        if env.done.all():
            break
        cand, glob, mask = env.obs()
        if not isinstance(policy, torch.nn.Module):
            a = policy(env)
        else:
            with torch.no_grad():
                lg, _ = policy(torch.from_numpy(cand).to(device), torch.from_numpy(glob).to(device), torch.from_numpy(mask).to(device))
            a = lg.argmax(1).cpu().numpy()
        env.step(a)
    return env.confirmed.copy()


# ---- PPO --------------------------------------------------------------------------------------------------------
def train(a):
    torch.manual_seed(a.seed); dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    travel = json.loads(Path(a.travel).read_text())
    pool = detector_pool(*a.detector, seed=a.seed) if a.detector else None
    env = Env(a.legs, travel, 'train', np.random.default_rng(a.seed), pool)
    net = RevisitNet(a.hidden).to(dev); opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); log = []
    for it in range(a.iters):
        cand, glob = env.reset(a.batch)[:2]
        buf = []
        for _ in range(env.nodes.shape[1] + 1):
            if env.done.all():
                break
            cand, glob, mask = env.obs()
            alive = ~env.done & mask.any(1)
            c, g, m = (torch.from_numpy(x).to(dev) for x in (cand, glob, mask))
            with torch.no_grad():
                lg, v = net(c, g, m)
            dist = torch.distributions.Categorical(logits=lg)
            act = dist.sample(); lp = dist.log_prob(act)
            r = env.step(act.cpu().numpy())
            buf.append((c, g, m, act, lp, v, torch.from_numpy(r).float().to(dev), torch.from_numpy(alive).to(dev)))
        # returns (episodic, gamma 1) and GAE
        T = len(buf); adv = [None] * T; ret = [None] * T; nxt_v = torch.zeros(a.batch, device=dev); gae = torch.zeros(a.batch, device=dev)
        for t in reversed(range(T)):
            c, g, m, act, lp, v, r, alive = buf[t]
            delta = r + nxt_v - v; gae = delta + a.lam * gae
            gae = gae * alive; adv[t] = gae; ret[t] = gae + v; nxt_v = v * alive
        C = torch.cat([b[0] for b in buf]); G = torch.cat([b[1] for b in buf]); M = torch.cat([b[2] for b in buf])
        A = torch.cat([b[3] for b in buf]); LP = torch.cat([b[4] for b in buf]); AL = torch.cat([b[7] for b in buf])
        ADV = torch.cat(adv); RET = torch.cat(ret)
        keep = AL.nonzero().squeeze(1); C, G, M, A, LP, ADV, RET = (x[keep] for x in (C, G, M, A, LP, ADV, RET))
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        for _ in range(a.epochs):
            perm = torch.randperm(len(A), device=dev)
            for i in range(0, len(A), a.minibatch):
                j = perm[i:i + a.minibatch]
                lg, v = net(C[j], G[j], M[j]); dist = torch.distributions.Categorical(logits=lg)
                ratio = torch.exp(dist.log_prob(A[j]) - LP[j])
                pl = -torch.min(ratio * ADV[j], ratio.clamp(1 - a.clip, 1 + a.clip) * ADV[j]).mean()
                loss = pl + .5 * ((v - RET[j]) ** 2).mean() - a.ent * dist.entropy().mean()
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), .5); opt.step()
        if it % 20 == 0 or it == a.iters - 1:
            net.eval(); ev = run(Env(a.legs, travel, 'train', None, pool), net, 2000, 10_000 + it, device=dev).mean(); net.train()
            log.append(dict(it=it, train_return=float(env.confirmed.mean()), greedy_eval=float(ev)))
            print(json.dumps(log[-1]), flush=True)
    sd = {k: v.cpu() for k, v in net.state_dict().items()}
    blob = json.dumps({k: v.numpy().round(6).tolist() for k, v in sd.items()}).encode()
    ck = dict(state_dict=sd, hidden=a.hidden, travel=dict(a=travel['a'], b=travel['b'], dv_a=travel.get('dv_a', 0), dv_b=travel.get('dv_b', 0)),
              seed=a.seed, args=vars(a), sha256=hashlib.sha256(blob).hexdigest(), log=log, cue='detector' if a.detector else 'auc')
    torch.save(ck, out / f'policy-seed{a.seed}.pt'); print('saved', out / f'policy-seed{a.seed}.pt', ck['sha256'][:16])


def evaluate(a):
    travel = json.loads(Path(a.travel).read_text()); res = {}
    pool_tr = detector_pool(*a.detector, seed=1) if a.detector else None
    pool_te = detector_pool(*a.detector, seed=2) if a.detector else None
    tr = Env(a.legs, travel, 'train', None, pool_tr)
    taus = [.2, .3, .4, .5, .6, .7, .8]
    tau_score = {t: run(tr, lambda e, t=t: act_nearest(e, t), 4000, 777).mean() for t in taus}
    tau = max(tau_score, key=tau_score.get)
    pols = dict(S1_nearest=lambda e: act_nearest(e), S2_threshold=lambda e: act_nearest(e, tau), S3_ratio=act_ratio)
    for p in a.policies:
        ck = torch.load(p, map_location='cpu', weights_only=False); net = RevisitNet(ck['hidden']); net.load_state_dict(ck['state_dict']); net.eval()
        pols[f"PPO_seed{ck['seed']}"] = net
    conds = ((dict(name='test_detector'), dict(name='test_T1800_detector', T=1800.)) if a.detector else
             (dict(name='test_mixed'), dict(name='test_auc0.70', auc=.70), dict(name='test_auc0.85', auc=.85), dict(name='test_T1800_auc0.80', auc=.80, T=1800.)))
    for cond in conds:
        te = Env(a.legs, travel, 'test', None, pool_te)
        scores = {k: run(te, pol, a.episodes, 4242, cond.get('auc'), cond.get('T')) for k, pol in pols.items()}
        res[cond['name']] = {k: dict(mean=float(v.mean()), sd=float(v.std())) for k, v in scores.items()}
        ppo = [k for k in scores if k.startswith('PPO')]
        if ppo:
            P = np.mean([scores[k] for k in ppo], 0)
            for base in ('S1_nearest', 'S2_threshold', 'S3_ratio'):
                d = P - scores[base]; rng = np.random.default_rng(1)
                bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(1000)]
                res[cond['name']][f'PPO_mean_vs_{base}'] = dict(diff=float(d.mean()), rel=float(d.mean() / max(scores[base].mean(), 1e-9)),
                                                                 ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
        print(cond['name'], json.dumps({k: round(v['mean'], 3) for k, v in res[cond['name']].items() if 'mean' in v}), flush=True)
    res['tau_tuned'] = tau; res['tau_scores_train'] = tau_score
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='cmd')
    t = sp.add_parser('train'); t.add_argument('legs'); t.add_argument('travel'); t.add_argument('out')
    t.add_argument('--seed', type=int, default=50); t.add_argument('--iters', type=int, default=400); t.add_argument('--batch', type=int, default=1024)
    t.add_argument('--hidden', type=int, default=64); t.add_argument('--lr', type=float, default=3e-4); t.add_argument('--epochs', type=int, default=4)
    t.add_argument('--minibatch', type=int, default=4096); t.add_argument('--clip', type=float, default=.2); t.add_argument('--ent', type=float, default=.01)
    t.add_argument('--lam', type=float, default=.95)
    t.add_argument('--detector', nargs=4, default=None, metavar=('CUE_TABLE', 'LOOKS', 'TARGETS', 'DECOYS'))
    e = sp.add_parser('eval'); e.add_argument('legs'); e.add_argument('travel'); e.add_argument('out'); e.add_argument('policies', nargs='*')
    e.add_argument('--episodes', type=int, default=4000)
    e.add_argument('--detector', nargs=4, default=None, metavar=('CUE_TABLE', 'LOOKS', 'TARGETS', 'DECOYS'))
    a = ap.parse_args()
    train(a) if a.cmd == 'train' else evaluate(a)
