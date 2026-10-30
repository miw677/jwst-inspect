"""Stage 3 learned revisit decision: features, network, and the in-flight chooser.

The chooser picks the next candidate (or STOP = go home) from what the vehicle may know:
  per candidate  cue score (Stage 2 detector stand-in, or wide-LWIR flag), travel time to it, travel time from it
                 to HOME, all normalised by the time left;
  global         time left, delta-v used.
Never truth (health, family, observability). The same feature code runs in the training environment
(tools/train_revisit.py) and in flight (LearnedChooser), so a trained policy flies unchanged.
"""
import numpy as np
import torch
import torch.nn as nn

T_SCALE = 2400.0          # s, feature scale for time left
RESERVE = 1.2             # 20 % return reserve: a target is allowed only if leg + return*1.2 fits in the time left


def leg_time(path_m, a, b):
    """Travel model fitted on flown revisit legs: seconds for a shell-route path of path_m metres."""
    return a + b * np.asarray(path_m)


def features(cue, t_go, t_home_after, t_left, dv_used):
    """cue, t_go, t_home_after: (..., K). t_left, dv_used: (...). Returns cand (..., K, 4), glob (..., 2)."""
    tl = np.maximum(np.asarray(t_left, float)[..., None], 1.0)
    cand = np.stack([cue, t_go / tl, t_home_after / tl, np.minimum(t_go / 600.0, 3.0)], -1)
    glob = np.stack([np.asarray(t_left, float) / T_SCALE, np.asarray(dv_used, float)], -1)
    return cand.astype(np.float32), glob.astype(np.float32)


class RevisitNet(nn.Module):
    """Permutation-invariant pointer policy: one logit per candidate from a shared MLP over (candidate, pooled
    context), one STOP logit and a value from the pooled context."""

    def __init__(self, h=64):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(4, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh())
        self.ctx = nn.Sequential(nn.Linear(h + 2, h), nn.Tanh())
        self.score = nn.Sequential(nn.Linear(2 * h, h), nn.Tanh(), nn.Linear(h, 1))
        self.stop = nn.Sequential(nn.Linear(h, h), nn.Tanh(), nn.Linear(h, 1))
        self.value = nn.Sequential(nn.Linear(h, h), nn.Tanh(), nn.Linear(h, 1))

    def forward(self, cand, glob, mask):
        """cand (B,K,4), glob (B,2), mask (B,K) True = allowed. Returns logits (B,K+1) [last = STOP], value (B,)."""
        e = self.enc(cand)
        m = mask.unsqueeze(-1).float()
        pooled = (e * m).sum(1) / m.sum(1).clamp(min=1.0)
        c = self.ctx(torch.cat([pooled, glob], -1))
        s = self.score(torch.cat([e, c.unsqueeze(1).expand_as(e)], -1)).squeeze(-1)
        s = s.masked_fill(~mask, -1e9)
        return torch.cat([s, self.stop(c)], -1), self.value(c).squeeze(-1)


class LearnedChooser:
    """In-flight chooser (dmg.revisit.RevisitPhase calls it). Leg times come from the shell-route path length
    from the current estimate, through the same travel model the policy was trained with."""

    def __init__(self, path, device='cpu'):
        ck = torch.load(path, map_location=device, weights_only=False)
        self.net = RevisitNet(ck.get('hidden', 64)); self.net.load_state_dict(ck['state_dict']); self.net.eval()
        self.a, self.b, self.dva, self.dvb = ck['travel']['a'], ck['travel']['b'], ck['travel']['dv_a'], ck['travel']['dv_b']
        self.sha = ck.get('sha256')

    def _path(self, phase, p, q):
        w = [np.asarray(x, float) for x in phase.route_fn(np.asarray(p, float), np.asarray(q, float), phase.center, phase.shell_r)]
        pts = [np.asarray(p, float)] + w + [np.asarray(q, float)]
        return float(sum(np.linalg.norm(pts[i + 1] - pts[i]) for i in range(len(pts) - 1)))

    def __call__(self, now, n, left, phase):
        p = np.asarray(n.position_J_m, float)
        t_left = phase.budget_end_s - now
        cue = np.array([t.get('cue', 1.0) for t in left])
        t_go = leg_time([self._path(phase, p, t['goal']) for t in left], self.a, self.b)
        t_back = leg_time([self._path(phase, t['goal'], phase.home) for t in left], self.a, self.b)
        mask = t_go + RESERVE * t_back <= t_left
        if not mask.any():
            return None
        cand, glob = features(cue, t_go, t_back, t_left, phase.dv)
        with torch.no_grad():
            logits, _ = self.net(torch.from_numpy(cand)[None], torch.from_numpy(glob)[None], torch.from_numpy(mask)[None])
        k = int(torch.argmax(logits[0]))
        phase.emit(dict(t=now, event='learned_choice', pick=None if k == len(left) else left[k]['key'],
                        logits=[round(float(x), 3) for x in logits[0]]))
        return None if k == len(left) else left[k]
