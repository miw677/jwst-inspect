"""Who picks the next revisit target. A chooser sees the navigation estimate, the remaining targets (pose, cue score,
nothing else), the time left and what it has done; never truth.

  nearest  : S1 scripted - nearest remaining target first (shell-route path), until none fits the window
  threshold: S2 scripted - nearest remaining target whose cue >= tau
  ratio    : S3 scripted - highest cue per metre of travel that still fits the window and return reserve
  learned  : Stage 3 - a trained policy (dmg/policy.py) scores targets and STOP
"""
import numpy as np


S_PER_M = 10.07           # travel model fitted on flown legs (s per metre of shell-route path)


def feasible(now, n, left, phase):
    """(target, path length) pairs whose leg + 1.2 x return leg fits the time left: the environment's rule.
    Without a revisit window (Stage 1 runs) every target is allowed."""
    from .policy import RESERVE
    p = np.asarray(n.position_J_m, float)
    if phase.window_s is None:
        return [(t, _path(phase, p, t['goal'])) for t in left]
    t_left = phase.budget_end_s - now; out = []
    for t in left:
        L = _path(phase, p, t['goal'])
        if S_PER_M * (L + RESERVE * _path(phase, t['goal'], phase.home)) <= t_left:
            out.append((t, L))
    return out


def nearest(now, n, left, phase):
    ok = feasible(now, n, left, phase)
    return min(ok, key=lambda x: x[1])[0] if ok else None


def threshold(tau):
    def choose(now, n, left, phase):
        ok = [x for x in feasible(now, n, left, phase) if x[0].get('cue', 1.0) >= tau]
        return min(ok, key=lambda x: x[1])[0] if ok else None
    return choose


def ratio(now, n, left, phase):
    """S3 scripted - highest cue per metre of shell-route travel among feasible targets."""
    ok = feasible(now, n, left, phase)
    return max(ok, key=lambda x: x[0].get('cue', 1.0) / max(x[1], 1.0))[0] if ok else None


def _path(phase, p, q):
    w = [np.asarray(x, float) for x in phase.route_fn(np.asarray(p, float), np.asarray(q, float), phase.center, phase.shell_r)]
    pts = [np.asarray(p, float)] + w + [np.asarray(q, float)]
    return float(sum(np.linalg.norm(pts[i + 1] - pts[i]) for i in range(len(pts) - 1)))


CHOOSERS = dict(nearest=nearest, ratio=ratio)
