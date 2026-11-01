"""Shared fixtures for the damage-revisit actor tests: a kinematic stand-in for the vehicle and its estimate, and a
candidate set with truth fields attached the way candidate files carry them for the scorer."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dmg.observe import TARGET_CENTER  # noqa: E402
from dmg.policy import RevisitNet  # noqa: E402
from dmg.revisit import RevisitPhase  # noqa: E402

TRUTH_KEYS = ('family', 'damaged', 'size', 'observable', 'g1_observability', 'health', 'region')
HOME = np.array([4.06, -16.08, 13.28])


class Est:
    """Navigation estimate as RevisitPhase reads it (position, velocity, attitude with body +Y on the aim)."""

    def __init__(self, p, v, aim):
        self.position_J_m = np.asarray(p, float); self.velocity_J_mps = np.asarray(v, float); self.valid = True
        y = np.asarray(aim, float) - self.position_J_m; y /= np.linalg.norm(y)
        x = np.cross(y, [0, 0, 1.]); x /= np.linalg.norm(x); z = np.cross(x, y)
        self.R_J_B = np.stack([x, y, z], 1)

    def quaternion(self):
        """wxyz of R_J_B (the true attitude in these tests: the vehicle points where it thinks it points)."""
        R = self.R_J_B; w = np.sqrt(max(1e-12, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
        return [w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)]


def candidates(n=12, seed=0):
    """Targets and decoys around the telescope with cue, pose and the truth fields a candidate file carries."""
    rng = np.random.default_rng(seed); out = []
    for i in range(n):
        d = rng.normal(size=3); d /= np.linalg.norm(d); aim = TARGET_CENTER + 6 * d; goal = TARGET_CENTER + 22 * d
        dmg = i % 2 == 0
        out.append(dict(key=f'A{i:04d}' if dmg else f'D{i:03d}', goal=goal.tolist(), aim=aim.tolist(), cue=float(rng.uniform(.05, .99)),
                        family='micrometeoroid_crater' if dmg else 'healthy', damaged=dmg, size=1e-3 if dmg else 0.0,
                        region='mirror', observable=dmg))
    return out


def sites_for(cands, shift=0.0, size=1e-3):
    out = []
    for c in cands:
        if c['damaged']:
            nrm = np.asarray(c['aim']) - TARGET_CENTER; nrm /= np.linalg.norm(nrm)
            out.append(dict(key=c['key'], family=c['family'], p=np.asarray(c['aim']) + shift, n=nrm, size=size, location='x',
                            g1_observability={}))
    return out


def straight(p, q, center, r):
    return [tuple(np.asarray(q, float))]


class Occ:
    """Line-of-sight stand-in: nothing blocks (scoring only; the chooser never sees it)."""

    def blocked(self, o, t, **k):
        return np.zeros(len(o), bool)


def random_policy(path, seed=0):
    torch.manual_seed(seed); net = RevisitNet(64)
    torch.save(dict(state_dict=net.state_dict(), hidden=64, travel=dict(a=14.15, b=10.09, dv_a=0, dv_b=0), seed=seed), path)
    return path


def fly(phase, truth_offset=np.zeros(3), t_end=4000.0, dt=1.0, events=None, hooks=None):
    """Fly the revisit phase with a kinematic vehicle (0.5 m/s on the estimate). Returns the per-tick outputs
    (control goal, final goal, aim, phase) and the chooser's decisions. hooks: {tick: callable(phase, now)}."""
    p = HOME.copy() + np.array([0, -2., 0]); outs = []; t = 0.0; k = 0
    while t < t_end and not phase.done:
        if hooks and k in hooks:
            hooks[k](phase, t)
        aim = phase.cur['aim'] if phase.cur is not None else TARGET_CENTER
        goal = np.asarray(phase.cur['goal'] if phase.cur is not None else p, float)
        n = Est(p, np.zeros(3), aim)
        truth = dict(actual_position_m=(p + truth_offset).tolist(), actual_quaternion_wxyz=n.quaternion())
        cg, fg, a, ph = phase.step(t, n, truth, 0.0)
        outs.append((np.round(cg, 9).tolist(), np.round(fg, 9).tolist(), np.round(a, 9).tolist(), ph))
        step = np.asarray(cg, float) - p; d = np.linalg.norm(step)
        p = p + (step if d <= .5 * dt else step / d * .5 * dt)
        t += dt; k += 1
    phase.test_final_p = p; phase.test_ticks = k
    return outs


def make_phase(cands, chooser, sites, window_s=1800.0, emit=None):
    return RevisitPhase([dict(c) for c in cands], chooser, sites, Occ(), straight, TARGET_CENTER, 18.18, HOME, 1e9,
                        emit or (lambda r: None), window_s=window_s)
