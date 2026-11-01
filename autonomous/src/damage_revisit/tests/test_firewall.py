"""Truth firewall for the damage-revisit actor (alignment l.1899, l.401; plan R6). Runs inside the container:
/isaac-sim/python.sh tests/test_firewall.py [policy.pt ...]

The actor is the revisit phase (dmg/revisit.py) with its chooser (dmg/choosers.py S1/S2/S3, dmg/policy.py PPO). Its
legal inputs are the navigation estimate, time, and per candidate the key, revisit pose and Stage 2 cue. Truth-only
channels are the candidates' truth fields (family, health, size, observability), the fault-pack sites and the true
vehicle state, which only the scorer (RevisitPhase._inspect) may read.

Checks, for every chooser (a randomly initialised PPO network, plus any trained policy given on the command line):
  1. removing the truth fields from the candidates leaves every command and decision unchanged;
  2. perturbing them (health flipped, family swapped) leaves every command and decision unchanged;
  3. perturbing the scorer's truth (sites moved 0.5 m and resized, true pose offset 3 m) leaves every command and
     decision unchanged, while the scored outcomes do change (the perturbation reached the scorer);
  4. candidates that raise on any read of a truth field fly the whole phase without raising.
"""
import copy
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as K  # noqa: E402
from dmg import choosers as C  # noqa: E402
from dmg.policy import LearnedChooser  # noqa: E402


class Guarded(dict):
    def __getitem__(self, k):
        if k in K.TRUTH_KEYS:
            raise AssertionError(f'actor read truth field {k!r}')
        return super().__getitem__(k)

    def get(self, k, d=None):
        if k in K.TRUTH_KEYS:
            raise AssertionError(f'actor read truth field {k!r}')
        return super().get(k, d)


def run(cands, chooser, sites, truth_offset=np.zeros(3), guard=False):
    ev = []; ph = K.make_phase(cands, chooser, sites, emit=ev.append)
    if guard:
        ph.targets = [Guarded(c) for c in ph.targets]
    outs = K.fly(ph, truth_offset)
    picks = [e.get('key', 'HOME') for e in ev if e.get('event') in ('revisit_target', 'revisit_home')]
    return outs, picks, [(r['key'], r['outcome']) for r in ph.results]


def strip(cands):
    return [{k: v for k, v in c.items() if k not in K.TRUTH_KEYS} for c in cands]


def flip(cands):
    out = copy.deepcopy(cands)
    for c in out:
        c['damaged'] = not c['damaged']; c['family'] = 'healthy' if c['family'] != 'healthy' else 'film_perforation'
        c['size'] = 5e-3 - c['size']; c['observable'] = not c['observable']
    return out


def main(policies):
    tmp = Path(tempfile.mkdtemp())
    choosers = dict(S1=C.nearest, S2=C.threshold(.4), S3=C.ratio, PPO_random=LearnedChooser(str(K.random_policy(tmp / 'rand.pt'))))
    for p in policies:
        choosers[f'PPO_{Path(p).stem}'] = LearnedChooser(p)
    n_checks = 0
    for seed in range(3):
        cands = K.candidates(12, seed); sites = K.sites_for(cands)
        for name, ch in choosers.items():
            base = run(cands, ch, sites)
            assert len(base[1]) >= 2, (name, seed, base[1])
            for label, variant in (('stripped', strip(cands)), ('flipped', flip(cands))):
                got = run(variant, ch, sites)
                assert got[0] == base[0] and got[1] == base[1], f'{name} seed {seed}: truth fields {label} changed the actor'
                n_checks += 1
            moved = K.sites_for(cands, shift=.5, size=1e-6)
            got = run(cands, ch, moved, truth_offset=np.array([3., 0, 0]))
            assert got[0] == base[0] and got[1] == base[1], f'{name} seed {seed}: scorer truth changed the actor'
            assert got[2] != base[2], f'{name} seed {seed}: perturbation did not reach the scorer'
            n_checks += 1
            got = run(cands, ch, sites, guard=True)
            assert got[0] == base[0] and got[1] == base[1], f'{name} seed {seed}: guarded run differs'
            n_checks += 1
            print(f'seed {seed} {name:22s} decisions {base[1]} ok', flush=True)
    print(f'truth firewall: {n_checks} checks passed')


if __name__ == '__main__':
    main(sys.argv[1:])
