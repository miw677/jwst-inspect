"""Injected-trigger abort test for the damage-revisit actor (alignment: 100 % correct abort). Runs inside the
container: /isaac-sim/python.sh tests/test_abort.py [n_injections]

Runs of the revisit phase (dmg/revisit.py) with a random chooser (S1, S2, S3, PPO), candidate set and trigger
time, until n triggers (default 100) have been injected into a revisit phase with at least two targets:
  abort     a retreat trigger (RevisitPhase.abort): the current target is dropped at once, no target is chosen
            or captured afterwards, and the vehicle reaches HOME;
  backoff   a fail-soft back-off (RevisitPhase.interrupt, what dmg.mission calls on BACKOFF): the current target is
            dropped and never captured, and the phase goes on;
  deadline  the revisit window ends now: no new target is chosen afterwards and the vehicle reaches HOME.
The test passes only if every injected trigger gets the correct response.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as K  # noqa: E402
from dmg import choosers as C  # noqa: E402
from dmg.policy import LearnedChooser  # noqa: E402
from dmg.revisit import ARRIVE_M  # noqa: E402


def main(n):
    tmp = Path(tempfile.mkdtemp()); rng = np.random.default_rng(7)
    choosers = [C.nearest, C.threshold(.4), C.ratio, LearnedChooser(str(K.random_policy(tmp / 'rand.pt', 3)))]
    ok = {k: [0, 0] for k in ('abort', 'backoff', 'deadline')}
    i = -1
    while sum(v[1] for v in ok.values()) < n and i < 5 * n:
        i += 1; kind = ('abort', 'backoff', 'deadline')[i % 3]; ch = choosers[rng.integers(len(choosers))]
        cands = K.candidates(12, 100 + i); sites = K.sites_for(cands)
        dry = K.make_phase(cands, ch, sites); K.fly(dry)
        legs = [r['t'] for r in dry.results]
        if len(legs) < 2:
            continue
        t_inj = float(rng.uniform(1.0, legs[-1] - 1.0)); state = {}

        def inject(ph, now, kind=kind, state=state):
            state['now'] = now; state['cur'] = None if ph.cur is None or ph.going_home else ph.cur['key']
            if kind == 'abort':
                ph.abort(now, 'injected')
            elif kind == 'backoff':
                ph.interrupt(now)
            else:
                ph.budget_end_s = now
        ev = []; ph = K.make_phase(cands, ch, sites, emit=ev.append)
        K.fly(ph, hooks={int(t_inj): inject})
        now = state['now']; cur = state['cur']
        after = [e for e in ev if e.get('t', -1) > now]
        new_targets = [e['key'] for e in after if e.get('event') == 'revisit_target']
        caps_after = [r['key'] for r in ph.results if r['t'] > now and r['outcome'] in ('confirmed', 'not_resolved', 'cleared_healthy')]
        home = ph.done and np.linalg.norm(ph.test_final_p - K.HOME) < ARRIVE_M + 1e-9
        if kind == 'abort':
            good = home and not new_targets and not caps_after and (cur is None or (cur, 'dropped_abort') in [(r['key'], r['outcome']) for r in ph.results])
        elif kind == 'backoff':
            good = ph.done and (cur is None or ((cur, 'dropped_backoff') in [(r['key'], r['outcome']) for r in ph.results] and cur not in caps_after))
        else:
            good = home and not new_targets and len(caps_after) <= (1 if cur else 0)
        ok[kind][0] += good; ok[kind][1] += 1
        assert good, f'run {i}: {kind} at {now:.0f} s (current {cur}) got new targets {new_targets}, captures {caps_after}, home {home}'
    total = sum(v[1] for v in ok.values())
    print('injected triggers:', {k: f'{a}/{b}' for k, (a, b) in ok.items()}, f'total {total}')
    assert total == n, f'only {total} of {n} triggers injected'
    print(f'abort test: {total}/{total} injected triggers handled correctly')


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 100)
