"""Skip-view rule (oa/loop.py with_skip_rule) on a fake producer. Runs inside the container: /root/isaacpy.sh tests/test_skip_rule.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oa.loop import with_return_rule, with_skip_rule  # noqa: E402


def fake(top):
    def f(obs, *, control_tick=None, nav_identity=None):
        f.state['forwards'] += 1
        p = np.full(194, 1e-6, '<f4'); p[top[0]] = .9; p[top[1]] = .05
        return dict(probabilities_f32_LE=p.tobytes(), forward_receipt_sha256='x')
    f.state = dict(forwards=0)
    return f


def act(out): return int(np.argmax(np.frombuffer(out['probabilities_f32_LE'], '<f4')))


ev = []; emit = lambda k, r: ev.append(r)
skip = set(); last = [5]
w = with_skip_rule(fake((52, 110)), emit, skip, lambda: last[0])
assert act(w(b'o', control_tick=10)) == 52 and not ev            # nothing skipped yet: PPO action unchanged
skip.add(52)
assert act(w(b'o', control_tick=20)) == 110 and ev[-1]['ppo_action'] == 52
w = with_skip_rule(fake((192, 34)), emit, skip, lambda: last[0])
assert act(w(b'o', control_tick=30)) == 192                       # capture at an unskipped last view is allowed
last[0] = 52
assert act(w(b'o', control_tick=40)) == 34                        # capture at a skipped view is not
w = with_skip_rule(fake((192, 193)), emit, skip, lambda: last[0])
assert act(w(b'o', control_tick=50)) not in (192, 193)             # ...and its override is never RETURN
w = with_skip_rule(fake((193, 52)), emit, skip, lambda: last[0])
assert act(w(b'o', control_tick=60)) == 193                       # the PPO's own RETURN is untouched
r = with_return_rule(with_skip_rule(fake((52, 110)), emit, skip, lambda: 5), emit)
assert act(r(b'o', control_tick=84000)) == 193                    # the return rule still wins
print('skip rule ok')
