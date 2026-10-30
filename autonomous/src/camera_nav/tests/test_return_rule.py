"""Mission rule wrapper (oa/loop.py with_return_rule). Runs inside the container: /root/isaacpy.sh tests/test_return_rule.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oa.loop import RETURN_ACTION, with_return_rule  # noqa: E402


def fake_producer():
    state = dict(forwards=0)
    def producer(obs, *, control_tick=None, nav_identity=None):
        state['forwards'] += 1
        p = np.zeros(194, '<f4'); p[7] = .9; p[RETURN_ACTION] = .1
        return dict(probabilities_f32_LE=p.tobytes(), forward_receipt_sha256='x')
    producer.state = state
    return producer


events = []
w = with_return_rule(fake_producer(), lambda k, r: events.append(r))
obs = b'\0' * 16
acts = []
for k in range(125):
    out = w(obs, control_tick=1000 + 10*k)
    acts.append(int(np.argmax(np.frombuffer(out['probabilities_f32_LE'], '<f4'))))
assert acts[:120] == [7]*120 and acts[120:] == [RETURN_ACTION]*5, acts[115:]
assert len(events) == 5 and events[0]['decision_index'] == 120 and events[0]['ppo_action'] == 7
out = with_return_rule(fake_producer(), lambda k, r: events.append(r))(obs, control_tick=84000)
assert int(np.argmax(np.frombuffer(out['probabilities_f32_LE'], '<f4'))) == RETURN_ACTION
assert w.state['forwards'] == 125
print('return rule OK')
