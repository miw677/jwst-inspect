"""Fail-soft supervisor with the clearance guard (oa/flight_modes.py). Runs inside the container: python3 tests/test_flight_modes.py"""
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oa.flight_modes import FailSoft  # noqa: E402

C = np.zeros(3); SHELL = 16.0   # keep-out sphere: |p| < 18 m


@dataclass
class N:
    position_J_m: np.ndarray
    valid: bool


def st(sig, lost=False): return dict(lost=lost, sig_pos=sig, since_update_s=0.)


def at(c): return np.array([SHELL + c, 0., 0.])   # estimate with estimated clearance c


# 1. Guard off reproduces the old rules: valid -> NOMINAL, invalid -> HOLD, back-off after hold_max_s, abort after 1.
fs = FailSoft(C, max_backoffs=1, shell_radius_m=SHELL, guard_k=0)
assert fs.update(0, N(at(2.7), True), 2.7, st(.1)) == 'NOMINAL'
assert fs.update(1, N(at(2.7), False), 2.7, st(.3)) == 'HOLD'
assert fs.update(62, N(at(2.7), False), 2.7, st(.6)) == 'BACKOFF' and np.allclose(fs.backoff_goal, at(4.7))
assert fs.update(63, N(at(4.6), False), 4.6, st(.6)) == 'HOLD'
assert fs.update(124, N(at(4.6), False), 4.6, st(.9)) == 'NAV_ABORT'

# 2. Guard fires from NOMINAL with a still-valid estimate: 2.7 - 2*0.24 = 2.22 < 2.25.
fs = FailSoft(C, max_backoffs=2, shell_radius_m=SHELL)
assert fs.update(0, N(at(2.7), True), 2.7, st(.05)) == 'NOMINAL' and abs(fs.c_est - 2.7) < 1e-9
assert fs.update(1, N(at(2.7), True), 2.7, st(.24)) == 'BACKOFF' and fs.guards == 1 and fs.backoffs == 1
# the guard back-off completes before NOMINAL, even when the estimate is valid and the guard is clear again
assert fs.update(2, N(at(3.5), True), 3.5, st(.1)) == 'BACKOFF'
assert fs.update(20, N(at(4.6), True), 4.6, st(.1)) == 'HOLD'
assert fs.update(21, N(at(4.6), True), 4.6, st(.1)) == 'NOMINAL' and fs.backoffs == 0

# 3. Lost near the telescope: guard back-off at once (not after 60 s), then HOLD, a lost back-off, then NAV_ABORT.
fs = FailSoft(C, max_backoffs=2, shell_radius_m=SHELL)
assert fs.update(0, N(at(2.7), True), 2.7, st(.05)) == 'NOMINAL'
assert fs.update(1, N(at(2.7), False), 2.7, st(.26, True)) == 'BACKOFF' and np.allclose(fs.backoff_goal, at(4.7))
assert fs.update(30, N(at(4.6), False), 4.6, st(.5, True)) == 'HOLD'
assert fs.update(91, N(at(4.6), False), 4.6, st(.8, True)) == 'BACKOFF' and fs.backoffs == 2
assert fs.update(120, N(at(6.6), False), 6.6, st(1., True)) == 'HOLD'
assert fs.update(181, N(at(6.6), False), 6.6, st(1.2, True)) == 'NAV_ABORT'

# 4. The guard re-fires from HOLD as uncertainty grows (6.6 - 2*2.2 = 2.2), ahead of the abort timer.
fs = FailSoft(C, max_backoffs=2, shell_radius_m=SHELL); fs.mode = 'HOLD'; fs.backoffs = 2; fs.since = 0
assert fs.update(70, N(at(6.6), False), 6.6, st(2.2, True)) == 'BACKOFF' and fs.backoffs == 3

# 5. Truth safety monitor still wins.
fs = FailSoft(C, shell_radius_m=SHELL)
assert fs.update(0, N(at(3.), True), 1.99, st(.05)) == 'ABORT'
# 6. Hold aim: default keeps the view aim; hold_aim set -> stored for command() (HOLD/BACKOFF only).
assert FailSoft(C, shell_radius_m=SHELL).hold_aim is None
assert np.allclose(FailSoft(C, shell_radius_m=SHELL, hold_aim=[1., 2., 3.]).hold_aim, [1., 2., 3.])
print('flight_modes ok')
