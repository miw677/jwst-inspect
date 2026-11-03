"""Fail-soft supervisor for the oa.loop camera arm (NOMINAL / HOLD / BACKOFF / ABORT).

Implements the oa/modes.py design subset requested on 29 Oct:
  NOMINAL : navigator tracking and position-sigma norm <= valid_sigma (0.25 m since 29 Oct) -> original controller, PPO, captures.
  HOLD    : otherwise. The controller sees an INVALID estimate (so no PPO request, no readiness/dwell,
            no arrival), and the command is replaced by the ORIGINAL wrench law with goal = current
            estimated position (zero target velocity) and the current aim -> brake + keep pointing.
  BACKOFF : HOLD for > hold_max_s -> goal = estimate + backoff_m * outward unit (estimate - target centre),
            same original wrench law; on arrival (< 0.3 m) or after backoff_max_s -> HOLD (timer restarts).
  NAV_ABORT: still lost after max_backoffs back-offs and a further hold_max_s of HOLD -> end the mission
            (navigation failure, logged). Added 29 Oct: an unbounded HOLD/BACKOFF cycle walked the vehicle
            120 m away in the full-length test.
  ABORT   : safety monitor only, from TRUTH clearance (never a nav input): truth clearance < keepout_m.
Any mode returns to NOMINAL as soon as the estimate is valid again.

Clearance guard (added 30 Oct, after PT dev003 drifted to the keep-out while holding blind): the estimated
clearance c_est = |estimate - centre| - shell_radius_m (the same bounding sphere the plant's clearance uses,
from the public atlas). If c_est - guard_k * sigma_pos < keepout_m + guard_margin_m in any mode, back off
outward at once (counts as a back-off) and complete that back-off before NOMINAL is allowed again; NOMINAL
also requires the guard to be clear. Error grows ~0.5-1 cm/s when blind whether the vehicle cruises or holds
(IMU drift), so holding still does not protect the vehicle; distance plus uncertainty does. Replay of the
29 Oct flights: never fires in the healthy FAST flights, 2-11 s per PT flight while NOMINAL, and fires on
PT dev003 at ~4,195 s (true clearance ~2.4 m; the keep-out was reached at 4,254 s).

Hold aim (optional, 30 Oct, --hold-aim center): in HOLD and BACKOFF the camera points at the telescope centre
instead of the current view's aim (plan T3: attitude search for landmarks). FAST dev001/dev008 went blind on the
transit to view 52, the camera looking past a bare sunshield corner; at those poses the as-flown pointing gives
0-2 correct landmarks, pointing at the centre 28-40 and a consensus fix within 6 cm.
"""
import numpy as np


class FailSoft:
    def __init__(self, center, hold_max_s=60., backoff_m=2., backoff_max_s=120., keepout_m=2., emit=None, max_backoffs=1,
                 shell_radius_m=None, guard_k=2., guard_margin_m=.25, hold_aim=None):
        self.center = np.asarray(center, float); self.hold_max_s = hold_max_s; self.backoff_m = backoff_m
        self.backoff_max_s = backoff_max_s; self.keepout_m = keepout_m; self.emit = emit
        self.mode = 'NOMINAL'; self.since = 0.; self.backoff_goal = None; self.counts = {}
        self.max_backoffs = max_backoffs; self.backoffs = 0
        self.shell_radius_m = shell_radius_m; self.guard_k = guard_k; self.guard_margin_m = guard_margin_m
        self.c_est = None; self.guard_backoff = False; self.guards = 0
        self.hold_aim = None if hold_aim is None else np.asarray(hold_aim, float)

    def _go(self, t, mode, **info):
        if mode != self.mode:
            if self.emit: self.emit(dict(t=t, event='mode', old=self.mode, new=mode, **info))
            self.mode = mode; self.since = t

    def _backoff(self, t, n, reason, info):
        self.backoffs += 1; self.guard_backoff = reason == 'clearance_guard'
        p = np.asarray(n.position_J_m, float); out = p - self.center; out /= max(np.linalg.norm(out), 1e-9)
        self.backoff_goal = p + self.backoff_m*out
        self._go(t, 'BACKOFF', goal=self.backoff_goal.tolist(), reason=reason, c_est=self.c_est, **info)

    def update(self, t, n, truth_clearance, status):
        info = dict(lost=status['lost'], sig_pos=status['sig_pos'], since_update_s=status['since_update_s'])
        guard = False
        if n is not None and self.shell_radius_m is not None:
            self.c_est = float(np.linalg.norm(np.asarray(n.position_J_m, float) - self.center) - self.shell_radius_m)
            guard = self.guard_k > 0 and self.c_est - self.guard_k*status['sig_pos'] < self.keepout_m + self.guard_margin_m
        if truth_clearance < self.keepout_m:
            self._go(t, 'ABORT', truth_clearance=truth_clearance, **info)
        elif n is not None and n.valid and not guard and not (self.mode == 'BACKOFF' and self.guard_backoff):
            self._go(t, 'NOMINAL', **info); self.backoffs = 0
        elif guard and self.mode != 'BACKOFF':
            self.guards += 1; self._backoff(t, n, 'clearance_guard', info)
        elif self.mode == 'NOMINAL':
            self._go(t, 'HOLD', **info)
        elif self.mode == 'HOLD' and t - self.since > self.hold_max_s and self.backoffs >= self.max_backoffs:
            self._go(t, 'NAV_ABORT', backoffs=self.backoffs, **info)
        elif self.mode == 'HOLD' and t - self.since > self.hold_max_s:
            self._backoff(t, n, 'lost', info)
        elif self.mode == 'BACKOFF':
            p = np.asarray(n.position_J_m, float)
            if np.linalg.norm(p - self.backoff_goal) < .3 or t - self.since > self.backoff_max_s:
                self.guard_backoff = False
                self._go(t, 'HOLD', reason='backoff_done', **info)
        self.counts[self.mode] = self.counts.get(self.mode, 0) + 1
        return self.mode

    def command(self, n, aim, body):
        """Original navigation.execution.command (control.wrench) on a valid-flagged copy of the estimate."""
        import dataclasses
        from navigation.execution import command
        nv = dataclasses.replace(n, valid=True)
        goal = n.position_J_m if self.mode == 'HOLD' else self.backoff_goal
        c = command(nv, goal, aim if self.hold_aim is None else self.hold_aim, np.asarray(body.R_B_Cgl), body.mass_kg, np.asarray(body.inertia_B_kgm2),
                    body.cruise_mps, body.acceleration_mps2)
        c['control_kind'] = 'failsoft_' + self.mode.lower()
        return c
