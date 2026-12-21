"""Targeted revisit phase (Stage 1 known-target checks, and the seam for the Stage 3 learned decision).

Starts when the coverage mission dispatches RETURN. Until the revisit budget ends, a chooser picks the next target
(or STOP); the vehicle flies there on the camera estimate (original shell route + approach law, camera aimed at the
site), settles (position, speed and pointing on the estimate), dwells, and takes an inspection capture. The capture is scored truth-side by the Stage 1 rule at the
TRUE pose (dmg.observe); the chooser only ever sees what a chooser may see (see choosers.py). Then it flies HOME.
Fail-soft (hold, back-off, guard) stays in charge whenever it is not NOMINAL; a target interrupted by a back-off is
dropped.
"""
import numpy as np

from . import instruments as I
from .observe import observe

ARRIVE_M, ARRIVE_V, DWELL_S, SIGMA_OK, POINT_OK = .35, .01, 4.0, .25, .02


class RevisitPhase:
    def __init__(self, targets, chooser, sites, occluder, route_fn, center, shell_r, home, budget_end_s, emit, window_s=None):
        """targets: list of dict(key, goal(3), aim(3), cue) in mission order of the plan; sites: Stage 1 truth sites."""
        self.targets = targets; self.chooser = chooser; self.sites = sites; self.occ = occluder
        self.route_fn = route_fn; self.center = np.asarray(center, float); self.shell_r = shell_r
        self.home = np.asarray(home, float); self.budget_end_s = budget_end_s; self.emit = emit; self.window_s = window_s
        self.started = None; self.cur = None; self.route = None; self.t_arrive = None; self.t_leg = None
        self.done_keys = []; self.results = []; self.going_home = False; self.done = False; self.dv = 0.0

    # --- leg management -------------------------------------------------------------------------------------
    def _start_leg(self, now, p, goal):
        self.route = [np.asarray(w, float) for w in self.route_fn(p, np.asarray(goal, float), self.center, self.shell_r)]
        self.t_arrive = None; self.t_leg = now

    def _next(self, now, n):
        p = np.asarray(n.position_J_m, float)
        left = [t for t in self.targets if t['key'] not in self.done_keys]
        pick = None if now >= self.budget_end_s or not left else self.chooser(now, n, left, self)
        if pick is None:
            self.going_home = True; self.cur = dict(key='HOME', goal=self.home, aim=self.center)
            self.emit(dict(t=now, event='revisit_home', done=list(self.done_keys)))
        else:
            self.cur = pick; self.emit(dict(t=now, event='revisit_target', key=pick['key'], goal=list(pick['goal'])))
        self._start_leg(now, p, self.cur['goal'])

    def interrupt(self, now):
        """Fail-soft back-off during a leg: drop the target and choose again when NOMINAL."""
        if self.cur is not None and not self.going_home:
            self.emit(dict(t=now, event='revisit_dropped', key=self.cur['key']))
            self.results.append(dict(key=self.cur['key'], t=now, outcome='dropped_backoff'))
            self.done_keys.append(self.cur['key']); self.cur = None

    def abort(self, now, reason):
        """Retreat trigger (injected, or a supervisor rule): drop the current target and fly HOME now; no further targets."""
        if self.started is None or self.going_home:
            return
        if self.cur is not None:
            self.results.append(dict(key=self.cur['key'], t=now, outcome='dropped_abort')); self.done_keys.append(self.cur['key'])
        self.budget_end_s = min(self.budget_end_s, now); self.going_home = True
        self.cur = dict(key='HOME', goal=self.home, aim=self.center); self.route = None
        self.emit(dict(t=now, event='revisit_abort', reason=reason, done=list(self.done_keys)))

    # --- per tick -------------------------------------------------------------------------------------------
    def step(self, now, n, truth_state, sig_pos):
        """Returns (control_goal, final_goal, aim, phase) for a valid NOMINAL estimate."""
        if self.started is None:
            self.started = now
            if self.window_s is not None:
                self.budget_end_s = min(self.budget_end_s, now + self.window_s)
            self.emit(dict(t=now, event='revisit_start', budget_end_s=self.budget_end_s, targets=[t['key'] for t in self.targets]))
        if self.cur is None:
            self._next(now, n)
        elif self.route is None:
            self._start_leg(now, np.asarray(n.position_J_m, float), self.cur['goal'])
        p = np.asarray(n.position_J_m, float); v = np.asarray(n.velocity_J_mps, float); goal = np.asarray(self.cur['goal'], float)
        while self.route and np.linalg.norm(p - self.route[0]) < .5:
            self.route.pop(0)
        aim = np.asarray(self.cur['aim'], float); d = aim - p
        point_err = float(np.arccos(np.clip(np.asarray(n.R_J_B)[:, 1] @ d / np.linalg.norm(d), -1, 1)))   # body +Y vs site, estimate
        if self.t_arrive is None and np.linalg.norm(p - goal) < ARRIVE_M and np.linalg.norm(v) < ARRIVE_V and (self.going_home or point_err < POINT_OK):
            self.t_arrive = now
        if self.t_arrive is not None and now - self.t_arrive >= DWELL_S and (self.going_home or sig_pos <= SIGMA_OK):
            if self.going_home:
                self.done = True
            else:
                self._inspect(now, n, truth_state); self.cur = None
        cg = self.route[0] if self.route else goal
        return cg, goal, np.asarray(self.cur['aim'] if self.cur else self.center, float), ('revisit_home' if self.going_home else 'revisit')

    def _inspect(self, now, n, s):
        o = observe(s['actual_position_m'], s['actual_quaternion_wxyz'], self.sites, self.occ,
                    instruments=(I.TELEPHOTO, I.LWIR_ZOOM, I.LWIR_WIDE))
        keys = [x['key'] for x in self.sites]
        i = keys.index(self.cur['key']) if self.cur['key'] in keys else None     # None: a healthy decoy
        by = [] if i is None else [k for k, v in o.items() if v['observable'][i]]
        incidental = sorted({keys[j] for v in o.values() for j in np.flatnonzero(v['observable']) if j != i})
        geo = {} if i is None else dict(range_m=float(o[I.TELEPHOTO.name]['range'][i]), footprint_px=float(o[I.TELEPHOTO.name]['footprint'][i]),
                                        in_frame=bool(o[I.TELEPHOTO.name]['in_frame'][i]), incidence_deg=float(o[I.TELEPHOTO.name]['incidence'][i]))
        r = dict(key=self.cur['key'], t=now, leg_s=now - self.t_leg,
                 outcome='cleared_healthy' if i is None else ('confirmed' if by else 'not_resolved'), by=by, **geo,
                 pos_err_m=float(np.linalg.norm(np.asarray(n.position_J_m) - np.asarray(s['actual_position_m']))),
                 incidental=incidental, cue=self.cur.get('cue'))
        self.results.append(r); self.done_keys.append(self.cur['key']); self.emit(dict(event='revisit_capture', **r))
