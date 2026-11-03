"""Demo mode for oa.loop (--goto): fly to one fixed point on the camera estimate, then hover there.

The vehicle follows the original shell route (control.shell_route, the same planner the views use) and the
original approach wrench law (full_command), with the camera aimed at a chosen point on the telescope. Once the
estimate is within arrive_m of the goal and slower than arrive_v, it holds the goal for hover_s and the mission
ends ('hover_done'). The PPO still runs but its commands are replaced; fail-soft (HOLD/BACKOFF/guard) and the
truth safety monitor apply as in any camera flight. Not part of the study.
"""
import numpy as np


class GoTo:
    def __init__(self, goal, aim, hover_s, route_fn, center, shell_r, arrive_m=.35, arrive_v=.01, emit=None):
        self.goal = np.asarray(goal, float); self.aim = np.asarray(aim, float); self.hover_s = hover_s
        self.route_fn = route_fn; self.center = np.asarray(center, float); self.shell_r = shell_r
        self.arrive_m = arrive_m; self.arrive_v = arrive_v; self.emit = emit
        assert np.linalg.norm(self.goal - self.center) >= shell_r, 'goal inside the keep-out shell'
        self.route = None; self.t_arrive = None; self.done = False

    def step(self, now, n):
        """Returns (control_goal, phase) for a valid estimate n."""
        p = np.asarray(n.position_J_m, float); v = np.asarray(n.velocity_J_mps, float)
        if self.route is None:
            self.route = [np.asarray(w, float) for w in self.route_fn(p, self.goal, self.center, self.shell_r)]
            if self.emit: self.emit(dict(t=now, event='goto_route', waypoints=[w.tolist() for w in self.route]))
        while self.route and np.linalg.norm(p - self.route[0]) < .5:
            self.route.pop(0)
        if self.t_arrive is None and np.linalg.norm(p - self.goal) < self.arrive_m and np.linalg.norm(v) < self.arrive_v:
            self.t_arrive = now
            if self.emit: self.emit(dict(t=now, event='goto_arrived', est_error_to_goal_m=float(np.linalg.norm(p - self.goal))))
        if self.t_arrive is not None and now - self.t_arrive >= self.hover_s:
            self.done = True
        return (self.route[0] if self.route else self.goal), ('goto' if self.t_arrive is None else 'hover')
