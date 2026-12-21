"""Hover during the revisit phase, for the demo mission (demo/fly.py).

After the first confirmed target of the chosen family (or the chosen key), the vehicle holds that revisit pose for
hover_s with the instruments on the site, then carries on with the chooser's next target. The hold uses the same
goal, aim and approach wrench law the revisit settles with, on the camera estimate; fail-soft stays in charge as in
any revisit. The revisit budget is extended by hover_s, so the chooser sees the same time left as without the hover.
"""
import numpy as np

from dmg.revisit import RevisitPhase


class HoverRevisitPhase(RevisitPhase):
    hover_s = 120.0
    hover_family = 'micrometeoroid_crater'
    hover_key = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.family_of = {s['key']: s['family'] for s in self.sites}
        self.hover_until = None; self.hold = None; self.hover_done = False

    def _wanted(self, r):
        if r.get('outcome') != 'confirmed':
            return False
        return r['key'] == self.hover_key if self.hover_key else self.family_of.get(r['key']) == self.hover_family

    def step(self, now, n, truth_state, sig_pos):
        if self.hover_until is not None:
            if now < self.hover_until:
                return self.hold[0], self.hold[0], self.hold[1], 'hover'
            self.emit(dict(t=now, event='hover_end', key=self.hold[2])); self.hover_until = None; self.hold = None
        cur, count = self.cur, len(self.results)
        out = super().step(now, n, truth_state, sig_pos)
        if not self.hover_done and len(self.results) > count and self._wanted(self.results[-1]):
            goal, aim = np.asarray(cur['goal'], float), np.asarray(cur['aim'], float)
            self.hover_done = True; self.hover_until = now + self.hover_s; self.hold = (goal, aim, cur['key'])
            self.budget_end_s += self.hover_s
            self.emit(dict(t=now, event='hover_start', key=cur['key'], goal=goal.tolist(), aim=aim.tolist(), hover_s=self.hover_s))
            return goal, goal, aim, 'hover'
        return out
