"""Fail-soft navigation modes.

The iteration-2 stack had one bit: navigation valid or invalid. Invalid meant
brake and wait, and the run aborted ~20 s later. Here the vehicle's allowed
behaviour degrades with uncertainty instead:

NOMINAL  - landmarks updating; full PPO guidance and normal speed limits.
COAST    - no accepted landmarks recently but uncertainty still small;
           keep the current leg at reduced speed, no captures.
HOLD     - uncertainty above the coast limit; command zero velocity
           (IMU-only station keeping) and wait for landmarks.
BACKOFF  - holding has not recovered landmarks; move away from the target
           along the estimated outward direction to widen the view, skip
           the current view.
ABORT    - only when the 3-sigma clearance to the keep-out zone is
           predicted to be violated. Return-to-HOME is attempted first.

Thresholds live in configs/limits.yaml and are derived from replay data in
Stage 1 (development log), not set by hand.
"""
from dataclasses import dataclass
from enum import Enum


class Mode(str, Enum):
    NOMINAL = "NOMINAL"
    COAST = "COAST"
    HOLD = "HOLD"
    BACKOFF = "BACKOFF"
    ABORT = "ABORT"


@dataclass
class Limits:
    coast_after_s: float = 2.0          # time since last accepted landmark before COAST
    coast_max_sigma_pos: float = 0.25   # m; above this, HOLD
    hold_max_s: float = 30.0            # HOLD this long without recovery -> BACKOFF
    backoff_distance_m: float = 2.0
    capture_max_sigma_pos: float = 0.05 # m; captures only when this certain
    capture_max_sigma_att: float = 0.01 # rad
    keepout_m: float = 2.0
    coast_speed_scale: float = 0.5


class ModeMachine:
    def __init__(self, limits: Limits):
        self.lim = limits
        self.mode = Mode.NOMINAL
        self.hold_since = None
        self.log = []

    def step(self, t, since_update_s, sigma_pos, min_clearance_m):
        L = self.lim
        new = self.mode
        if min_clearance_m - 3 * sigma_pos < L.keepout_m:
            new = Mode.ABORT
        elif since_update_s <= L.coast_after_s and sigma_pos <= L.coast_max_sigma_pos:
            new = Mode.NOMINAL
        elif sigma_pos <= L.coast_max_sigma_pos and self.mode in (Mode.NOMINAL, Mode.COAST):
            new = Mode.COAST
        else:
            if self.mode != Mode.HOLD and self.mode != Mode.BACKOFF:
                self.hold_since = t
                new = Mode.HOLD
            elif self.mode == Mode.HOLD and t - self.hold_since > L.hold_max_s:
                new = Mode.BACKOFF
        if new != self.mode:
            self.log.append((t, self.mode.value, new.value))
            self.mode = new
        return self.mode

    def may_capture(self, sigma_pos, sigma_att):
        return (self.mode == Mode.NOMINAL and sigma_pos <= self.lim.capture_max_sigma_pos
                and sigma_att <= self.lim.capture_max_sigma_att)
