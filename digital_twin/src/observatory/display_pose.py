"""Interpolate presentation poses between accepted states without inventing physical truth."""

import time
from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.spatial.transform import Rotation, Slerp

from .common import knob
from .state_provider import immutable


@dataclass(frozen=True)
class DisplayPose:
    snapshot: object
    packet: object
    metadata: object


def pose_snapshot(snapshot):
    return immutable(
        {
            "presentation_only": True,
            "et": float(snapshot["et"]),
            "branch": snapshot["branch"],
            "mode": snapshot.get("mode"),
            "states": np.asarray(snapshot["states"], dtype=float),
            "orientations": snapshot["orientations"],
            "active": np.asarray(snapshot["active"], dtype=bool),
        }
    )


def pose_packet(packet):
    if packet is None:
        return None
    keys = ("name", "target", "branch", "environment_branch", "active", "frame", "origin", "units", "state_kind", "phase", "segment", "body_bounds_m", "body_state", "com_state", "body_to_inertial")
    return immutable({"presentation_only": True, "et": float(packet["et"]), "metadata_source_et": float(packet["et"]), **{key: packet[key] for key in keys if key in packet}})


def packet_identity(packet):
    return None if packet is None else tuple(packet.get(key) for key in ("name", "target", "branch", "environment_branch"))


class PoseInterval:
    def __init__(self, left, right):
        self.left, self.right = left, right
        self.duration = float(right["et"] - left["et"])
        if self.duration <= 0:
            raise ValueError("display interpolation requires increasing accepted epochs")
        a, b = np.asarray(left["states"]), np.asarray(right["states"])
        self.active = np.asarray(left["active"], dtype=bool)
        if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 6 or self.active.shape != (len(a),) or not np.array_equal(self.active, right["active"]):
            raise ValueError("display interpolation requires matching six-dimensional states and body coverage")
        if not np.isfinite([a[self.active], b[self.active]]).all():
            raise ValueError("display interpolation requires finite active-body states")
        self.origin = a[self.active, :3].copy()
        # The archive's Hermite contract is evaluated on relative positions to preserve local precision.
        self.position = (
            CubicHermiteSpline(
                [0.0, 1.0],
                np.array([np.zeros_like(self.origin), b[self.active, :3] - self.origin]),
                np.array([a[self.active, 3:], b[self.active, 3:]]) * self.duration,
                axis=0,
            )
            if np.any(self.active)
            else None
        )
        self.attitudes = {
            name: Slerp([0.0, 1.0], Rotation.from_matrix([left["orientations"][name], right["orientations"][name]])) for name in left["orientations"]
        }

    def at(self, fraction):
        if not 0 <= fraction <= 1:
            raise ValueError("presentation poses cannot extrapolate accepted states")
        if fraction == 0:
            return self.left
        if fraction == 1:
            return self.right
        states = np.array(self.left["states"], copy=True)
        if self.position is not None:
            states[self.active] = np.c_[self.origin + self.position(fraction), self.position(fraction, 1) / self.duration]
        return immutable(
            {
                **self.left,
                "et": self.left["et"] + fraction * self.duration,
                "states": states,
                "orientations": {name: attitude([fraction]).as_matrix()[0] for name, attitude in self.attitudes.items()},
            }
        )


class PacketInterval:
    def __init__(self, left, right):
        self.left, self.right = left, right
        self.duration = float(right["et"] - left["et"])
        if self.duration <= 0:
            raise ValueError("display packet interpolation requires increasing accepted epochs")
        self.position = {}
        for key in ("body_state", "com_state"):
            if key in left and key in right:
                a, b = np.asarray(left[key], dtype=float), np.asarray(right[key], dtype=float)
                if a.shape != (6,) or b.shape != (6,) or not np.isfinite([a, b]).all():
                    raise ValueError("display packet requires finite six-dimensional poses")
                spline = CubicHermiteSpline([0.0, 1.0], [np.zeros(3), b[:3] - a[:3]], np.array([a[3:], b[3:]]) * self.duration, axis=0)
                self.position[key] = (a[:3], spline)
        self.attitude = Slerp([0.0, 1.0], Rotation.from_matrix([left["body_to_inertial"], right["body_to_inertial"]]))

    def at(self, fraction):
        if not 0 <= fraction <= 1:
            raise ValueError("presentation packets cannot extrapolate accepted poses")
        if fraction == 0:
            return self.left
        if fraction == 1:
            return self.right
        result = {**self.left, "et": self.left["et"] + fraction * self.duration, "body_to_inertial": self.attitude([fraction]).as_matrix()[0]}
        for key, (origin, spline) in self.position.items():
            result[key] = np.r_[origin + spline(fraction), spline(fraction, 1) / self.duration]
        return immutable(result)


class DisplayPoseBuffer:
    """Accepted states and the presentation clock that samples between them.

    The arrival clock shows the epoch that arrived one buffer delay ago, so bursty solver arrivals speed and slow the shown motion. The epoch clock advances the shown epoch at the rate fitted to recent arrivals and eases it towards the fitted epoch one buffer delay ago, so motion stays even across bursts (session 4978f3dd coasting a day a second: shown steps of 1334 to 2982 s per frame under the arrival clock)."""

    def __init__(self, *, history=None, quantile=None, headroom=None, clock=None):
        history = knob("OBS_DISPLAY_POSE_HISTORY", 128) if history is None else int(history)
        self.quantile = knob("OBS_DISPLAY_POSE_GAP_QUANTILE", 0.95) if quantile is None else float(quantile)
        self.headroom = knob("OBS_DISPLAY_POSE_DELAY_HEADROOM", 1.1) if headroom is None else float(headroom)
        self.clock = str(knob("OBS_DISPLAY_POSE_CLOCK", "epoch")) if clock is None else str(clock)
        self.fit_window = float(knob("OBS_DISPLAY_POSE_FIT_WINDOW_S", 2.0))
        self.gain = float(knob("OBS_DISPLAY_POSE_CLOCK_GAIN", 0.08))
        self.stale = float(knob("OBS_DISPLAY_POSE_CLOCK_STALE_S", 0.5))
        if history < 3 or not 0 <= self.quantile <= 1 or not np.isfinite(self.headroom) or self.headroom < 1:
            raise ValueError("display history must hold a bracket, quantile must be in [0,1], and delay headroom must be finite and at least one")
        if self.clock not in ("arrival", "epoch") or not self.fit_window > 0 or not 0 < self.gain <= 1 or not self.stale > 0:
            raise ValueError("display clock must be arrival or epoch, with a positive fit window and stale interval and a gain in (0, 1]")
        self.samples = deque(maxlen=history)
        self.gaps = deque(maxlen=history - 1)
        self.accepted_count = 0
        self.reset_count = 0
        self.underrun_count = 0
        self.reset("startup")

    def reset(self, reason="explicit discontinuity"):
        self.samples.clear()
        self.gaps.clear()
        self.interval_key = None
        self.interval = None
        self.packet_interval = None
        self.last_display_arrival = None
        self.last_sample_now = None
        self.clock_state = None
        self.underrunning = False
        self.reset_reason = str(reason)
        self.reset_count += 1

    def push(self, snapshot, packet=None, *, now=None, discontinuity=False):
        now = time.perf_counter() if now is None else float(now)
        epoch = float(snapshot["et"])
        if not np.isfinite([now, epoch]).all():
            raise ValueError("display arrivals and accepted epochs must be finite")
        if packet is not None and (float(packet["et"]) != epoch or packet.get("environment_branch", snapshot["branch"]) != snapshot["branch"]):
            raise ValueError("display packet must match its accepted environment epoch and branch")
        reason = str(discontinuity) if discontinuity else None
        if self.samples:
            previous_arrival, previous, previous_packet = self.samples[-1]
            if now <= previous_arrival:
                raise ValueError("accepted display arrival times must increase monotonically")
            if epoch <= previous["et"]:
                reason = "backward or repeated epoch"
            elif snapshot["branch"] != previous["branch"] or snapshot.get("mode") != previous.get("mode"):
                reason = "physical branch or mode changed"
            elif np.shape(snapshot["states"]) != np.shape(previous["states"]) or not np.array_equal(snapshot["active"], previous["active"]):
                reason = "body coverage changed"
            elif set(snapshot["orientations"]) != set(previous["orientations"]):
                reason = "orientation coverage changed"
            elif packet_identity(packet) != packet_identity(previous_packet):
                reason = "encounter ownership changed"
            if reason is None:
                self.gaps.append(now - previous_arrival)
        if reason:
            self.reset(reason)
        self.samples.append((now, pose_snapshot(snapshot), pose_packet(packet)))
        self.accepted_count += 1

    def sample(self, *, now=None):
        if not self.samples:
            return None
        now = time.perf_counter() if now is None else float(now)
        if not np.isfinite(now) or now < self.samples[-1][0] or (self.last_sample_now is not None and now < self.last_sample_now):
            raise ValueError("presentation sampling must use the current monotonic arrival clock")
        gap = float(np.quantile(self.gaps, self.quantile)) if self.gaps else 0.0
        delay = gap * self.headroom
        requested_arrival = now - delay
        if self.last_display_arrival is not None:
            requested_arrival = max(requested_arrival, self.last_display_arrival)
        first, latest = self.samples[0], self.samples[-1]
        arrivals = np.array([row[0] for row in self.samples])
        epochs = np.array([row[1]["et"] for row in self.samples])
        if self.clock == "epoch" and len(self.samples) > 1:
            display_et, underrun = self._epoch_clock(now, delay, arrivals, epochs)
            display_arrival = float(np.interp(display_et, epochs, arrivals))
            right_index = min(int(np.searchsorted(epochs, display_et, side="right")), len(self.samples) - 1)
            left_index = max(0, right_index - 1)
            left, right = self.samples[left_index], self.samples[right_index]
            fraction = float(np.clip((display_et - left[1]["et"]) / (right[1]["et"] - left[1]["et"]), 0.0, 1.0)) if right[1]["et"] > left[1]["et"] else 0.0
        else:
            underrun = bool(len(self.samples) > 1 and requested_arrival > latest[0])
            display_arrival = float(np.clip(requested_arrival, first[0], latest[0]))
            right_index = min(int(np.searchsorted(arrivals, display_arrival, side="right")), len(self.samples) - 1)
            left_index = max(0, right_index - 1)
            left, right = self.samples[left_index], self.samples[right_index]
            fraction = (display_arrival - left[0]) / (right[0] - left[0]) if right[0] > left[0] else 0.0
        self.last_sample_now = now
        if underrun and not self.underrunning:
            self.underrun_count += 1
        self.underrunning = underrun
        self.last_display_arrival = display_arrival
        if left_index == right_index:
            snapshot, packet = left[1], left[2]
        else:
            key = (left[0], right[0])
            if self.interval_key != key:
                self.interval = PoseInterval(left[1], right[1])
                self.packet_interval = PacketInterval(left[2], right[2]) if left[2] is not None and right[2] is not None else None
                self.interval_key = key
            snapshot = self.interval.at(fraction)
            packet = self.packet_interval.at(fraction) if self.packet_interval is not None else None
        metadata = {
            "presentation_only": True,
            "status": "underrun" if underrun else "warming" if requested_arrival < first[0] or not self.gaps else "interpolated",
            "buffer_delay_s": delay,
            "arrival_gap_quantile_s": gap,
            "authoritative_age_s": now - latest[0],
            "display_age_s": now - display_arrival,
            "epoch_age_s": latest[1]["et"] - snapshot["et"],
            "authoritative_et": latest[1]["et"],
            "display_et": snapshot["et"],
            "bracket_et": (left[1]["et"], right[1]["et"]),
            "fraction": fraction,
            "underrun": underrun,
            "underrun_count": self.underrun_count,
            "accepted_count": self.accepted_count,
            "reset_count": self.reset_count,
            "reset_reason": self.reset_reason,
            "clock": self.clock,
            "clock_rate": None if self.clock_state is None else self.clock_state[2],
        }
        return DisplayPose(snapshot, packet, immutable(metadata))

    def _epoch_clock(self, now, delay, arrivals, epochs):
        """The shown epoch: advanced at the rate fitted to recent arrivals, eased towards the fitted epoch one buffer delay ago, never backward and never past the latest accepted state."""
        recent = arrivals >= now - self.fit_window
        if recent.sum() < 2:
            recent[-2:] = True
        # centred on the latest arrival so a long session's clock keeps its precision
        a, e = arrivals[recent] - arrivals[-1], epochs[recent] - epochs[-1]
        rate = float(np.polyfit(a, e, 1)[0]) if np.ptp(a) > 0 else 0.0
        rate = max(rate, 0.0)
        target = epochs[-1] + float(np.polyval(np.polyfit(a, e, 1), now - delay - arrivals[-1])) if np.ptp(a) > 0 else epochs[-1]
        state = self.clock_state
        if state is None or now - state[0] > self.stale:
            shown = target
        else:
            predicted = state[1] + rate * (now - state[0])
            shown = predicted + self.gain * (target - predicted)
            shown = max(shown, state[1])
        underrun = bool(shown > epochs[-1])
        shown = float(np.clip(shown, epochs[0], epochs[-1]))
        self.clock_state = (now, shown, rate)
        return shown, underrun
