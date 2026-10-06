"""Hill/Clohessy-Wiltshire relative motion and an RK4 reference integrator for validating flight dynamics.

Frame (Hill/LVLH, target-centred): x radial (away from the attracting body), y along-track, z cross-track;
metres, seconds, radians. n is the target's mean motion in rad/s. The CW model assumes a circular reference
orbit; at Sun-Earth L2 it is an approximation whose effective n must be chosen and recorded by the caller.

Read in order: orbit rate, CW acceleration (E.1 terms), closed-form solution (the analytic check), RK4
reference (E.2), then drift comparison helpers (E.3). PhysX remains authoritative for flight; nothing here
runs in the flight loop, and mapping the Hill frame onto the scene's target frame is the wiring step of E.1.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


STATE_SIZE = 6  # x, y, z [m], vx, vy, vz [m/s]
ControlAcceleration = Callable[[float, np.ndarray], np.ndarray]


# =============================================================================
# ORBIT RATE
# =============================================================================
def mean_motion_from_period(period_s: float) -> float:
    """Return n = 2*pi / period for a positive orbital period in seconds."""
    if not np.isfinite(period_s) or period_s <= 0:
        raise ValueError("period_s must be finite and positive")
    return 2.0 * np.pi / period_s


def _state(state) -> np.ndarray:
    value = np.asarray(state, dtype=np.float64)
    if value.shape != (STATE_SIZE,) or not np.isfinite(value).all():
        raise ValueError("state must be six finite values: position_m (3) then velocity_mps (3)")
    return value


def _mean_motion(n: float) -> float:
    if not np.isfinite(n) or n < 0:
        raise ValueError("mean motion n must be finite and non-negative (rad/s)")
    return float(n)


# =============================================================================
# CW ACCELERATION TERMS
# =============================================================================
def cw_acceleration(state, n: float) -> np.ndarray:
    """Return the CW gravity-gradient plus Coriolis acceleration (m/s^2) for one Hill-frame state.

    x'' = 3 n^2 x + 2 n y',  y'' = -2 n x',  z'' = -n^2 z
    """
    x, _, z, vx, vy, _ = _state(state)
    n = _mean_motion(n)
    return np.array((3.0 * n * n * x + 2.0 * n * vy, -2.0 * n * vx, -n * n * z))


def cw_derivative(state, n: float, control_acceleration=None) -> np.ndarray:
    """Return d(state)/dt: velocity, then CW acceleration plus any applied acceleration (m/s^2)."""
    value = _state(state)
    acceleration = cw_acceleration(value, n)
    if control_acceleration is not None:
        applied = np.asarray(control_acceleration, dtype=np.float64)
        if applied.shape != (3,) or not np.isfinite(applied).all():
            raise ValueError("control acceleration must be three finite values")
        acceleration = acceleration + applied
    return np.concatenate((value[3:], acceleration))


# =============================================================================
# CLOSED-FORM SOLUTION (UNFORCED)
# =============================================================================
def cw_closed_form(state0, n: float, t_s: float) -> np.ndarray:
    """Return the exact unforced CW state at time t_s; n = 0 reduces to straight-line motion."""
    x0, y0, z0, vx0, vy0, vz0 = _state(state0)
    n = _mean_motion(n)
    if n == 0:
        return np.array((x0 + vx0 * t_s, y0 + vy0 * t_s, z0 + vz0 * t_s, vx0, vy0, vz0))
    nt = n * t_s
    c, s = np.cos(nt), np.sin(nt)
    return np.array((
        (4 - 3 * c) * x0 + s / n * vx0 + 2 / n * (1 - c) * vy0,
        6 * (s - nt) * x0 + y0 - 2 / n * (1 - c) * vx0 + (4 * s - 3 * nt) / n * vy0,
        c * z0 + s / n * vz0,
        3 * n * s * x0 + c * vx0 + 2 * s * vy0,
        -6 * n * (1 - c) * x0 - 2 * s * vx0 + (4 * c - 3) * vy0,
        -n * s * z0 + c * vz0,
    ))


# =============================================================================
# RK4 REFERENCE INTEGRATOR
# =============================================================================
def rk4_trajectory(state0, *, n: float, dt_s: float, steps: int,
                   control: ControlAcceleration | None = None) -> np.ndarray:
    """Integrate CW motion with fixed-step classical RK4 and return states with shape (steps + 1, 6).

    control(t_s, state) may return an applied acceleration (m/s^2), e.g. a recorded thrust / mass, so a
    flown PhysX trajectory can be replayed under the same inputs. Offline reference only.
    """
    state = _state(state0)
    n = _mean_motion(n)
    if not np.isfinite(dt_s) or dt_s <= 0:
        raise ValueError("dt_s must be finite and positive")
    if type(steps) is not int or steps < 0:
        raise ValueError("steps must be a non-negative integer")

    def derivative(t, value):
        return cw_derivative(value, n, None if control is None else control(t, value))

    states = np.empty((steps + 1, STATE_SIZE))
    states[0] = state
    for index in range(steps):
        t = index * dt_s
        k1 = derivative(t, state)
        k2 = derivative(t + dt_s / 2, state + dt_s / 2 * k1)
        k3 = derivative(t + dt_s / 2, state + dt_s / 2 * k2)
        k4 = derivative(t + dt_s, state + dt_s * k3)
        state = state + dt_s / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        states[index + 1] = state
    return states


# =============================================================================
# DRIFT COMPARISON (E.3 EVIDENCE)
# =============================================================================
def path_length_m(positions) -> float:
    """Sum of straight segments between consecutive positions with shape (N, 3)."""
    points = np.asarray(positions, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("positions must have shape (N, 3)")
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def compare_trajectories(measured_positions, reference_positions) -> dict[str, float]:
    """Compare a flown trajectory with the reference sampled at the same steps (positions in metres).

    Returns final drift, RMS and maximum position error, and the reference path length, matching the
    platform PhysX demo's reporting (0.29 m final drift, 0.15 m RMS over a 55.5 m path).
    """
    measured = np.asarray(measured_positions, dtype=np.float64)
    reference = np.asarray(reference_positions, dtype=np.float64)
    if measured.shape != reference.shape or measured.ndim != 2 or measured.shape[1] != 3 or len(measured) < 2:
        raise ValueError("Trajectories must share shape (N >= 2, 3)")
    error = np.linalg.norm(measured - reference, axis=1)
    return {
        "final_drift_m": float(error[-1]),
        "rms_error_m": float(np.sqrt(np.mean(error ** 2))),
        "max_error_m": float(error.max()),
        "reference_path_length_m": path_length_m(reference),
        "samples": int(len(error)),
    }
