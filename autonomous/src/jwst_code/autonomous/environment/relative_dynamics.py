"""Linearised relative motion about the target (CW and Sun-Earth L2) and an RK4 reference integrator.

Frame (Hill, target-centred, rotating at n): x radial (away from the Sun, or from the attracting body for CW),
y along-track, z cross-track; metres, seconds, radians. One family of terms covers both models:

    x'' = (1 + 2 c2) n^2 x + 2 n y',   y'' = (1 - c2) n^2 y - 2 n x',   z'' = -c2 n^2 z

c2 = 1 is Clohessy-Wiltshire (a circular Keplerian orbit, n its mean motion). For a target at the Sun-Earth L2
point, n is the Sun-Earth rotating-frame rate (one sidereal year) and c2 the collinear-point coefficient of the
circular restricted three-body problem, 3.9405 for L2 (Richardson 1980), so the in-plane motion is unstable.

Read in order: rates and coefficients, acceleration terms (E.1), closed-form solutions (the analytic checks),
RK4 reference (E.2), then drift comparison helpers (E.3). PhysX remains authoritative for flight.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


STATE_SIZE = 6  # x, y, z [m], vx, vy, vz [m/s]
ControlAcceleration = Callable[[float, np.ndarray], np.ndarray]


# Sun / (Earth + Moon) mass ratio from the IAU 2015 / DE430 GM values (m^3/s^2) and the sidereal year (s).
GM_SUN_M3_S2 = 1.32712440018e20
GM_EARTH_MOON_M3_S2 = 3.986004418e14 + 4.9048695e12
SIDEREAL_YEAR_S = 365.256363004 * 86400.0


# =============================================================================
# ORBIT RATE AND L2 COEFFICIENT
# =============================================================================
def mean_motion_from_period(period_s: float) -> float:
    """Return n = 2*pi / period for a positive orbital period in seconds."""
    if not np.isfinite(period_s) or period_s <= 0:
        raise ValueError("period_s must be finite and positive")
    return 2.0 * np.pi / period_s


def l2_coefficient(mass_ratio: float) -> float:
    """Return c2 at the L2 point (beyond the smaller primary) for the restricted three-body mass ratio mu.

    gamma (L2 distance from the smaller primary, in primary-separation units) is the positive real root of
    gamma^5 + (3 - mu) gamma^4 + (3 - 2 mu) gamma^3 - mu gamma^2 - 2 mu gamma - mu = 0, and
    c2 = (mu + (1 - mu) gamma^3 / (1 + gamma)^3) / gamma^3 (Richardson 1980).
    """
    mu = float(mass_ratio)
    if not np.isfinite(mu) or not 0 < mu < 0.5:
        raise ValueError("mass_ratio must be in (0, 0.5)")
    roots = np.roots([1.0, 3.0 - mu, 3.0 - 2.0 * mu, -mu, -2.0 * mu, -mu])
    gamma = min(r.real for r in roots if abs(r.imag) < 1e-12 and r.real > 0)
    return float((mu + (1.0 - mu) * gamma ** 3 / (1.0 + gamma) ** 3) / gamma ** 3)


SUN_EARTH_MASS_RATIO = GM_EARTH_MOON_M3_S2 / (GM_SUN_M3_S2 + GM_EARTH_MOON_M3_S2)
SUN_EARTH_L2_C2 = l2_coefficient(SUN_EARTH_MASS_RATIO)                 # 3.9405
SUN_EARTH_L2_MEAN_MOTION_RADPS = mean_motion_from_period(SIDEREAL_YEAR_S)  # 1.991e-7 rad/s


def _state(state) -> np.ndarray:
    value = np.asarray(state, dtype=np.float64)
    if value.shape != (STATE_SIZE,) or not np.isfinite(value).all():
        raise ValueError("state must be six finite values: position_m (3) then velocity_mps (3)")
    return value


def _mean_motion(n: float) -> float:
    if not np.isfinite(n) or n < 0:
        raise ValueError("mean motion n must be finite and non-negative (rad/s)")
    return float(n)


def _c2(c2: float) -> float:
    if not np.isfinite(c2) or c2 <= 0:
        raise ValueError("c2 must be finite and positive (1 for CW, about 3.94 for Sun-Earth L2)")
    return float(c2)


def stiffness(c2: float = 1.0) -> tuple[float, float, float]:
    """Return the n^2 coefficients (radial, along-track, cross-track): (3, 0, -1) for CW."""
    c2 = _c2(c2)
    return 1.0 + 2.0 * c2, 1.0 - c2, -c2


# =============================================================================
# ACCELERATION TERMS
# =============================================================================
def cw_acceleration(state, n: float, c2: float = 1.0) -> np.ndarray:
    """Return the gravity-gradient plus Coriolis acceleration (m/s^2) for one Hill-frame state.

    x'' = (1 + 2 c2) n^2 x + 2 n y',  y'' = (1 - c2) n^2 y - 2 n x',  z'' = -c2 n^2 z  (c2 = 1: CW)
    """
    x, y, z, vx, vy, _ = _state(state)
    n = _mean_motion(n)
    kx, ky, kz = stiffness(c2)
    return np.array((kx * n * n * x + 2.0 * n * vy, ky * n * n * y - 2.0 * n * vx, kz * n * n * z))


def cw_derivative(state, n: float, control_acceleration=None, c2: float = 1.0) -> np.ndarray:
    """Return d(state)/dt: velocity, then relative-motion acceleration plus any applied acceleration (m/s^2)."""
    value = _state(state)
    acceleration = cw_acceleration(value, n, c2)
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


def linear_closed_form(state0, n: float, t_s: float, c2: float = 1.0) -> np.ndarray:
    """Return the exact unforced state at time t_s for any c2, as exp(A t) state0.

    c2 = 1 uses the CW formula above (its system matrix is defective); otherwise A has six distinct eigenvalues
    (a real saddle pair and two oscillation pairs for L2), so the exponential is taken through its eigenbasis.
    """
    state = _state(state0)
    n, c2 = _mean_motion(n), _c2(c2)
    if c2 == 1.0 or n == 0:
        return cw_closed_form(state, n, t_s)
    values, vectors = np.linalg.eig(system_matrix(n, c2))
    return np.real(vectors @ (np.exp(values * t_s) * np.linalg.solve(vectors, state)))


def system_matrix(n: float, c2: float = 1.0) -> np.ndarray:
    """Return A with d(state)/dt = A state for the unforced terms."""
    n = _mean_motion(n)
    kx, ky, kz = stiffness(c2)
    matrix = np.zeros((STATE_SIZE, STATE_SIZE))
    matrix[:3, 3:] = np.eye(3)
    matrix[3, 0], matrix[4, 1], matrix[5, 2] = kx * n * n, ky * n * n, kz * n * n
    matrix[3, 4], matrix[4, 3] = 2.0 * n, -2.0 * n
    return matrix


# =============================================================================
# RK4 REFERENCE INTEGRATOR
# =============================================================================
def rk4_trajectory(state0, *, n: float, dt_s: float, steps: int,
                   control: ControlAcceleration | None = None, c2: float = 1.0) -> np.ndarray:
    """Integrate relative motion (c2 = 1: CW) with fixed-step classical RK4; states have shape (steps + 1, 6).

    control(t_s, state) may return an applied acceleration (m/s^2), e.g. a recorded thrust / mass, so a
    flown PhysX trajectory can be replayed under the same inputs. Offline reference only.
    """
    state = _state(state0)
    n, c2 = _mean_motion(n), _c2(c2)
    if not np.isfinite(dt_s) or dt_s <= 0:
        raise ValueError("dt_s must be finite and positive")
    if type(steps) is not int or steps < 0:
        raise ValueError("steps must be a non-negative integer")

    def derivative(t, value):
        return cw_derivative(value, n, None if control is None else control(t, value), c2)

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
