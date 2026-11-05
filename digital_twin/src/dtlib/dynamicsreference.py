"""G1-22 dynamics reference: independent relative-motion, burn, attitude, frame-rate and time-scale fixtures, and the scorer a fast solver is held to.

Conventions are frame_reference_v1's: scalar-first unit quaternions of active rotations, R_XY maps components in frame Y
into frame X (v_X = R_XY v_Y), metres, seconds and TDB. A relative state is the inspector's centre of mass about the
target's, in J2000 mean ecliptic axes, unless a column names another frame.
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import linprog
from scipy.special import ellipj

from dtlib import dynamics, flightstate

SECONDS_PER_DAY = 86400.0
SPEED_OF_LIGHT_M_S = 299792458.0


# ---------------------------------------------------------------------------------------------------------------- windows


def hermite(t_knots: np.ndarray, pos: np.ndarray, vel: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray]:
    """Cubic Hermite position and its derivative at time t from knot positions and velocities on the last two axes (..., K, 3); refuses extrapolation."""
    if t < t_knots[0] - 1e-9 or t > t_knots[-1] + 1e-9:
        raise ValueError(f"time {t} s lies outside the window knots {t_knots[0]:.1f}..{t_knots[-1]:.1f} s; never extrapolate silently")
    i = int(np.clip(np.searchsorted(t_knots, t) - 1, 0, len(t_knots) - 2))
    h = t_knots[i + 1] - t_knots[i]
    s = (t - t_knots[i]) / h
    p0, p1, m0, m1 = pos[..., i, :], pos[..., i + 1, :], vel[..., i, :] * h, vel[..., i + 1, :] * h
    value = (2 * s**3 - 3 * s**2 + 1) * p0 + (s**3 - 2 * s**2 + s) * m0 + (-2 * s**3 + 3 * s**2) * p1 + (s**3 - s**2) * m1
    slope = ((6 * s**2 - 6 * s) * p0 + (3 * s**2 - 4 * s + 1) * m0 + (-6 * s**2 + 6 * s) * p1 + (3 * s**2 - 2 * s) * m1) / h
    return value, slope


@dataclass
class Window:
    """Sun-centred states of one target and its gravitating bodies over one fixture window, timed in seconds from the window epoch (TDB)."""

    craft: str
    epoch_jd_tdb: float
    t_knots_s: np.ndarray
    target_pos: np.ndarray
    target_vel: np.ndarray
    bodies: tuple[str, ...]
    gm: np.ndarray
    body_pos: np.ndarray
    body_vel: np.ndarray
    earth_index: int
    sun_index: int
    rel_pos: np.ndarray = field(init=False)
    rel_vel: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.t_knots_s = np.asarray(self.t_knots_s, dtype=np.float64)
        if not (self.body_pos.shape == self.body_vel.shape == (len(self.bodies), len(self.t_knots_s), 3)):
            raise ValueError(f"body arrays {self.body_pos.shape} disagree with {len(self.bodies)} bodies on {len(self.t_knots_s)} knots")
        if self.target_pos.shape != (len(self.t_knots_s), 3) or np.any(np.diff(self.t_knots_s) <= 0):
            raise ValueError("target knots must match the window grid, which must increase")
        # positions of each body relative to the target, so the Hermite of the difference is the difference of the Hermites
        self.rel_pos = self.body_pos - self.target_pos[None]
        self.rel_vel = self.body_vel - self.target_vel[None]

    def bodies_from_target(self, t: float) -> np.ndarray:
        """Return every body's position relative to the target at t, shape (B, 3)."""
        return hermite(self.t_knots_s, self.rel_pos, self.rel_vel, t)[0]

    def target_state(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        return hermite(self.t_knots_s, self.target_pos, self.target_vel, t)

    def body_state(self, index: int, t: float) -> tuple[np.ndarray, np.ndarray]:
        return hermite(self.t_knots_s, self.body_pos[index], self.body_vel[index], t)

    def sun_from_target(self, t: float) -> np.ndarray:
        return self.bodies_from_target(t)[self.sun_index]

    def decimated(self, every: int) -> Window:
        """The same window keeping every n-th knot, to measure what a coarser ephemeris grid costs the relative motion."""
        keep = np.arange(0, len(self.t_knots_s), every)
        if keep[-1] != len(self.t_knots_s) - 1:
            raise ValueError(f"{len(self.t_knots_s)} knots do not decimate evenly by {every}")
        return Window(craft=self.craft, epoch_jd_tdb=self.epoch_jd_tdb, t_knots_s=self.t_knots_s[keep], target_pos=self.target_pos[keep], target_vel=self.target_vel[keep], bodies=self.bodies,
                      gm=self.gm, body_pos=self.body_pos[:, keep], body_vel=self.body_vel[:, keep], earth_index=self.earth_index, sun_index=self.sun_index)


def window_from_tables(craft: str, epoch_tdb: pd.Timestamp, target: pd.DataFrame, bodies: dict[str, pd.DataFrame | None], gm: dict[str, float], au_m: float) -> Window:
    """Build a window from sun-centred Horizons vector tables on one grid (AU, AU/day); a body mapped to None is the Sun itself at the origin.

    Knot times come from the tables' TDB calendar stamps, exact to the microsecond, rather than their nine-decimal Julian dates.
    """
    au_per_day = au_m / SECONDS_PER_DAY
    stamps = pd.to_datetime(target["datetime_tdb"])
    names = tuple(bodies)
    pos = np.zeros((len(names), len(stamps), 3))
    vel = np.zeros((len(names), len(stamps), 3))
    for index, name in enumerate(names):
        table = bodies[name]
        if table is None:
            continue
        if not (pd.to_datetime(table["datetime_tdb"]).to_numpy() == stamps.to_numpy()).all():
            raise ValueError(f"{name} table is not on the {craft} window grid")
        pos[index] = table[["x", "y", "z"]].to_numpy(dtype=np.float64) * au_m
        vel[index] = table[["vx", "vy", "vz"]].to_numpy(dtype=np.float64) * au_per_day
    sun = [index for index, name in enumerate(names) if bodies[name] is None]
    if len(sun) != 1 or "Earth" not in names:
        raise ValueError("a window needs exactly one Sun at the origin and an Earth")
    t_knots = ((stamps - pd.Timestamp(epoch_tdb)).dt.total_seconds()).to_numpy(dtype=np.float64)
    return Window(craft=craft, epoch_jd_tdb=float(pd.Timestamp(epoch_tdb).to_julian_date()), t_knots_s=t_knots, target_pos=target[["x", "y", "z"]].to_numpy(dtype=np.float64) * au_m,
                  target_vel=target[["vx", "vy", "vz"]].to_numpy(dtype=np.float64) * au_per_day, bodies=names, gm=np.array([gm[name] for name in names], dtype=np.float64),
                  body_pos=pos, body_vel=vel, earth_index=names.index("Earth"), sun_index=sun[0])


def measured_non_gravitational(window: Window, *, maneuver_m_s2: float) -> dict[str, Any]:
    """The target's own non-gravitational acceleration: central differences of its tabulated velocity minus the modelled point-mass gravity at interior knots.

    Knots whose residual exceeds the maneuver level are counted and left out; the quiet residuals give the median vector.
    """
    t = window.t_knots_s
    measured = (window.target_vel[2:] - window.target_vel[:-2]) / (t[2:] - t[:-2])[:, None]
    modelled = np.array([heliocentric_gravity(window.target_pos[i], window.body_pos[:, i], window.gm, window.sun_index) for i in range(1, len(t) - 1)])
    residual = measured - modelled
    magnitude = np.linalg.norm(residual, axis=1)
    quiet = magnitude <= maneuver_m_s2
    if quiet.sum() < 3:
        raise ValueError(f"{window.craft}: only {int(quiet.sum())} quiet knots in the window; cannot measure the non-gravitational acceleration")
    vector = np.median(residual[quiet], axis=0)
    antisun = window.target_pos[1:-1][quiet] / np.linalg.norm(window.target_pos[1:-1][quiet], axis=1)[:, None]
    angles = np.degrees(np.arctan2(np.linalg.norm(np.cross(residual[quiet], antisun), axis=1), np.einsum("ij,ij->i", residual[quiet], antisun)))
    spread = np.linalg.norm(residual[quiet] - vector[None], axis=1)
    return {"vector_m_s2": vector, "magnitude_m_s2": float(np.linalg.norm(vector)), "quiet_knots": int(quiet.sum()), "event_knots": int((~quiet).sum()),
            "antisun_angle_median_deg": float(np.median(angles)), "fraction_of_gravity_median": float(np.median(magnitude[quiet] / np.linalg.norm(modelled[quiet], axis=1))),
            "spread_p95_m_s2": float(np.percentile(spread, 95)), "modelled_gravity_m_s2": float(np.median(np.linalg.norm(modelled, axis=1)))}


# ----------------------------------------------------------------------------------------------------------------- forces


def battin_f(q: np.ndarray) -> np.ndarray:
    """Return (1 + q)^(3/2) - 1 in the cancellation-free form q (3 + 3q + q^2) / (1 + (1 + q)^(3/2))."""
    q = np.asarray(q, dtype=np.float64)
    return q * (3.0 + 3.0 * q + q * q) / (1.0 + (1.0 + q) ** 1.5)


def differential_gravity(rho: np.ndarray, d: np.ndarray, gm: np.ndarray) -> np.ndarray:
    """Inspector minus target point-mass acceleration from bodies at d (relative to the target), in the closed form with no cancellation.

    With q = rho . (rho - 2 d) / |d|^2 the exact difference mu [(d - rho)/|d - rho|^3 - d/|d|^3] is -mu (f(q) d + rho) / (|d|^3 (1 + f(q))).
    """
    rho = np.asarray(rho, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)
    d2 = np.einsum("bi,bi->b", d, d)
    q = np.einsum("bi,bi->b", np.broadcast_to(rho, d.shape), np.broadcast_to(rho, d.shape) - 2.0 * d) / d2
    f = battin_f(q)
    return -np.einsum("b,bi->i", gm / (d2**1.5 * (1.0 + f)), f[:, None] * d + rho[None, :])


def differential_gravity_longdouble(rho: np.ndarray, d: np.ndarray, gm: np.ndarray) -> np.ndarray:
    """The same difference evaluated directly, each Newton term in extended precision before subtracting."""
    r = np.asarray(rho, dtype=np.longdouble)
    dd = np.asarray(d, dtype=np.longdouble)
    mu = np.asarray(gm, dtype=np.longdouble)
    s = dd - r[None, :]
    s3 = np.sum(s * s, axis=1) ** np.longdouble(1.5)
    d3 = np.sum(dd * dd, axis=1) ** np.longdouble(1.5)
    return np.asarray(np.sum(mu[:, None] * (s / s3[:, None] - dd / d3[:, None]), axis=0), dtype=np.float64)


def tidal_tensor(d: np.ndarray, gm: np.ndarray) -> np.ndarray:
    """First-order gravity gradient about the target, sum of mu (3 d d^T - |d|^2 I) / |d|^5, so the linear model is a = T rho."""
    d = np.asarray(d, dtype=np.float64)
    n = np.linalg.norm(d, axis=1)
    u = d / n[:, None]
    return np.einsum("b,bij->ij", gm / n**3, 3.0 * np.einsum("bi,bj->bij", u, u) - np.eye(3)[None])


def srp_coefficient(solar_constant_w_m2: float, au_m: float, cr: float, area_m2: float, mass_kg: float) -> float:
    """Return the cannonball constant k with acceleration k / r^2 away from the Sun: S AU^2 / c times C_R A / m."""
    return solar_constant_w_m2 * au_m**2 / SPEED_OF_LIGHT_M_S * cr * area_m2 / mass_kg


def cannonball(sun_from_body: np.ndarray, k_srp: float) -> np.ndarray:
    """Radiation-pressure acceleration of a cannonball with constant k, directed away from the Sun."""
    s = np.asarray(sun_from_body, dtype=np.float64)
    r2 = float(s @ s)
    return -k_srp * s / (r2 * np.sqrt(r2))


def heliocentric_gravity(r: np.ndarray, bodies_sun: np.ndarray, gm: np.ndarray, sun_index: int) -> np.ndarray:
    """Acceleration of a point in sun-centred axes: the Sun's pull plus each other body's direct and indirect terms."""
    r = np.asarray(r, dtype=np.float64)
    acc = -gm[sun_index] * r / np.linalg.norm(r) ** 3
    for k in range(len(gm)):
        if k == sun_index:
            continue
        delta = bodies_sun[k] - r
        acc = acc + gm[k] * (delta / np.linalg.norm(delta) ** 3 - bodies_sun[k] / np.linalg.norm(bodies_sun[k]) ** 3)
    return acc


def mean_projected_area(bounds_m: np.ndarray) -> float:
    """Cauchy's mean projected area of the convex bounding box, its surface area over four."""
    lo, hi = np.asarray(bounds_m, dtype=np.float64)
    a, b, c = hi - lo
    return float(2.0 * (a * b + b * c + a * c) / 4.0)


# ------------------------------------------------------------------------------------------------------------------ cases


@dataclass(frozen=True)
class Burn:
    """A thrust arc held fixed in inertial axes: finite with mass flow at the exhaust speed, or impulsive at t_on."""

    kind: str
    t_on_s: float
    duration_s: float
    force_n: tuple[float, float, float] = (0.0, 0.0, 0.0)
    exhaust_speed_m_s: float = 0.0
    delta_v_m_s: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @property
    def t_off_s(self) -> float:
        return self.t_on_s + self.duration_s

    @property
    def mass_flow_kg_s(self) -> float:
        return float(np.linalg.norm(self.force_n)) / self.exhaust_speed_m_s if self.kind == "finite" else 0.0


@dataclass(frozen=True)
class Case:
    """One relative-motion fixture: initial state, forces switched on, the target's measured non-gravitational acceleration and an optional burn."""

    case_id: str
    craft: str
    window: int
    rho0_m: tuple[float, float, float]
    v0_m_s: tuple[float, float, float]
    mass0_kg: float
    k_srp: float
    a_ng_target_m_s2: tuple[float, float, float]
    gravity: bool = True
    srp: bool = True
    burn: Burn | None = None
    family: str = "free_drift"


def relative_acceleration(window: Window, case: Case, t: float, rho: np.ndarray, mass: float, *, formulation: str = "battin", thrust: bool = False) -> np.ndarray:
    """Inspector minus target acceleration at t: differential gravity, differential radiation pressure and the burn's thrust."""
    acc = np.zeros(3)
    if case.gravity or case.srp:
        d = window.bodies_from_target(t)
        if case.gravity:
            if formulation == "battin":
                acc = acc + differential_gravity(rho, d, window.gm)
            elif formulation == "longdouble":
                acc = acc + differential_gravity_longdouble(rho, d, window.gm)
            elif formulation == "linear":
                acc = acc + tidal_tensor(d, window.gm) @ rho
            else:
                raise ValueError(f"unknown gravity formulation {formulation}")
        if case.srp:
            acc = acc + cannonball(d[window.sun_index] - rho, case.k_srp) - np.asarray(case.a_ng_target_m_s2)
    if thrust and case.burn is not None and case.burn.kind == "finite":
        acc = acc + np.asarray(case.burn.force_n) / mass
    return acc


def _segments(case: Case, horizon_s: float) -> list[tuple[float, float, bool]]:
    """Split the horizon at burn edges so an adaptive integrator never steps across a thrust discontinuity."""
    if case.burn is None:
        return [(0.0, horizon_s, False)]
    on, off = case.burn.t_on_s, case.burn.t_off_s if case.burn.kind == "finite" else case.burn.t_on_s
    if not 0.0 < on <= off < horizon_s:
        raise ValueError(f"burn {case.burn} must lie inside the horizon {horizon_s} s")
    pieces = [(0.0, on, False)]
    if off > on:
        pieces.append((on, off, True))
    pieces.append((off, horizon_s, False))
    return pieces


def propagate_relative(window: Window, case: Case, t_eval: np.ndarray, *, rtol: float, atol_pos_m: float, atol_vel_m_s: float, max_step_s: float, formulation: str = "battin") -> np.ndarray:
    """Propagate the relative state [rho, rho_dot, mass] with DOP853 and return it at t_eval, shape (T, 7)."""
    t_eval = np.asarray(t_eval, dtype=np.float64)
    horizon = float(t_eval[-1])
    state = np.concatenate((np.asarray(case.rho0_m, float), np.asarray(case.v0_m_s, float), [case.mass0_kg]))
    out = np.full((len(t_eval), 7), np.nan)
    for lo, hi, thrust in _segments(case, horizon):
        if case.burn is not None and case.burn.kind == "impulsive" and lo == case.burn.t_on_s:
            state = state.copy()
            state[3:6] += np.asarray(case.burn.delta_v_m_s)
        mdot = case.burn.mass_flow_kg_s if (thrust and case.burn is not None) else 0.0

        def rhs(t: float, y: np.ndarray, thrust: bool = thrust, mdot: float = mdot) -> np.ndarray:
            return np.concatenate((y[3:6], relative_acceleration(window, case, t, y[:3], y[6], formulation=formulation, thrust=thrust), [-mdot]))

        inside = (t_eval >= lo) & (t_eval <= hi)
        t_segment = np.union1d(t_eval[inside], [hi])
        solution = solve_ivp(rhs, (lo, hi), state, method="DOP853", t_eval=t_segment, rtol=rtol, atol=[atol_pos_m] * 3 + [atol_vel_m_s] * 3 + [1e-12], max_step=max_step_s)
        if not solution.success:
            raise RuntimeError(f"{case.case_id}: relative propagation failed: {solution.message}")
        values = solution.y.T
        out[inside] = values[np.searchsorted(t_segment, t_eval[inside])]
        state = values[-1]
    if np.isnan(out).any():
        raise RuntimeError(f"{case.case_id}: an output epoch was not covered by any segment")
    return out


def propagate_heliocentric_pair(window: Window, case: Case, t_eval: np.ndarray, *, rtol: float, atol_pos_m: float, atol_vel_m_s: float, max_step_s: float) -> np.ndarray:
    """Propagate target and inspector separately in sun-centred axes and return their difference [rho, rho_dot], shape (T, 6)."""
    if case.burn is not None:
        raise ValueError("the heliocentric pair cross-check runs on free-drift cases only")
    r_t, v_t = window.target_state(0.0)
    state = np.concatenate((r_t, v_t, r_t + np.asarray(case.rho0_m), v_t + np.asarray(case.v0_m_s)))
    a_ng_t = np.asarray(case.a_ng_target_m_s2)

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        bodies = np.array([window.body_state(k, t)[0] for k in range(len(window.bodies))])
        a_t = heliocentric_gravity(y[0:3], bodies, window.gm, window.sun_index) if case.gravity else np.zeros(3)
        a_i = heliocentric_gravity(y[6:9], bodies, window.gm, window.sun_index) if case.gravity else np.zeros(3)
        if case.srp:
            a_t = a_t + a_ng_t
            a_i = a_i + cannonball(bodies[window.sun_index] - y[6:9], case.k_srp)
        return np.concatenate((y[3:6], a_t, y[9:12], a_i))

    solution = solve_ivp(rhs, (0.0, float(t_eval[-1])), state, method="DOP853", t_eval=t_eval, rtol=rtol, atol=([atol_pos_m] * 3 + [atol_vel_m_s] * 3) * 2, max_step=max_step_s)
    if not solution.success:
        raise RuntimeError(f"{case.case_id}: heliocentric pair propagation failed: {solution.message}")
    y = solution.y.T
    return np.hstack((y[:, 6:9] - y[:, 0:3], y[:, 9:12] - y[:, 3:6]))


# --------------------------------------------------------------------------------------------------------- rotating frame


def rotating_axes(window: Window, t: float) -> np.ndarray:
    """R_IR of the rotating Sun-Earth frame at t: columns radial (Sun to Earth), along-track and orbit normal."""
    p, v = window.body_state(window.earth_index, t)
    sun_p, sun_v = window.body_state(window.sun_index, t)
    return flightstate.rotating_frame_axes((p - sun_p)[None], (v - sun_v)[None])[0]


def target_body_axes(window: Window, t: float, target_dir_ecl: np.ndarray, roll_rad: float) -> np.ndarray:
    """R_IB of the constructed target attitude at t: boresight at the fixed target, sunward transverse +X, roll about the boresight."""
    return flightstate.target_frame(window.sun_from_target(t), target_dir_ecl, roll_rad)


def vee(m: np.ndarray) -> np.ndarray:
    return np.array([m[2, 1], m[0, 2], m[1, 0]])


def frame_rate(axes_fn, t: float, step_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Angular velocity of a frame R_IF(t) in inertial and frame components, from the central difference of its axes."""
    r_minus, r0, r_plus = axes_fn(t - step_s), axes_fn(t), axes_fn(t + step_s)
    r_dot = (r_plus - r_minus) / (2.0 * step_s)
    skew = r_dot @ r0.T
    omega_inertial = vee(0.5 * (skew - skew.T))
    return omega_inertial, r0.T @ omega_inertial


def frame_rate_and_accel(axes_fn, t: float, step_s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Frame components of the angular velocity and its rate, and the axes, for the rotating-frame equations."""
    w_minus = frame_rate(axes_fn, t - step_s, step_s)[1]
    w_plus = frame_rate(axes_fn, t + step_s, step_s)[1]
    return frame_rate(axes_fn, t, step_s)[1], (w_plus - w_minus) / (2.0 * step_s), axes_fn(t)


def to_frame(rho_i: np.ndarray, v_i: np.ndarray, r_if: np.ndarray, omega_inertial: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Carry an inertial relative state into a rotating frame, with the frame-rate term in the velocity."""
    return r_if.T @ rho_i, r_if.T @ (v_i - np.cross(omega_inertial, rho_i))


def from_frame(rho_f: np.ndarray, v_f: np.ndarray, r_if: np.ndarray, omega_inertial: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rho_i = r_if @ rho_f
    return rho_i, r_if @ v_f + np.cross(omega_inertial, rho_i)


@dataclass(frozen=True)
class FrameSet:
    """The fixed asset calibration and the constructed attitude knobs that, with a window, define every frame a state is carried into."""

    target_dir_ecl: np.ndarray
    roll_rad: float
    r_ba: np.ndarray
    com_asset_m: np.ndarray
    mu_ratio: float
    rate_step_s: float


def l2_point(window: Window, t: float, mu_ratio: float) -> tuple[np.ndarray, np.ndarray]:
    """Sun-centred position and velocity of the small-mass Sun-Earth L2 point, the Earth's heliocentric state scaled by 1 + (mu / 3)^(1/3)."""
    p, v = window.body_state(window.earth_index, t)
    scale = 1.0 + (mu_ratio / 3.0) ** (1.0 / 3.0)
    return p * scale, v * scale


def state_in_frames(window: Window, frames: FrameSet, t: float, rho_i: np.ndarray, v_i: np.ndarray) -> dict[str, np.ndarray]:
    """One relative state carried into every frame of the graph: inertial, heliocentric, rotating Sun-Earth, L2-centred rotating, target body and asset."""
    rho_i, v_i = np.asarray(rho_i, float), np.asarray(v_i, float)
    target_p, target_v = window.target_state(t)
    r_ir = rotating_axes(window, t)
    w_r = frame_rate(lambda s: rotating_axes(window, s), t, frames.rate_step_s)[0]
    r_ib = target_body_axes(window, t, frames.target_dir_ecl, frames.roll_rad)
    w_b = frame_rate(lambda s: target_body_axes(window, s, frames.target_dir_ecl, frames.roll_rad), t, frames.rate_step_s)[0]
    rho_r, v_r = to_frame(rho_i, v_i, r_ir, w_r)
    rho_b, v_b = to_frame(rho_i, v_i, r_ib, w_b)
    l2_p, l2_v = l2_point(window, t, frames.mu_ratio)
    insp_l2_r, insp_l2_v = to_frame(target_p + rho_i - l2_p, target_v + v_i - l2_v, r_ir, w_r)
    return {"rho_inertial_m": rho_i, "v_inertial_m_s": v_i, "inspector_sun_m": target_p + rho_i, "inspector_sun_m_s": target_v + v_i,
            "rho_rotating_m": rho_r, "v_rotating_m_s": v_r, "inspector_l2_rotating_m": insp_l2_r, "inspector_l2_rotating_m_s": insp_l2_v,
            "rho_body_m": rho_b, "v_body_m_s": v_b, "inspector_asset_m": frames.r_ba.T @ rho_b + frames.com_asset_m, "v_asset_m_s": frames.r_ba.T @ v_b,
            "rotating_rate_inertial_rad_s": w_r, "body_rate_inertial_rad_s": w_b, "r_ir": r_ir, "r_ib": r_ib}


def state_round_trip(window: Window, frames: FrameSet, t: float, rho_i: np.ndarray, v_i: np.ndarray) -> dict[str, float]:
    """Carry a state into every frame and back to inertial, reporting the worst position and velocity residual per frame."""
    rep = state_in_frames(window, frames, t, rho_i, v_i)
    back_r = from_frame(rep["rho_rotating_m"], rep["v_rotating_m_s"], rep["r_ir"], rep["rotating_rate_inertial_rad_s"])
    rho_b = frames.r_ba @ (rep["inspector_asset_m"] - frames.com_asset_m)
    back_b = from_frame(rho_b, frames.r_ba @ rep["v_asset_m_s"], rep["r_ib"], rep["body_rate_inertial_rad_s"])
    target_p, target_v = window.target_state(t)
    l2_p, l2_v = l2_point(window, t, frames.mu_ratio)
    back_l2 = from_frame(rep["inspector_l2_rotating_m"], rep["inspector_l2_rotating_m_s"], rep["r_ir"], rep["rotating_rate_inertial_rad_s"])
    rho_l2 = back_l2[0] + l2_p - target_p
    v_l2 = back_l2[1] + l2_v - target_v
    return {"rotating_position_m": float(np.linalg.norm(back_r[0] - rho_i)), "rotating_velocity_m_s": float(np.linalg.norm(back_r[1] - v_i)),
            "asset_position_m": float(np.linalg.norm(back_b[0] - rho_i)), "asset_velocity_m_s": float(np.linalg.norm(back_b[1] - v_i)),
            "l2_position_m": float(np.linalg.norm(rho_l2 - rho_i)), "l2_velocity_m_s": float(np.linalg.norm(v_l2 - v_i))}


def frame_series(window: Window, frames: FrameSet, t_s: np.ndarray) -> dict[str, np.ndarray]:
    """Axes and inertial angular velocities of the rotating and target body frames at every output time of a window."""
    r_ir = np.array([rotating_axes(window, t) for t in t_s])
    w_r = np.array([frame_rate(lambda s: rotating_axes(window, s), t, frames.rate_step_s)[0] for t in t_s])
    r_ib = np.array([target_body_axes(window, t, frames.target_dir_ecl, frames.roll_rad) for t in t_s])
    w_b = np.array([frame_rate(lambda s: target_body_axes(window, s, frames.target_dir_ecl, frames.roll_rad), t, frames.rate_step_s)[0] for t in t_s])
    return {"r_ir": r_ir, "w_r": w_r, "r_ib": r_ib, "w_b": w_b}


def carry_series(series: dict[str, np.ndarray], states: np.ndarray, frame: str, *, rate_term: bool = True) -> np.ndarray:
    """Carry (T, 6) inertial relative states into the rotating or body frame with the frame-rate term, using precomputed axes."""
    axes, rate = (series["r_ir"], series["w_r"]) if frame == "rotating" else (series["r_ib"], series["w_b"])
    rho, v = states[:, :3], states[:, 3:6]
    return np.hstack((np.einsum("tji,tj->ti", axes, rho), np.einsum("tji,tj->ti", axes, v - np.cross(rate, rho) if rate_term else v)))


def velocity_consistency(series: dict[str, np.ndarray], t_s: np.ndarray, states: np.ndarray, frame: str) -> dict[str, float]:
    """Differentiate a trajectory's frame positions numerically against its transformed velocities, with and without the frame-rate term."""
    carried = carry_series(series, states, frame)
    naive = carry_series(series, states, frame, rate_term=False)
    numeric = (carried[2:, :3] - carried[:-2, :3]) / (t_s[2:] - t_s[:-2])[:, None]
    return {"with_rate_term_m_s": float(np.linalg.norm(numeric - carried[1:-1, 3:], axis=1).max()), "without_rate_term_m_s": float(np.linalg.norm(numeric - naive[1:-1, 3:], axis=1).max())}


_WORKER_WINDOWS: list[Window] = []


def _init_worker(windows: list[Window]) -> None:
    global _WORKER_WINDOWS
    _WORKER_WINDOWS = windows


def run_job(job: dict[str, Any]) -> dict[str, Any]:
    """Run one propagation in a worker process: the formulation job['kind'] for one case on its window, timed."""
    import os
    import time

    started = time.perf_counter()
    window = _WORKER_WINDOWS[job["window"]]
    if job.get("decimate"):
        window = window.decimated(job["decimate"])
    case, t_eval, controls, kind = job["case"], job["t_eval"], job["controls"], job["kind"]
    if kind in ("battin", "longdouble", "linear"):
        states = propagate_relative(window, case, t_eval, formulation=kind, **controls)
    elif kind == "pair":
        states = propagate_heliocentric_pair(window, case, t_eval, **controls)
    elif kind in ("rotating", "rotating_no_frame_terms"):
        states = propagate_rotating(window, case, t_eval, frame_terms=kind == "rotating", rate_step_s=job["rate_step_s"], **controls)
    else:
        raise ValueError(f"unknown job kind {kind}")
    return {"key": job["key"], "states": states, "elapsed_s": time.perf_counter() - started, "pid": os.getpid()}


def propagate_rotating(window: Window, case: Case, t_eval: np.ndarray, *, frame_terms: bool, rate_step_s: float, rtol: float, atol_pos_m: float, atol_vel_m_s: float, max_step_s: float) -> np.ndarray:
    """Propagate in the rotating Sun-Earth frame, with or without the Coriolis, centrifugal and Euler terms, and return inertial [rho, rho_dot]."""
    if case.burn is not None:
        raise ValueError("the rotating-frame formulation runs on free-drift cases only")

    def axes(t: float) -> np.ndarray:
        return rotating_axes(window, t)

    omega_i0 = frame_rate(axes, 0.0, rate_step_s)[0]
    rho_r, v_r = to_frame(np.asarray(case.rho0_m), np.asarray(case.v0_m_s), axes(0.0), omega_i0)

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        w, w_dot, r = frame_rate_and_accel(axes, t, rate_step_s)
        a_i = relative_acceleration(window, case, t, r @ y[:3], case.mass0_kg)
        a = r.T @ a_i
        if frame_terms:
            a = a - 2.0 * np.cross(w, y[3:6]) - np.cross(w, np.cross(w, y[:3])) - np.cross(w_dot, y[:3])
        return np.concatenate((y[3:6], a))

    solution = solve_ivp(rhs, (0.0, float(t_eval[-1])), np.concatenate((rho_r, v_r)), method="DOP853", t_eval=t_eval, rtol=rtol, atol=[atol_pos_m] * 3 + [atol_vel_m_s] * 3, max_step=max_step_s)
    if not solution.success:
        raise RuntimeError(f"{case.case_id}: rotating-frame propagation failed: {solution.message}")
    out = np.empty((len(t_eval), 6))
    for row, (t, y) in enumerate(zip(t_eval, solution.y.T, strict=True)):
        out[row, :3], out[row, 3:] = from_frame(y[:3], y[3:6], axes(t), frame_rate(axes, t, rate_step_s)[0])
    return out


# ------------------------------------------------------------------------------------------------------ fixed-step ladder


@dataclass
class Batch:
    """Every case of a fixed-step run flattened into arrays, with each window's body offsets on a shared uniform knot grid."""

    window_index: np.ndarray
    rho0: np.ndarray
    v0: np.ndarray
    mass0: np.ndarray
    k_srp: np.ndarray
    a_ng: np.ndarray
    gravity: np.ndarray
    srp: np.ndarray
    burn_on: np.ndarray
    burn_off: np.ndarray
    burn_force: np.ndarray
    burn_mdot: np.ndarray
    knot_t0: float
    knot_h: float
    rel_pos: np.ndarray
    rel_vel: np.ndarray
    gm: np.ndarray
    sun_index: int

    @classmethod
    def build(cls, windows: list[Window], cases: list[Case]) -> Batch:
        grids = [w.t_knots_s for w in windows]
        steps = np.concatenate([np.diff(g) for g in grids])
        if not all(len(g) == len(grids[0]) and np.allclose(g, grids[0], rtol=0.0, atol=1e-6) for g in grids) or np.ptp(steps) > 1e-6:
            raise ValueError("fixed-step batches need every window on one uniform knot grid")
        if len({len(w.gm) for w in windows}) != 1 or len({w.sun_index for w in windows}) != 1 or not all(np.array_equal(w.gm, windows[0].gm) for w in windows):
            raise ValueError("fixed-step batches need the same gravitating bodies in every window")
        for case in cases:
            if case.burn is not None and case.burn.kind != "finite":
                raise ValueError(f"{case.case_id}: the fixed-step ladder carries finite burns only")
        burns = [c.burn for c in cases]
        return cls(
            window_index=np.array([c.window for c in cases], dtype=np.int32), rho0=np.array([c.rho0_m for c in cases]), v0=np.array([c.v0_m_s for c in cases]), mass0=np.array([c.mass0_kg for c in cases]),
            k_srp=np.array([c.k_srp for c in cases]), a_ng=np.array([c.a_ng_target_m_s2 for c in cases]), gravity=np.array([float(c.gravity) for c in cases]), srp=np.array([float(c.srp) for c in cases]),
            burn_on=np.array([b.t_on_s if b else np.inf for b in burns]), burn_off=np.array([b.t_off_s if b else np.inf for b in burns]), burn_force=np.array([b.force_n if b else (0.0, 0.0, 0.0) for b in burns]),
            burn_mdot=np.array([b.mass_flow_kg_s if b else 0.0 for b in burns]), knot_t0=float(grids[0][0]), knot_h=float(steps[0]),
            rel_pos=np.stack([w.rel_pos for w in windows]), rel_vel=np.stack([w.rel_vel for w in windows]), gm=np.asarray(windows[0].gm, float), sun_index=int(windows[0].sun_index),
        )


def _batch_accel(xp, b: Batch, a: dict[str, Any], t: float, rho, mass, t_hold: float):
    """Acceleration and mass flow of every case at one time in array module xp; the thrust is held from the step start t_hold, as a command is held over a step."""
    k = int(np.clip(np.floor((t - b.knot_t0) / b.knot_h), 0, b.rel_pos.shape[2] - 2))
    s = (t - (b.knot_t0 + k * b.knot_h)) / b.knot_h
    h = b.knot_h
    d_all = (2 * s**3 - 3 * s**2 + 1) * a["rel_pos"][:, :, k] + (s**3 - 2 * s**2 + s) * h * a["rel_vel"][:, :, k] + (-2 * s**3 + 3 * s**2) * a["rel_pos"][:, :, k + 1] + (s**3 - s**2) * h * a["rel_vel"][:, :, k + 1]
    d = d_all[a["window_index"]]
    d2 = xp.sum(d * d, axis=2)
    q = xp.sum(rho[:, None, :] * (rho[:, None, :] - 2.0 * d), axis=2) / d2
    f = q * (3.0 + 3.0 * q + q * q) / (1.0 + (1.0 + q) ** 1.5)
    grav = -xp.sum((a["gm"][None, :] / (d2**1.5 * (1.0 + f)))[:, :, None] * (f[:, :, None] * d + rho[:, None, :]), axis=1)
    s_vec = d[:, b.sun_index, :] - rho
    r2 = xp.sum(s_vec * s_vec, axis=1)
    srp = -(a["k_srp"] / (r2 * xp.sqrt(r2)))[:, None] * s_vec - a["a_ng"]
    on = ((t_hold >= a["burn_on"]) & (t_hold < a["burn_off"])).astype(rho.dtype)
    thrust = (on / mass)[:, None] * a["burn_force"]
    return a["gravity"][:, None] * grav + a["srp"][:, None] * srp + thrust, on * a["burn_mdot"]


def fixed_step_numpy(b: Batch, dt_s: float, n_steps: int, out_every: int, scheme: str, xp=np) -> np.ndarray:
    """Fixed-step RK4 or semi-implicit Euler over every case at once in array module xp; returns (n_out, N, 6) at t = k dt out_every."""
    if n_steps % out_every:
        raise ValueError(f"{n_steps} steps do not divide into outputs every {out_every} steps")
    a = {name: xp.asarray(getattr(b, name)) for name in ("window_index", "k_srp", "a_ng", "gravity", "srp", "burn_on", "burn_off", "burn_force", "burn_mdot", "rel_pos", "rel_vel", "gm")}
    rho, vel, mass = xp.asarray(b.rho0).copy(), xp.asarray(b.v0).copy(), xp.asarray(b.mass0).copy()
    outs = [xp.concatenate((rho, vel), axis=1)]
    for step in range(n_steps):
        t = step * dt_s
        if scheme == "rk4":
            a1, m1 = _batch_accel(xp, b, a, t, rho, mass, t)
            v2 = vel + 0.5 * dt_s * a1
            a2, m2 = _batch_accel(xp, b, a, t + 0.5 * dt_s, rho + 0.5 * dt_s * vel, mass - 0.5 * dt_s * m1, t)
            v3 = vel + 0.5 * dt_s * a2
            a3, m3 = _batch_accel(xp, b, a, t + 0.5 * dt_s, rho + 0.5 * dt_s * v2, mass - 0.5 * dt_s * m2, t)
            v4 = vel + dt_s * a3
            a4, m4 = _batch_accel(xp, b, a, t + dt_s, rho + dt_s * v3, mass - dt_s * m3, t)
            rho = rho + dt_s / 6.0 * (vel + 2.0 * v2 + 2.0 * v3 + v4)
            vel = vel + dt_s / 6.0 * (a1 + 2.0 * a2 + 2.0 * a3 + a4)
            mass = mass - dt_s / 6.0 * (m1 + 2.0 * m2 + 2.0 * m3 + m4)
        elif scheme == "symplectic_euler":
            a1, m1 = _batch_accel(xp, b, a, t, rho, mass, t)
            vel = vel + dt_s * a1
            rho = rho + dt_s * vel
            mass = mass - dt_s * m1
        else:
            raise ValueError(f"unknown fixed-step scheme {scheme}")
        if (step + 1) % out_every == 0:
            outs.append(xp.concatenate((rho, vel), axis=1))
    stacked = xp.stack(outs)
    return stacked.get() if hasattr(stacked, "get") else np.asarray(stacked)


CUDA_SOURCE = r"""
__device__ void accel(int i, double t, double t_hold, const double* rho, double mass, double* acc, double* mdot,
  const int* win, const double* rel_pos, const double* rel_vel, const double* gm, int nb, int nk, double t0, double h, int sun,
  const double* k_srp, const double* a_ng, const double* grav_on, const double* srp_on,
  const double* b_on, const double* b_off, const double* b_force, const double* b_mdot) {
  int k = (int)floor((t - t0) / h); if (k < 0) k = 0; if (k > nk - 2) k = nk - 2;
  double s = (t - (t0 + k * h)) / h;
  double h00 = 2*s*s*s - 3*s*s + 1, h10 = (s*s*s - 2*s*s + s) * h, h01 = -2*s*s*s + 3*s*s, h11 = (s*s*s - s*s) * h;
  double g[3] = {0.0, 0.0, 0.0}, sv[3] = {0.0, 0.0, 0.0};
  int w = win[i];
  for (int b = 0; b < nb; b++) {
    double d[3];
    for (int c = 0; c < 3; c++) {
      long base = (((long)w * nb + b) * nk + k) * 3 + c;
      d[c] = h00 * rel_pos[base] + h10 * rel_vel[base] + h01 * rel_pos[base + 3] + h11 * rel_vel[base + 3];
    }
    double d2 = d[0]*d[0] + d[1]*d[1] + d[2]*d[2];
    double q = (rho[0]*(rho[0] - 2*d[0]) + rho[1]*(rho[1] - 2*d[1]) + rho[2]*(rho[2] - 2*d[2])) / d2;
    double one_q = 1.0 + q;
    double f = q * (3.0 + 3.0*q + q*q) / (1.0 + one_q * sqrt(one_q));
    double coef = gm[b] / (d2 * sqrt(d2) * (1.0 + f));
    for (int c = 0; c < 3; c++) g[c] -= coef * (f * d[c] + rho[c]);
    if (b == sun) for (int c = 0; c < 3; c++) sv[c] = d[c] - rho[c];
  }
  double r2 = sv[0]*sv[0] + sv[1]*sv[1] + sv[2]*sv[2];
  double ks = k_srp[i] / (r2 * sqrt(r2));
  double on = (t_hold >= b_on[i] && t_hold < b_off[i]) ? 1.0 : 0.0;
  for (int c = 0; c < 3; c++) acc[c] = grav_on[i] * g[c] + srp_on[i] * (-ks * sv[c] - a_ng[3*i + c]) + on * b_force[3*i + c] / mass;
  *mdot = on * b_mdot[i];
}

extern "C" __global__ void propagate(int n, int nb, int nk, double t0, double h, int sun,
  const int* win, const double* rel_pos, const double* rel_vel, const double* gm,
  const double* rho0, const double* v0, const double* m0, const double* k_srp, const double* a_ng,
  const double* grav_on, const double* srp_on, const double* b_on, const double* b_off, const double* b_force, const double* b_mdot,
  double dt, long n_steps, int out_every, int scheme, double* out) {
  int i = blockDim.x * blockIdx.x + threadIdx.x; if (i >= n) return;
  double r[3] = {rho0[3*i], rho0[3*i+1], rho0[3*i+2]}, v[3] = {v0[3*i], v0[3*i+1], v0[3*i+2]}, m = m0[i];
  for (int c = 0; c < 3; c++) { out[6*i + c] = r[c]; out[6*i + 3 + c] = v[c]; }
  long slot = 1;
  for (long step = 0; step < n_steps; step++) {
    double t = step * dt;
    if (scheme == 0) {
      double a1[3], a2[3], a3[3], a4[3], m1, m2, m3, m4, x[3], v2[3], v3[3], v4[3];
      accel(i, t, t, r, m, a1, &m1, win, rel_pos, rel_vel, gm, nb, nk, t0, h, sun, k_srp, a_ng, grav_on, srp_on, b_on, b_off, b_force, b_mdot);
      for (int c = 0; c < 3; c++) { x[c] = r[c] + 0.5*dt*v[c]; v2[c] = v[c] + 0.5*dt*a1[c]; }
      accel(i, t + 0.5*dt, t, x, m - 0.5*dt*m1, a2, &m2, win, rel_pos, rel_vel, gm, nb, nk, t0, h, sun, k_srp, a_ng, grav_on, srp_on, b_on, b_off, b_force, b_mdot);
      for (int c = 0; c < 3; c++) { x[c] = r[c] + 0.5*dt*v2[c]; v3[c] = v[c] + 0.5*dt*a2[c]; }
      accel(i, t + 0.5*dt, t, x, m - 0.5*dt*m2, a3, &m3, win, rel_pos, rel_vel, gm, nb, nk, t0, h, sun, k_srp, a_ng, grav_on, srp_on, b_on, b_off, b_force, b_mdot);
      for (int c = 0; c < 3; c++) { x[c] = r[c] + dt*v3[c]; v4[c] = v[c] + dt*a3[c]; }
      accel(i, t + dt, t, x, m - dt*m3, a4, &m4, win, rel_pos, rel_vel, gm, nb, nk, t0, h, sun, k_srp, a_ng, grav_on, srp_on, b_on, b_off, b_force, b_mdot);
      for (int c = 0; c < 3; c++) { r[c] += dt/6.0*(v[c] + 2*v2[c] + 2*v3[c] + v4[c]); v[c] += dt/6.0*(a1[c] + 2*a2[c] + 2*a3[c] + a4[c]); }
      m -= dt/6.0*(m1 + 2*m2 + 2*m3 + m4);
    } else {
      double a1[3], m1;
      accel(i, t, t, r, m, a1, &m1, win, rel_pos, rel_vel, gm, nb, nk, t0, h, sun, k_srp, a_ng, grav_on, srp_on, b_on, b_off, b_force, b_mdot);
      for (int c = 0; c < 3; c++) { v[c] += dt*a1[c]; r[c] += dt*v[c]; }
      m -= dt*m1;
    }
    if ((step + 1) % out_every == 0) {
      for (int c = 0; c < 3; c++) { out[(slot*n + i)*6 + c] = r[c]; out[(slot*n + i)*6 + 3 + c] = v[c]; }
      slot++;
    }
  }
}
"""


def fixed_step_cuda(b: Batch, dt_s: float, n_steps: int, out_every: int, scheme: str, block: int = 64) -> np.ndarray:
    """The same fixed-step schemes as one fused CUDA launch, one thread per case and the whole time loop in the kernel."""
    import cupy as cp

    if n_steps % out_every:
        raise ValueError(f"{n_steps} steps do not divide into outputs every {out_every} steps")
    kernel = cp.RawKernel(CUDA_SOURCE, "propagate")
    n = len(b.mass0)
    n_out = n_steps // out_every + 1
    out = cp.zeros((n_out, n, 6), dtype=cp.float64)

    def dev(a, dtype=cp.float64):
        return cp.ascontiguousarray(cp.asarray(a, dtype=dtype))

    on = np.where(np.isfinite(b.burn_on), b.burn_on, 1e300)
    off = np.where(np.isfinite(b.burn_off), b.burn_off, 1e300)
    args = (np.int32(n), np.int32(b.rel_pos.shape[1]), np.int32(b.rel_pos.shape[2]), np.float64(b.knot_t0), np.float64(b.knot_h), np.int32(b.sun_index),
            dev(b.window_index, cp.int32), dev(b.rel_pos), dev(b.rel_vel), dev(b.gm), dev(b.rho0), dev(b.v0), dev(b.mass0), dev(b.k_srp), dev(b.a_ng),
            dev(b.gravity), dev(b.srp), dev(on), dev(off), dev(b.burn_force), dev(b.burn_mdot), np.float64(dt_s), np.int64(n_steps), np.int32(out_every),
            np.int32({"rk4": 0, "symplectic_euler": 1}[scheme]), out)
    kernel(((n + block - 1) // block,), (block,), args)
    cp.cuda.Device().synchronize()
    return out.get()


def observed_order(errors: np.ndarray, steps: np.ndarray) -> np.ndarray:
    """Observed convergence order between consecutive rungs, log(e_coarse / e_fine) / log(dt_coarse / dt_fine)."""
    e, h = np.asarray(errors, float), np.asarray(steps, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(e[:-1] / e[1:]) / np.log(h[:-1] / h[1:])


# ----------------------------------------------------------------------------------------------------------------- burns


def thruster_matrix(thrusters: list[dict[str, Any]], com_body_m: np.ndarray) -> np.ndarray:
    """Columns [force; torque about the centre of mass] per unit thrust of each thruster, in body axes."""
    com = np.asarray(com_body_m, dtype=np.float64)
    cols = []
    for th in thrusters:
        d = flightstate.unit(np.asarray(th["thrust_direction_body"], float))
        p = np.asarray(th["position_body_m"], float)
        cols.append(np.concatenate((d, np.cross(p - com, d))))
    return np.array(cols).T


def allocate_pure_force(matrix: np.ndarray, max_thrust_n: np.ndarray, direction_body: np.ndarray) -> dict[str, Any]:
    """Duty cycles in [0, 1] giving the largest force along a body direction with no torque and no off-axis force, a linear program on the actual lever arms."""
    e = flightstate.unit(direction_body)
    scaled = matrix * np.asarray(max_thrust_n, float)[None, :]
    n = scaled.shape[1]
    equality = np.hstack((scaled, -np.concatenate((e, np.zeros(3)))[:, None]))
    result = linprog(c=np.r_[np.zeros(n), -1.0], A_eq=equality, b_eq=np.zeros(6), bounds=[(0.0, 1.0)] * n + [(0.0, None)], method="highs")
    if not result.success or result.x[-1] <= 0:
        return {"feasible": False, "duty": np.zeros(n), "force_body_n": np.zeros(3), "torque_body_nm": np.zeros(3), "status": str(result.message)}
    duty = np.clip(result.x[:n], 0.0, 1.0)
    wrench = scaled @ duty
    return {"feasible": True, "duty": duty, "force_body_n": wrench[:3], "torque_body_nm": wrench[3:], "status": str(result.message), "direction_error_rad": float(np.arctan2(np.linalg.norm(np.cross(wrench[:3], e)), wrench[:3] @ e))}


def tsiolkovsky(force_n: float, mass0_kg: float, exhaust_speed_m_s: float, t_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Speed and distance gained along the thrust after t seconds of a constant-thrust burn with mass flow F / c, from rest."""
    t = np.asarray(t_s, dtype=np.float64)
    mdot = force_n / exhaust_speed_m_s
    frac = 1.0 - mdot * t / mass0_kg
    if np.any(frac <= 0):
        raise ValueError("the burn would exhaust the vehicle mass")
    speed = -exhaust_speed_m_s * np.log(frac)
    distance = exhaust_speed_m_s * ((mass0_kg / mdot - t) * np.log(frac) + t)
    return speed, distance


def burn_duration_for(delta_v_m_s: float, force_n: float, mass0_kg: float, exhaust_speed_m_s: float) -> float:
    """Burn time that yields a speed change at constant thrust with mass flow, inverting the rocket equation."""
    mdot = force_n / exhaust_speed_m_s
    return float(mass0_kg / mdot * (1.0 - np.exp(-delta_v_m_s / exhaust_speed_m_s)))


# --------------------------------------------------------------------------------------------------------------- attitude


def attitude_rhs(inertia: np.ndarray, torque_body_fn):
    """Euler's equations and quaternion kinematics, state [q (w, x, y, z) of R_IB, omega in body axes]."""
    inv = np.linalg.inv(inertia)

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        q, w = y[:4], y[4:7]
        tau = torque_body_fn(t, q)
        w_dot = inv @ (tau - np.cross(w, inertia @ w))
        q_dot = 0.5 * dynamics.quat_multiply(q, np.r_[0.0, w])
        return np.concatenate((q_dot, w_dot))

    return rhs


def propagate_attitude(inertia: np.ndarray, q0: np.ndarray, w0: np.ndarray, torque_body_fn, t_eval: np.ndarray, *, rtol: float, atol: float, max_step_s: float) -> np.ndarray:
    solution = solve_ivp(attitude_rhs(np.asarray(inertia, float), torque_body_fn), (0.0, float(t_eval[-1])), np.concatenate((q0, w0)), method="DOP853", t_eval=t_eval, rtol=rtol, atol=atol, max_step=max_step_s)
    if not solution.success:
        raise RuntimeError(f"attitude propagation failed: {solution.message}")
    y = solution.y.T
    y[:, :4] /= np.linalg.norm(y[:, :4], axis=1)[:, None]
    return y


def jacobi_torque_free(moments: np.ndarray, w0: np.ndarray, t_s: np.ndarray) -> np.ndarray:
    """Closed-form body rates of torque-free rotation (Landau and Lifshitz section 37) for principal moments I1 < I2 < I3 and w0 = (w1, 0, w3), w1, w3 > 0."""
    i1, i2, i3 = np.asarray(moments, float)
    w1, w2, w3 = np.asarray(w0, float)
    if not (i1 < i2 < i3) or w2 != 0.0 or w1 <= 0 or w3 <= 0:
        raise ValueError("the closed form needs I1 < I2 < I3 and an initial rate (w1 > 0, 0, w3 > 0)")
    m2 = (i1 * w1) ** 2 + (i3 * w3) ** 2
    e2 = i1 * w1**2 + i3 * w3**2
    t = np.asarray(t_s, float)
    if m2 > e2 * i2:
        k2 = (i2 - i1) * (e2 * i3 - m2) / ((i3 - i2) * (m2 - e2 * i1))
        tau = t * np.sqrt((i3 - i2) * (m2 - e2 * i1) / (i1 * i2 * i3))
        sn, cn, dn, _ = ellipj(tau, k2)
        return np.column_stack((np.sqrt((e2 * i3 - m2) / (i1 * (i3 - i1))) * cn, np.sqrt((e2 * i3 - m2) / (i2 * (i3 - i2))) * sn, np.sqrt((m2 - e2 * i1) / (i3 * (i3 - i1))) * dn))
    k2 = (i3 - i2) * (m2 - e2 * i1) / ((i2 - i1) * (e2 * i3 - m2))
    tau = t * np.sqrt((i2 - i1) * (e2 * i3 - m2) / (i1 * i2 * i3))
    sn, cn, dn, _ = ellipj(tau, k2)
    return np.column_stack((np.sqrt((e2 * i3 - m2) / (i1 * (i3 - i1))) * dn, np.sqrt((m2 - e2 * i1) / (i2 * (i2 - i1))) * sn, np.sqrt((m2 - e2 * i1) / (i3 * (i3 - i1))) * cn))


def axis_angle_quat(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    return np.r_[np.cos(angle_rad / 2.0), np.sin(angle_rad / 2.0) * flightstate.unit(axis)]


def quat_angle(a: np.ndarray, b: np.ndarray) -> float:
    """Rotation angle between two unit quaternions, q and -q being one rotation."""
    return float(2.0 * np.arccos(np.clip(abs(float(np.dot(a, b))) / (np.linalg.norm(a) * np.linalg.norm(b)), 0.0, 1.0)))


# ------------------------------------------------------------------------------------------------------------------ score


def score(reference: pd.DataFrame, candidate: pd.DataFrame, *, horizon_s: float, position_target_m: float, velocity_target_m_s: float, percentile: float) -> dict[str, Any]:
    """Hold a candidate trajectory set to the reference over a horizon: per-case maxima, the percentile over samples and over cases, and every exceeded case.

    Both frames carry case_id, t_s, rho_[xyz]_m and v_[xyz]_m_s in the same axes. The verdict reads the percentile of per-case
    maxima, which is stricter than the percentile over samples; both are returned.
    """
    cols_p = [f"rho_{a}_m" for a in "xyz"]
    cols_v = [f"v_{a}_m_s" for a in "xyz"]
    merged = reference[reference["t_s"] <= horizon_s + 1e-9].merge(candidate, on=["case_id", "t_s"], suffixes=("_ref", "_cand"), how="left", validate="one_to_one")
    missing = merged[[f"{c}_cand" for c in cols_p + cols_v]].isna().any(axis=1)
    if missing.any():
        raise ValueError(f"candidate lacks {int(missing.sum())} reference samples, first {merged.loc[missing, ['case_id', 't_s']].iloc[0].tolist()}")
    dp = np.linalg.norm(merged[[f"{c}_cand" for c in cols_p]].to_numpy() - merged[[f"{c}_ref" for c in cols_p]].to_numpy(), axis=1)
    dv = np.linalg.norm(merged[[f"{c}_cand" for c in cols_v]].to_numpy() - merged[[f"{c}_ref" for c in cols_v]].to_numpy(), axis=1)
    merged = merged.assign(position_error_m=dp, velocity_error_m_s=dv)
    per_case = merged.groupby("case_id")[["position_error_m", "velocity_error_m_s"]].max()
    exceeded = per_case[(per_case["position_error_m"] > position_target_m) | (per_case["velocity_error_m_s"] > velocity_target_m_s)]
    p_case = float(np.percentile(per_case["position_error_m"], percentile))
    v_case = float(np.percentile(per_case["velocity_error_m_s"], percentile))
    return {
        "horizon_s": horizon_s, "cases": int(len(per_case)), "samples": int(len(merged)),
        "position_percentile_cases_m": p_case, "velocity_percentile_cases_m_s": v_case,
        "position_percentile_samples_m": float(np.percentile(dp, percentile)), "velocity_percentile_samples_m_s": float(np.percentile(dv, percentile)),
        "position_max_m": float(dp.max()), "velocity_max_m_s": float(dv.max()), "exceeded_cases": exceeded.index.tolist(),
        "passed": bool(p_case <= position_target_m and v_case <= velocity_target_m_s), "per_case": per_case,
    }


def trajectory_frame(case_ids: list[str], t_eval: np.ndarray, states: list[np.ndarray]) -> pd.DataFrame:
    """Stack per-case [rho, rho_dot] arrays into the long table the scorer reads."""
    rows = []
    for case_id, y in zip(case_ids, states, strict=True):
        block = pd.DataFrame(y[:, :6], columns=[f"rho_{a}_m" for a in "xyz"] + [f"v_{a}_m_s" for a in "xyz"])
        block.insert(0, "t_s", t_eval)
        block.insert(0, "case_id", case_id)
        rows.append(block)
    return pd.concat(rows, ignore_index=True)


# ------------------------------------------------------------------------------------------------------------- time scale

# the J2000 epoch carried on an aware clock so UTC epochs subtract from it; ET seconds past J2000 are counted in TDB
J2000_TDB = dt.datetime(2000, 1, 1, 12, 0, 0, tzinfo=dt.UTC)
_MONTHS = {m: i for i, m in enumerate(("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"), start=1)}


def parse_lsk(text: str) -> dict[str, Any]:
    """Read the DELTET constants and the leap-second table from a NAIF leapseconds kernel."""

    def scalar(name: str) -> float:
        match = re.search(rf"DELTET/{name}\s*=\s*([-+0-9.D]+)", text)
        if not match:
            raise ValueError(f"leapseconds kernel lacks DELTET/{name}")
        return float(match.group(1).replace("D", "E"))

    m_match = re.search(r"DELTET/M\s*=\s*\(\s*([-+0-9.D]+)\s+([-+0-9.D]+)\s*\)", text)
    at_match = re.search(r"DELTET/DELTA_AT\s*=\s*\((.*?)\)", text, re.S)
    if not m_match or not at_match:
        raise ValueError("leapseconds kernel lacks DELTET/M or DELTET/DELTA_AT")
    table = []
    for seconds, year, month, day in re.findall(r"(\d+)\s*,\s*@(\d{4})-([A-Z]{3})-(\d+)", at_match.group(1)):
        table.append((dt.datetime(int(year), _MONTHS[month], int(day), tzinfo=dt.UTC), float(seconds)))
    return {"delta_t_a": scalar("DELTA_T_A"), "k": scalar("K"), "eb": scalar("EB"), "m0": float(m_match.group(1).replace("D", "E")), "m1": float(m_match.group(2).replace("D", "E")), "delta_at": table}


def lsk_delta_at(lsk: dict[str, Any], utc: dt.datetime) -> float:
    applicable = [seconds for start, seconds in lsk["delta_at"] if utc >= start]
    if not applicable:
        raise ValueError(f"{utc} precedes the leapseconds table")
    return applicable[-1]


def lsk_tdb_minus_utc(lsk: dict[str, Any], utc: dt.datetime, iterations: int = 3) -> float:
    """ET minus UTC by the kernel's own formula, Delta_AT + DELTA_T_A + K sin(E) with E = M + EB sin(M) and M = M0 + M1 ET."""
    base = lsk_delta_at(lsk, utc) + lsk["delta_t_a"]
    et = (utc - J2000_TDB).total_seconds() + base
    offset = base
    for _ in range(iterations):
        m = lsk["m0"] + lsk["m1"] * et
        offset = base + lsk["k"] * np.sin(m + lsk["eb"] * np.sin(m))
        et = (utc - J2000_TDB).total_seconds() + offset
    return float(offset)


def lsk_tdb_minus_tt(lsk: dict[str, Any], utc: dt.datetime) -> float:
    return lsk_tdb_minus_utc(lsk, utc) - lsk_delta_at(lsk, utc) - lsk["delta_t_a"]


def sofa_scales(utc_iso: list[str]) -> pd.DataFrame:
    """UTC epochs through TAI, TT and TDB by SOFA: the leap-second count from its dat routine on the calendar date, the uniform-scale offsets from two-part Julian dates.

    A UTC Julian date on a leap-second day spans 86401 seconds, so TAI minus UTC is read from dat rather than from a date difference.
    """
    import erfa
    from astropy.time import Time
    from astropy.utils import iers

    iers.conf.auto_download = False
    t = Time(utc_iso, scale="utc", precision=6)
    ymdhms = t.utc.ymdhms
    day_fraction = (ymdhms["hour"] * 3600.0 + ymdhms["minute"] * 60.0 + ymdhms["second"]) / SECONDS_PER_DAY
    delta_at = erfa.dat(ymdhms["year"], ymdhms["month"], ymdhms["day"], np.minimum(day_fraction, 1.0))

    def seconds(a, b) -> np.ndarray:
        return ((a.jd1 - b.jd1) + (a.jd2 - b.jd2)) * SECONDS_PER_DAY

    tt_minus_tai = seconds(t.tt, t.tai)
    tdb_minus_tt = seconds(t.tdb, t.tt)
    return pd.DataFrame({"utc": utc_iso, "tai_minus_utc_s": np.asarray(delta_at, dtype=np.float64), "tt_minus_tai_s": tt_minus_tai, "tdb_minus_tt_s": tdb_minus_tt, "tdb_minus_utc_s": np.asarray(delta_at, dtype=np.float64) + tt_minus_tai + tdb_minus_tt,
                         "tdb_iso": t.tdb.iso, "tdb_jd": t.tdb.jd1 + t.tdb.jd2})


# ------------------------------------------------------------------------------------------------------------- selection


def unit_directions(count: int, rng: np.random.Generator) -> np.ndarray:
    v = rng.normal(size=(count, 3))
    return v / np.linalg.norm(v, axis=1)[:, None]


def fixture_states(ranges_m: list[float], speeds_m_s: list[float], directions: int, seed: int) -> list[dict[str, Any]]:
    """Relative initial states over the range and speed grid, each with seeded independent position and velocity directions."""
    rng = np.random.default_rng(seed)
    states = []
    for r in ranges_m:
        for s in speeds_m_s:
            pos_dirs, vel_dirs = unit_directions(directions, rng), unit_directions(directions, rng)
            for k in range(directions):
                states.append({"range_m": float(r), "speed_m_s": float(s), "direction": k, "rho0_m": tuple(r * pos_dirs[k]), "v0_m_s": tuple(s * vel_dirs[k])})
    return states


def window_epochs(jd_grid: np.ndarray, first_jd: float, last_jd: float, fractions: list[float], knot_offset_s: float, horizon_s: float, blocked: list[tuple[float, float]]) -> list[float]:
    """Epochs at fractions of a scored span, snapped to the next knot plus an offset so the horizon stays inside one knot interval and clear of blocked windows."""
    grid = np.asarray(jd_grid, float)
    step = float(np.median(np.diff(grid)))
    if knot_offset_s + horizon_s > step * SECONDS_PER_DAY:
        raise ValueError(f"a {horizon_s} s horizon offset {knot_offset_s} s does not fit in one {step * 24:.1f} h knot interval")
    span = [k for k in grid if first_jd <= k and k + step <= last_jd]
    if not span:
        raise ValueError("no knot interval inside the scored span")
    picks = []
    for fraction in fractions:
        index = int(round(fraction * (len(span) - 1)))
        for knot in [*span[index:], *reversed(span[:index])]:
            lo, hi = knot + knot_offset_s / SECONDS_PER_DAY, knot + (knot_offset_s + horizon_s) / SECONDS_PER_DAY
            if all(hi < b_lo or lo > b_hi for b_lo, b_hi in blocked):
                picks.append(float(lo))
                break
        else:
            raise ValueError(f"no knot interval at fraction {fraction} is clear of the blocked windows")
    return picks
