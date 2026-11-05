"""Predictive dynamics: Hermite ephemeris interpolation, heliocentric gravity with indirect terms, cannonball and faceted radiation pressure, and the wheel-bus attitude integrator.

Every function is frame-explicit: gravity integrates sun-centered J2000 ecliptic states in metres, matching the Horizons
tables, and the attitude integrator works in scalar-first body quaternions with the calibrated inertia tensor.
"""

from __future__ import annotations

import numpy as np  # integration and force models
from scipy.integrate import solve_ivp  # DOP853 propagation

from dtlib import flightstate

SECONDS_PER_DAY = 86400.0


class HermiteEphemeris:
    """Cubic Hermite interpolant of one body's position from grid positions and velocities."""

    def __init__(self, jd_tdb: np.ndarray, positions_m: np.ndarray, velocities_m_s: np.ndarray) -> None:
        self.t_s = (np.asarray(jd_tdb, dtype=np.float64) - float(jd_tdb[0])) * SECONDS_PER_DAY
        self.jd0 = float(jd_tdb[0])
        self.positions = np.asarray(positions_m, dtype=np.float64)
        self.velocities = np.asarray(velocities_m_s, dtype=np.float64)
        if not (len(self.t_s) == len(self.positions) == len(self.velocities)):
            raise ValueError("ephemeris grid arrays disagree in length")
        if len(self.t_s) < 2:
            raise ValueError("an interpolant needs at least two grid states")

    def __call__(self, t_s: float) -> np.ndarray:
        """Position at elapsed seconds from the grid start, refusing extrapolation."""
        if t_s < self.t_s[0] - 1e-6 or t_s > self.t_s[-1] + 1e-6:
            raise ValueError(f"time {t_s} s lies outside the ephemeris coverage 0..{self.t_s[-1]:.0f} s; never extrapolate silently")
        index = int(np.clip(np.searchsorted(self.t_s, t_s) - 1, 0, len(self.t_s) - 2))
        h = self.t_s[index + 1] - self.t_s[index]
        s = (t_s - self.t_s[index]) / h
        h00 = 2 * s**3 - 3 * s**2 + 1
        h10 = s**3 - 2 * s**2 + s
        h01 = -2 * s**3 + 3 * s**2
        h11 = s**3 - s**2
        return h00 * self.positions[index] + h10 * h * self.velocities[index] + h01 * self.positions[index + 1] + h11 * h * self.velocities[index + 1]


def heliocentric_rhs(mu_sun: float, perturbers: list[tuple[float, HermiteEphemeris]], extra_acceleration=None):
    """Right-hand side of heliocentric motion with indirect terms for each perturber; the extra term sees (t, r, v)."""

    def rhs(t_s: float, state: np.ndarray) -> np.ndarray:
        r = state[:3]
        v = state[3:]
        distance = np.linalg.norm(r)
        acceleration = -mu_sun * r / distance**3
        for mu, ephemeris in perturbers:
            body = ephemeris(t_s)
            delta = body - r
            acceleration = acceleration + mu * (delta / np.linalg.norm(delta) ** 3 - body / np.linalg.norm(body) ** 3)
        if extra_acceleration is not None:
            acceleration = acceleration + extra_acceleration(t_s, r, v)
        return np.concatenate((v, acceleration))

    return rhs


def propagate(rhs, state0: np.ndarray, t_span_s: tuple[float, float], eval_times_s: np.ndarray, *, rtol: float, atol_pos_m: float, atol_vel_m_s: float, max_step_s: float) -> np.ndarray:
    """DOP853 propagation returning states at the requested times; tolerances are explicit knobs, never accuracy claims."""
    solution = solve_ivp(
        rhs,
        t_span_s,
        np.asarray(state0, dtype=np.float64),
        method="DOP853",
        t_eval=np.asarray(eval_times_s, dtype=np.float64),
        rtol=rtol,
        atol=[atol_pos_m] * 3 + [atol_vel_m_s] * 3,
        max_step=max_step_s,
    )
    if not solution.success:
        raise RuntimeError(f"propagation failed: {solution.message}")
    return solution.y.T


def cannonball_srp(solar_constant_w_m2: float, au_m: float, cr_area_over_mass_m2_kg: float, sun_position_fn=None):
    """Cannonball radiation-pressure acceleration away from the sun, inverse-square scaled; heliocentric r means the sun sits at the origin."""
    speed_of_light = 299792458.0

    def acceleration(t_s: float, r: np.ndarray, v: np.ndarray) -> np.ndarray:
        distance = np.linalg.norm(r)
        pressure = solar_constant_w_m2 * (au_m / distance) ** 2 / speed_of_light
        return pressure * cr_area_over_mass_m2_kg * r / distance

    return acceleration


def faceted_srp(triangle_vertices: np.ndarray, sun_dir: np.ndarray, *, pressure_pa: float, specular: float, diffuse: float, com_m: np.ndarray) -> dict:
    """Force and torque of the opaque-facet radiation-pressure model over a triangle soup, with its projected-area diagnostics.

    Facets use winding normals with sunlit incidence only; self-shadowing is unmodelled and the projected-area total
    rides in the result so the overcount against a silhouette stays visible.
    """
    if specular < 0 or diffuse < 0 or specular + diffuse > 1:
        raise ValueError("invalid opaque-surface optical fractions")
    s = flightstate.unit(sun_dir)
    tri = np.asarray(triangle_vertices, dtype=np.float64)
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    double_area = np.linalg.norm(cross, axis=1)
    keep = double_area > 0
    normals = cross[keep] / double_area[keep, None]
    areas = 0.5 * double_area[keep]
    centroids = tri[keep].mean(axis=1)
    incidence = normals @ s
    lit = incidence > 0.0
    n = normals[lit]
    a = areas[lit]
    c = incidence[lit]
    force_per_facet = -pressure_pa * (a * c)[:, None] * ((1.0 - specular) * s[None, :] + 2.0 * (specular * c + diffuse / 3.0)[:, None] * n)
    force = force_per_facet.sum(axis=0)
    torque = np.cross(centroids[lit] - np.asarray(com_m, dtype=np.float64), force_per_facet).sum(axis=0)
    return {
        "force_n": force,
        "torque_nm": torque,
        "lit_facets": int(lit.sum()),
        "projected_area_m2": float((a * c).sum()),
        "total_area_m2": float(areas.sum()),
    }


def principal_inertia(inertia: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Principal moments and a right-handed principal-axis rotation of a symmetric inertia tensor."""
    values, vectors = np.linalg.eigh(np.asarray(inertia, dtype=np.float64))
    if np.linalg.det(vectors) < 0:
        vectors[:, 2] = -vectors[:, 2]
    if not (values[0] + values[1] >= values[2] - 1e-9 and values[0] > 0):
        raise ValueError(f"inertia tensor violates the principal-moment inequalities: {values}")
    return values, vectors


def quat_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of scalar-first quaternions."""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def quat_error_vector(q_current: np.ndarray, q_target: np.ndarray) -> np.ndarray:
    """Small-angle body-frame attitude error taking the current attitude to the target."""
    q_conj = q_current * np.array([1.0, -1.0, -1.0, -1.0])
    q_err = quat_multiply(q_conj / np.linalg.norm(q_conj), q_target)
    if q_err[0] < 0:
        q_err = -q_err
    return 2.0 * q_err[1:]


def wheel_bus_step(state: dict, *, inertia: np.ndarray, wheel_axes: np.ndarray, wheel_inertias: np.ndarray, motor_torque_nm: np.ndarray, external_torque_nm: np.ndarray, dt_s: float) -> dict:
    """One RK4 step of the coupled wheel-bus equations from the physics guide, returning the new state."""
    g = wheel_axes
    d = np.diag(wheel_inertias)
    locked = inertia - g @ d @ g.T

    def derivatives(q, omega, wheel_rates):
        h_w = g @ (wheel_inertias * wheel_rates)
        omega_dot = np.linalg.solve(locked, external_torque_nm - g @ motor_torque_nm - np.cross(omega, inertia @ omega + h_w))
        wheel_dot = motor_torque_nm / wheel_inertias - g.T @ omega_dot
        q_dot = 0.5 * quat_multiply(q, np.concatenate(([0.0], omega)))
        return q_dot, omega_dot, wheel_dot

    q0, w0, r0 = state["q_ib"], state["omega_body"], state["wheel_rates"]
    k1 = derivatives(q0, w0, r0)
    k2 = derivatives(q0 + 0.5 * dt_s * k1[0], w0 + 0.5 * dt_s * k1[1], r0 + 0.5 * dt_s * k1[2])
    k3 = derivatives(q0 + 0.5 * dt_s * k2[0], w0 + 0.5 * dt_s * k2[1], r0 + 0.5 * dt_s * k2[2])
    k4 = derivatives(q0 + dt_s * k3[0], w0 + dt_s * k3[1], r0 + dt_s * k3[2])
    q = q0 + dt_s / 6.0 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
    q = q / np.linalg.norm(q)
    omega = w0 + dt_s / 6.0 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
    rates = r0 + dt_s / 6.0 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
    return {"q_ib": q, "omega_body": omega, "wheel_rates": rates}


def total_angular_momentum_inertial(state: dict, *, inertia: np.ndarray, wheel_axes: np.ndarray, wheel_inertias: np.ndarray) -> np.ndarray:
    """Inertial angular momentum of bus plus wheels, the conserved quantity when external torque is zero."""
    h_body = inertia @ state["omega_body"] + wheel_axes @ (wheel_inertias * state["wheel_rates"])
    return flightstate.matrix_from_quat_wxyz(state["q_ib"]) @ h_body


def pd_slew(q_target: np.ndarray, *, kp: float, kd: float, max_torque_nm: float):
    """A proportional-derivative wheel motor command toward a target attitude, saturated per axis; a study controller, not flight software.

    The returned value is the wheel motor torque, negated from the desired bus torque because the bus reaction to a
    motor torque `u` is `-G u` in the coupled equations.
    """

    def controller(state: dict) -> np.ndarray:
        error = quat_error_vector(state["q_ib"], q_target)
        bus_torque = kp * error - kd * state["omega_body"]
        return np.clip(-bus_torque, -max_torque_nm, max_torque_nm)

    return controller
