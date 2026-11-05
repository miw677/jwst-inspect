"""Disturbance models: reaction-wheel imbalance forcing and micrometeoroid impulse arrivals.

Both are parameterized generators for the mechanisms study: the wheel model produces the classic once-per-revolution
forcing whose amplitude scales with the spin rate squared, and the micrometeoroid model produces seeded Poisson
impulse trains whose attitude response is a rate random walk.
"""

from __future__ import annotations

import numpy as np  # generation and fits


def wheel_imbalance_force(times_s: np.ndarray, spin_rate_hz: np.ndarray, static_imbalance_kg_m: float) -> np.ndarray:
    """Rotating in-plane force of a statically imbalanced wheel: magnitude U omega^2 at the spin phase."""
    times_s = np.asarray(times_s, dtype=np.float64)
    omega = 2.0 * np.pi * np.asarray(spin_rate_hz, dtype=np.float64)
    phase = np.concatenate(([0.0], np.cumsum(0.5 * (omega[1:] + omega[:-1]) * np.diff(times_s))))
    magnitude = static_imbalance_kg_m * omega**2
    return np.stack((magnitude * np.cos(phase), magnitude * np.sin(phase)), axis=1)


def amplitude_scaling_exponent(rates_hz: np.ndarray, rms_forces_n: np.ndarray) -> float:
    """Log-log slope of forcing amplitude against spin rate; static imbalance predicts two."""
    slope, _ = np.polyfit(np.log(np.asarray(rates_hz, dtype=np.float64)), np.log(np.asarray(rms_forces_n, dtype=np.float64)), 1)
    return float(slope)


def micrometeoroid_events(*, rate_per_s: float, duration_s: float, mass_kg: float, speed_m_s: float, lever_m: float, seed: int) -> dict:
    """Seeded Poisson arrivals of fixed-mass impacts with isotropic lever directions; returns times and torque impulses."""
    rng = np.random.default_rng(seed)
    count = rng.poisson(rate_per_s * duration_s)
    times = np.sort(rng.uniform(0.0, duration_s, count))
    directions = rng.normal(size=(count, 3))
    directions /= np.linalg.norm(directions, axis=1)[:, None] + 1e-30
    levers = rng.normal(size=(count, 3))
    levers /= np.linalg.norm(levers, axis=1)[:, None] + 1e-30
    impulses = mass_kg * speed_m_s * directions
    torque_impulses = np.cross(levers * lever_m, impulses)
    return {"count": int(count), "times_s": times, "torque_impulses_nms": torque_impulses}


def rate_random_walk(events: dict, *, inertia_kg_m2: np.ndarray, duration_s: float, samples: int) -> np.ndarray:
    """Body-rate history from summed impulse kicks through the inertia, sampled on a uniform grid."""
    inertia_inv = np.linalg.inv(np.asarray(inertia_kg_m2, dtype=np.float64))
    grid = np.linspace(0.0, duration_s, samples)
    omega = np.zeros((samples, 3))
    for time_s, torque in zip(events["times_s"], events["torque_impulses_nms"], strict=True):
        omega[grid >= time_s] += inertia_inv @ torque
    return omega
