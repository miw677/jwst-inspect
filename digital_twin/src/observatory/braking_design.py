"""Plume-safe braking: the per-port protected-cone margin the encounter's plume mask applies, the braking cant that clears it down to a design clearance, and the outward force the plume-enabled thrusters can deliver with no side force or torque."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def protected_margins(exits: np.ndarray, exhausts: np.ndarray, com: np.ndarray, braking_axis: np.ndarray, target_radius: float, distance: float, half_angle_rad: float) -> np.ndarray:
    """Per thruster, the angle by which its exhaust clears the encounter's protected cone (plume half-angle plus the target sphere's apparent radius seen from the nozzle), with the target centre on the braking axis at the given distance from the centre of mass."""
    axis = np.asarray(braking_axis, dtype=float) / np.linalg.norm(braking_axis)
    centre = np.asarray(com, dtype=float) + distance * axis
    toward = centre - np.asarray(exits, dtype=float)
    reach = np.linalg.norm(toward, axis=1)
    unit = np.asarray(exhausts, dtype=float) / np.linalg.norm(exhausts, axis=1, keepdims=True)
    angle = np.arccos(np.clip(np.einsum("ij,ij->i", unit, toward / reach[:, None]), -1.0, 1.0))
    apparent = np.arcsin(np.minimum(1.0, target_radius / reach))
    return angle - (half_angle_rad + apparent)


def braking_cant(exits: np.ndarray, direction_of, com: np.ndarray, braking_axis: np.ndarray, target_radius: float, distance: float, half_angle_rad: float, margin_rad: float, tolerance_rad: float) -> dict[str, Any]:
    """The smallest cant off the braking axis at which every port's exhaust clears the protected cone by the margin at the design distance, found by bisection; direction_of(cant) returns the ports' exhaust directions."""
    lo, hi = half_angle_rad + tolerance_rad, math.pi / 2 - tolerance_rad

    def worst(cant: float) -> float:
        return float(protected_margins(exits, direction_of(cant), com, braking_axis, target_radius, distance, half_angle_rad).min())

    if worst(hi) < margin_rad:
        raise ValueError(f"no braking cant below 90 deg clears the protected cone by {math.degrees(margin_rad):.3f} deg at {distance:.3f} m: the best margin is {math.degrees(worst(hi)):.3f} deg")
    steps = 0
    while hi - lo > tolerance_rad:
        mid = 0.5 * (lo + hi)
        if worst(mid) >= margin_rad:
            hi = mid
        else:
            lo = mid
        steps += 1
    return {"cant_rad": hi, "worst_margin_rad": worst(hi), "bisection_steps": steps, "tolerance_rad": tolerance_rad}


def attitude_capacity(thrust: np.ndarray, torque: np.ndarray, exhaust: np.ndarray, toward: np.ndarray, protected_rad: float) -> float:
    """With the target's centre along the body direction toward, the largest force away from it (in nominal thrusts) from the thrusters whose exhaust lies outside the protected angle, with zero side force and torque; the target is taken as seen from the centre of mass."""
    from scipy.optimize import linprog

    u = np.asarray(toward, dtype=float) / np.linalg.norm(toward)
    enabled = exhaust @ u < math.cos(protected_rad)
    if not enabled.any():
        return 0.0
    side = np.linalg.svd(np.eye(3) - np.outer(u, u))[0][:, :2]
    a, q = thrust[enabled].T, torque[enabled].T
    count = int(enabled.sum())
    equality = np.vstack([np.r_[u @ a, 1.0], np.c_[side.T @ a, np.zeros(2)], np.c_[q, np.zeros(3)]])
    solved = linprog(np.r_[np.zeros(count), -1.0], A_eq=equality, b_eq=np.zeros(6), bounds=[(0.0, 1.0)] * count + [(0.0, None)], method="highs")
    return float(solved.x[-1]) if solved.status == 0 else 0.0


def fibonacci_directions(count: int) -> np.ndarray:
    """Near-uniform unit vectors on the sphere."""
    index = np.arange(count) + 0.5
    polar, azimuth = np.arccos(1 - 2 * index / count), np.pi * (1 + 5**0.5) * index
    return np.c_[np.cos(azimuth) * np.sin(polar), np.sin(azimuth) * np.sin(polar), np.cos(polar)]


def braking_capacity(thrusters: list[dict[str, Any]], com: np.ndarray, braking_axis: np.ndarray, target_radius: float, distances: list[float], half_angle_rad: float, nominal_thrust_n: float) -> list[dict[str, Any]]:
    """At each distance, the largest force away from the target the plume-enabled thrusters can deliver with zero side force and zero torque about the centre of mass, by linear programming over their on-fractions."""
    from scipy.optimize import linprog

    axis = np.asarray(braking_axis, dtype=float) / np.linalg.norm(braking_axis)
    exits = np.asarray([t["position_body_m"] for t in thrusters], dtype=float)
    exhausts = np.asarray([t["exhaust_direction_body"] for t in thrusters], dtype=float)
    thrust = -exhausts / np.linalg.norm(exhausts, axis=1, keepdims=True)
    torque = np.cross(exits - np.asarray(com, dtype=float), thrust)
    side = np.linalg.svd(np.eye(3) - np.outer(axis, axis))[0][:, :2]
    names = [t["name"] for t in thrusters]
    rows = []
    for distance in distances:
        margins = protected_margins(exits, exhausts, com, axis, target_radius, distance, half_angle_rad)
        enabled = margins > 0
        count = int(enabled.sum())
        capacity = 0.0
        if count:
            a, q = thrust[enabled].T, torque[enabled].T
            # force along -axis (away from the target) equals f, side force and torque vanish
            equality = np.vstack([np.r_[axis @ a, 1.0], np.c_[side.T @ a, np.zeros(2)], np.c_[q, np.zeros(3)]])
            solved = linprog(np.r_[np.zeros(count), -1.0], A_eq=equality, b_eq=np.zeros(6), bounds=[(0.0, 1.0)] * count + [(0.0, None)], method="highs")
            if solved.status == 0:
                capacity = float(solved.x[-1]) * nominal_thrust_n
        rows.append({"distance_m": float(distance), "enabled": count, "blocked": [names[i] for i in np.flatnonzero(~enabled)], "outward_capacity_n": capacity, "smallest_enabled_margin_deg": float(np.degrees(margins[enabled].min())) if count else None})
    return rows
