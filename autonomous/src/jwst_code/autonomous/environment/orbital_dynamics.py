"""Relative gravity and solar-radiation wrench mathematics, independent of ephemeris and rendering APIs."""
from __future__ import annotations

import numpy as np


def differential_gravity(relative_m, source_offsets_m, gm_m3_s2):
    """Return a(target + relative) - a(target), avoiding subtraction of near-equal accelerations.

    Sources are measured from the target, all vectors share inertial axes, and the result is m/s².
    This is the same stable log1p/expm1 expression used by the published Group 1 encounter model.
    """
    relative = np.asarray(relative_m, dtype=np.float64)
    offsets = np.asarray(source_offsets_m, dtype=np.float64)
    gm = np.asarray(gm_m3_s2, dtype=np.float64)
    if (relative.shape != (3,) or offsets.shape != (len(gm), 3) or not len(gm)
            or not all(np.isfinite(value).all() for value in (relative, offsets, gm)) or np.any(gm <= 0)):
        raise ValueError("Relative gravity requires finite SI vectors and positive source GM")
    squared = np.sum(offsets * offsets, axis=1)
    if np.any(squared <= 0):
        raise ValueError("Coincident target and gravity source")
    q = np.sum(relative * (relative - 2 * offsets), axis=1) / squared
    if np.any(q <= -1):
        raise ValueError("Inspector at a gravity singularity")
    scale = gm / squared**1.5
    return np.sum(scale[:, None] * (np.expm1(-1.5 * np.log1p(q))[:, None]
                                   * (offsets - relative) - relative), axis=0)


def solar_radiation_wrench(
    sun_to_body_m, body_to_inertial, *, center_of_mass_body_m, pressure_center_body_m,
    projected_areas_m2, illumination, reflectivity, solar_irradiance_w_m2,
    speed_of_light_m_s, astronomical_unit_m,
):
    """Return inertial force (N) and COM torque (N m) for the existing projected-box SRP model.

    Ephemeris, eclipse fraction and published constants are supplied by the adapter. Geometry stays in
    body axes until the supplied rotation maps it to inertial axes; no body state or integrator is owned here.
    """
    direction = np.asarray(sun_to_body_m, dtype=float).copy()
    distance = np.linalg.norm(direction)
    direction /= distance
    rotation = np.asarray(body_to_inertial, dtype=float)
    area = np.abs(rotation.T @ direction) @ np.asarray(projected_areas_m2)
    pressure = (solar_irradiance_w_m2 / speed_of_light_m_s * (astronomical_unit_m / distance) ** 2)
    force = illumination * pressure * reflectivity * area * direction
    lever_arm = rotation @ (np.asarray(pressure_center_body_m) - np.asarray(center_of_mass_body_m))
    torque = np.cross(lever_arm, force)
    return force, torque
