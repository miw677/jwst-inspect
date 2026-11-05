"""Pure camera-preset geometry for the close view: sphere fit, look-at rotation, and the sunward, shield-edge, optics, follow, and inspection constructions. Numpy only, so the Kit-side director can load it by file path without the dtlib package."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def unit(v) -> np.ndarray:
    """Unit vector of a finite nonzero vector."""
    v = np.asarray(v, dtype=np.float64)
    length = float(np.linalg.norm(v))
    if not np.isfinite(length) or length <= 0.0:
        raise ValueError("expected a finite nonzero vector")
    return v / length


def sphere_fit_distance(radius_m: float, fov_deg: float, occupancy: float) -> float:
    """Camera distance that puts a bounding sphere at the requested screen occupancy for the limiting half field of view."""
    theta = math.radians(fov_deg) / 2.0
    return radius_m / math.sin(math.atan(occupancy * math.tan(theta)))


def look_at_rotation(eye: np.ndarray, target: np.ndarray, up_hint: np.ndarray) -> np.ndarray:
    """Camera rotation with local -Z toward the target and +Y as close to the up hint as the geometry allows."""
    forward = unit(np.asarray(target, dtype=np.float64) - np.asarray(eye, dtype=np.float64))
    up = np.asarray(up_hint, dtype=np.float64)
    if abs(float(np.dot(forward, unit(up)))) > 0.999:
        up = np.array([0.0, 1.0, 0.0]) if abs(forward[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    right = unit(np.cross(forward, up))
    true_up = np.cross(right, forward)
    return np.column_stack((right, true_up, -forward))


@dataclass(frozen=True)
class CloseFrame:
    """Everything the close-view presets need at one epoch: spacecraft-only bound, sun direction, and body axes in the local frame."""

    center_m: np.ndarray
    radius_m: float
    sun_dir: np.ndarray
    boresight: np.ndarray
    sunward_axis: np.ndarray
    orbit_normal: np.ndarray
    velocity_dir: np.ndarray


def _sunward_eye_direction(frame: CloseFrame, alpha_deg: float) -> np.ndarray:
    projection = frame.boresight - np.dot(frame.boresight, frame.sun_dir) * frame.sun_dir
    transverse = unit(projection) if np.linalg.norm(projection) > 1e-9 else unit(frame.sunward_axis)
    alpha = math.radians(alpha_deg)
    return unit(math.cos(alpha) * frame.sun_dir + math.sin(alpha) * transverse)


def close_preset(name: str, frame: CloseFrame, *, fov_deg: float, occupancy: float, alpha_deg: float = 45.0, inspection_azimuth_deg: float = 0.0) -> dict:
    """Eye, target, and up for one close-view preset; distances come from the sphere fit and directions from the sun and calibrated body axes."""
    d = sphere_fit_distance(frame.radius_m, fov_deg, occupancy)
    c = np.asarray(frame.center_m, dtype=np.float64)
    if name == "sunward_three_quarter":
        eye_dir = _sunward_eye_direction(frame, alpha_deg)
        up = frame.boresight
    elif name == "shield_edge":
        side = unit(np.cross(frame.sun_dir, frame.boresight))
        eye_dir = unit(0.85 * side + 0.15 * frame.sun_dir + 0.25 * frame.boresight)
        up = frame.boresight
    elif name == "optics_three_quarter":
        eye_dir = unit(-0.75 * frame.sun_dir + 0.55 * frame.boresight + 0.35 * np.cross(frame.sun_dir, frame.boresight))
        up = frame.boresight
    elif name == "orbital_follow":
        eye_dir = unit(-0.8 * frame.velocity_dir + 0.45 * frame.orbit_normal + 0.2 * frame.sun_dir)
        up = frame.orbit_normal
    elif name == "body_inspection":
        az = math.radians(inspection_azimuth_deg)
        side = unit(np.cross(frame.boresight, frame.sunward_axis))
        eye_dir = unit(math.cos(az) * frame.sunward_axis + math.sin(az) * side + 0.35 * frame.boresight)
        up = frame.boresight
    else:
        raise ValueError(f"unknown close preset {name!r}")
    eye = c + eye_dir * d
    rotation = look_at_rotation(eye, c, up)
    return {"preset": name, "eye_m": eye.tolist(), "target_m": c.tolist(), "up": unit(up).tolist(), "distance_m": d, "rotation_columns": rotation.T.tolist(), "fov_deg": fov_deg, "occupancy": occupancy}


CLOSE_PRESETS = ("sunward_three_quarter", "shield_edge", "optics_three_quarter", "orbital_follow", "body_inspection")
OVERVIEW_PRESETS = {"solar_overview": "/World/Overview/Cameras/SolarOverview", "orbit_oblique": "/World/Overview/Cameras/OrbitOblique", "orbit_top": "/World/Overview/Cameras/OrbitTop", "orbit_side": "/World/Overview/Cameras/OrbitSide"}
# Sun-centred framings that exist only in the true-scale scene (computed live by the director, no authored camera):
# the inner solar system out to Mars and the whole planetary system out to Neptune
OVERVIEW_PRESETS.update({"solar_system": "", "solar_system_outer": ""})


