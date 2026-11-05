"""Whole-target pinhole cameras: place a camera along a direction from the bounds centre at the nearest distance that frames every bounds corner inside a fill fraction of the image."""

from __future__ import annotations

import numpy as np  # bounds and camera algebra


def fitted_view(name: str, direction: list[float], lo: np.ndarray, hi: np.ndarray, *, focal_mm: float, aperture_mm: float, aspect: float, fill: float, up: np.ndarray) -> dict:
    """Place a camera along direction from the bounds centre at the nearest distance where every bounds corner projects inside fill of the frame."""
    centre = (lo + hi) / 2.0
    axis = np.asarray(direction, dtype=float)
    axis /= np.linalg.norm(axis)
    right = np.cross(-axis, up)
    if np.linalg.norm(right) < 1e-6:
        raise ValueError(f"view {name} looks along the up axis; give it a direction with a horizontal component")
    right /= np.linalg.norm(right)
    true_up = np.cross(right, -axis)
    half_w, half_h = aperture_mm / 2.0 / focal_mm, aperture_mm / aspect / 2.0 / focal_mm
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]) - centre

    def inside(distance: float) -> bool:
        rel = corners - axis * distance
        depth = -(rel @ axis)
        return bool(np.all(depth > 0) and np.all(np.abs(rel @ right) / depth <= fill * half_w) and np.all(np.abs(rel @ true_up) / depth <= fill * half_h))

    near, far = float(np.linalg.norm(hi - lo)) * 0.5, float(np.linalg.norm(hi - lo)) * 50.0
    if not inside(far):
        raise ValueError(f"view {name} cannot frame the bounds at fill {fill}")
    for _ in range(60):
        mid = (near + far) / 2.0
        near, far = (near, mid) if inside(mid) else (mid, far)
    position = centre + axis * far
    return {"name": name, "position": [float(v) for v in position], "look_at": [float(v) for v in centre], "up": [float(v) for v in up], "focal_length_mm": focal_mm, "horizontal_aperture_mm": aperture_mm, "distance_m": round(far, 3)}


def orbit_views(prefix: str, lo: np.ndarray, hi: np.ndarray, *, frames: int, elevation_deg: float, start_azimuth_deg: float, focal_mm: float, aperture_mm: float, aspect: float, fill: float, up: np.ndarray) -> list[dict]:
    """Frames at evenly spaced azimuths about the up axis at one elevation and one distance (the largest any azimuth needs), so the loop neither zooms nor repeats its first frame."""
    up = np.asarray(up, dtype=float) / np.linalg.norm(up)
    helper = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = helper - np.dot(helper, up) * up
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    el = np.radians(elevation_deg)
    azimuths = start_azimuth_deg + 360.0 * np.arange(frames) / frames
    directions = [np.cos(el) * (np.cos(np.radians(a)) * e1 + np.sin(np.radians(a)) * e2) + np.sin(el) * up for a in azimuths]
    distance = max(fitted_view(f"{prefix}_{i:04d}", d.tolist(), lo, hi, focal_mm=focal_mm, aperture_mm=aperture_mm, aspect=aspect, fill=fill, up=up)["distance_m"] for i, d in enumerate(directions))
    centre = (lo + hi) / 2.0
    return [{"name": f"{prefix}_{i:04d}", "position": [float(v) for v in centre + d * distance], "look_at": [float(v) for v in centre], "up": [float(v) for v in up], "focal_length_mm": focal_mm, "horizontal_aperture_mm": aperture_mm, "azimuth_deg": float(a), "elevation_deg": float(elevation_deg), "distance_m": round(float(distance), 3)} for i, (d, a) in enumerate(zip(directions, azimuths, strict=True))]
