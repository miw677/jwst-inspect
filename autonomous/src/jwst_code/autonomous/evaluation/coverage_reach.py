"""Camera-aware coverage: what a flight's camera saw, and what any camera could see from the inspection shell.

The headline coverage (`coverage_fraction`) is a directional proxy: a patch counts when its normal lies within
`coverage_half_angle_deg` of the inspector's line of sight, whatever the camera points at. The surface survey
(`surface_survey.SurfaceSurvey.observe`) is camera-aware: a labelled surface sample counts only inside the real optical
frustum, at incidence within 75 degrees, at most 2 cm per sensor pixel, and unoccluded. Its two regional fractions are
already recorded per episode; `camera_coverage_fraction` combines them, area-weighted, into one whole-target number.

`reach` answers what a camera would need: for each sample, whether any viewpoint on a shell of the given radius sees
it under the same incidence, pixel-size and occlusion rules (an upper bound for any aiming), and how far off the
camera's centre line the sample lies when the camera points at the target centre (the field of view that pointing
strategy needs). It is geometry only: no rendering, lighting or perception.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from autonomous.environment.flight_math import fibonacci_sphere

INCIDENCE_MAX_DEG = 75.0          # the surface survey's limits (surface_survey.SurfaceSurvey.observe)
MAX_SURFACE_M_PER_PIXEL = 0.02


def camera_coverage_fraction(episode: dict[str, Any], area_m2: dict[str, float]) -> float:
    """Area-weighted camera-aware coverage over the labelled surfaces; NaN without a surface survey."""
    total, seen = 0.0, 0.0
    for region, area in (area_m2 or {}).items():
        try:
            fraction = float(episode.get(f"{region}_coverage_fraction"))
        except (TypeError, ValueError):
            return math.nan
        if not math.isfinite(fraction):
            return math.nan
        total += float(area)
        seen += fraction * float(area)
    return seen / total if total > 0 else math.nan


def shell_viewpoints(count: int, radius_m: float, centre_m=(0.0, 0.0, 0.0)) -> np.ndarray:
    """Approximately uniform viewpoints on a sphere of radius_m about the target centre."""
    return np.asarray(fibonacci_sphere(count), dtype=np.float64) * float(radius_m) + np.asarray(centre_m, dtype=np.float64)


def reach(geometry, viewpoints: np.ndarray, *, centre_m=(0.0, 0.0, 0.0), incidence_max_deg: float = INCIDENCE_MAX_DEG,
          max_m_per_pixel: float = MAX_SURFACE_M_PER_PIXEL) -> dict[str, np.ndarray]:
    """Per sample: seen from any viewpoint, and the smallest off-axis angle (deg) at which it is seen when aiming at centre.

    ``geometry`` is a surface_survey.SurveyGeometry (points, normals, double_sided, visibility, focal_pixels).
    """
    points, normals = geometry.points, geometry.normals
    centre = np.asarray(centre_m, dtype=np.float64)
    focal = float(np.min(geometry.focal_pixels))
    cos_limit = math.cos(math.radians(incidence_max_deg))
    seen = np.zeros(len(points), dtype=bool)
    off_axis = np.full(len(points), np.inf)
    for viewpoint in np.asarray(viewpoints, dtype=np.float64):
        delta = points - viewpoint
        distance = np.linalg.norm(delta, axis=1)
        incidence = np.sum(normals * -delta, axis=1) / np.maximum(distance, 1e-9)
        incidence = np.where(geometry.double_sided, np.abs(incidence), incidence)
        ok = (incidence >= cos_limit) & (distance / (focal * np.maximum(incidence, 1e-9)) <= max_m_per_pixel)
        ids = np.flatnonzero(ok)
        if not len(ids):
            continue
        ids = ids[geometry.visibility.clear(viewpoint, points[ids])]
        seen[ids] = True
        boresight = centre - viewpoint
        boresight /= max(np.linalg.norm(boresight), 1e-9)
        cosine = (delta[ids] @ boresight) / np.maximum(distance[ids], 1e-9)
        off_axis[ids] = np.minimum(off_axis[ids], np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))
    return {"seen": seen, "off_axis_deg": off_axis}


def summarize(geometry, result: dict[str, np.ndarray], *, half_angles_deg=(12.5, 14.9, 19.0, 25.0, 30.0, 40.0, 60.0),
              regions=("mirror", "sunshield")) -> dict[str, Any]:
    """Area fractions per region and for the whole labelled surface: reachable by any aiming, and by centre pointing
    with a camera whose (circular) half field of view is each of ``half_angles_deg``."""
    weights = np.asarray(geometry.weights_m2, dtype=np.float64)
    groups = {name: geometry.region == index for index, name in enumerate(regions)}
    groups["whole"] = np.isin(geometry.region, list(range(len(regions))))
    out: dict[str, Any] = {}
    for name, mask in groups.items():
        area = float(weights[mask].sum())
        seen = result["seen"] & mask
        out[name] = {
            "area_m2": area,
            "reachable_fraction": float(weights[seen].sum() / area) if area else math.nan,
            "centre_pointing_fraction": {f"{angle:g}": float(weights[seen & (result["off_axis_deg"] <= angle)].sum() / area)
                                         if area else math.nan for angle in half_angles_deg},
            "half_angle_for_all_reachable_deg": float(result["off_axis_deg"][seen].max()) if seen.any() else math.nan,
        }
    return out
