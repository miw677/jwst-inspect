"""Keep navigation outside physical bodies and measured local terrain."""

import math
import time

import numpy as np
import spiceypy as spice
from scipy.optimize import brentq

from .common import knob
from .ephemeris import SPICE_LOCK
from .terrain import geodetic_xyz


def surface_radius_bound(radii, model=None):
    maximum = 0.0
    if model:
        maximum = max(0.0, float(model.elevation.manifest["maximum_source_units"]) * model.elevation.factor)
        if model.geoid:
            maximum += max(0.0, float(model.geoid.manifest["maximum_source_units"]) * model.geoid.factor)
    return float(max(radii)) + maximum


def surface_zoom_displacement(eye, pivot, requested, bodies):
    eye = np.asarray(eye, dtype=float)
    pivot = np.asarray(pivot, dtype=float)
    requested = np.asarray(requested, dtype=float)
    distance = float(np.linalg.norm(pivot))
    if distance <= 0 or not np.isfinite([eye, pivot, requested]).all():
        raise ValueError("surface zoom requires a finite nonzero pivot")
    direction = pivot / distance
    available = distance
    constraints = []
    for body in bodies:
        basis = np.asarray(body["basis"])
        center = np.asarray(body["center"])
        radii = np.asarray(body["radii"])
        start = basis.T @ (eye - center)
        end = start + basis.T @ pivot
        delta = end - start
        closest = start + np.clip(-np.dot(start, delta) / np.dot(delta, delta), 0.0, 1.0) * delta
        if np.linalg.norm(closest) > surface_radius_bound(radii, body.get("model")) + knob("OBS_CAMERA_CLEARANCE_M", 1.0):
            continue
        safe, report = constrain_segment(start, end, radii, body.get("model"), body.get("classify"), ocean_mask=body.get("ocean_mask"))
        if report:
            free = max(0.0, float(np.dot(basis @ (safe - start), direction)) - knob("OBS_CAMERA_ZOOM_ROUNDOFF_M", 0.001))
            available = min(available, free)
            constraints.append({"body": body["name"], "free_distance_m": free, "kind": report["kind"]})
    if not constraints:
        return requested, []
    reference = max(available, knob("OBS_CAMERA_CLEARANCE_M", 1.0))
    amount = float(np.dot(requested, direction)) * reference / distance
    if amount > 0:
        amount = min(amount, available)
    return direction * amount, constraints


def arc_shell_clearance(start, end, arc_center, body_center, surface_radius):
    distances = np.linalg.norm(np.asarray([start, end]) - arc_center, axis=1)
    offset = float(np.linalg.norm(np.asarray(body_center) - arc_center))
    return max(float(distances.min()) - offset, offset - float(distances.max())) - surface_radius


def surface_point(local, radii, model=None, classify=None):
    a = float(model.a if model else max(radii))
    flattening = 1 / model.inverse_flattening if model and model.inverse_flattening else 0.0
    if model is None:
        direction = local / np.linalg.norm(local)
        radius = 1 / np.sqrt(np.sum((direction / np.asarray(radii)) ** 2))
        surface = direction * radius
        normal = surface / np.asarray(radii) ** 2
        return surface, normal / np.linalg.norm(normal)
    with SPICE_LOCK:
        lon, lat, _ = spice.recgeo(np.asarray(local, dtype=float), a, flattening)
    longitude, latitude = np.degrees([lon, lat])
    height = float(model.elevation.sample(longitude, latitude))
    if model.geoid is not None:
        height += float(model.geoid.sample(longitude, latitude))
    if classify is not None and classify(longitude, latitude) == 0:
        height = float(model.geoid.sample(longitude, latitude))
    normal = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    return geodetic_xyz(longitude, latitude, height, a, model.inverse_flattening), normal


class _SweepBudget:
    def __init__(self):
        self.limit = knob("OBS_CAMERA_GUARD_MAX_SOURCE_SAMPLES", 4096)
        self.query_limit = knob("OBS_CAMERA_GUARD_MAX_QUERY_SAMPLES", 256)
        self.interval_limit = knob("OBS_CAMERA_GUARD_MAX_INTERVALS", 256)
        self.samples = 0
        self.intervals = 0
        self.reason = None
        if self.limit < 1 or self.query_limit < 1 or self.interval_limit < 1:
            raise ValueError("camera guard work budgets must be positive")

    def reserve(self, count):
        if count > min(self.query_limit, self.limit - self.samples):
            return False
        self.samples += count
        return True


def _field_upper(field, bounds, budget):
    west, south, east, north = bounds
    x0 = (west + 180) / 360 * field.width - 0.5
    x1 = (east + 180) / 360 * field.width - 0.5
    y0 = float(np.clip((90 - north) / 180 * field.height - 0.5, 0, field.height - 1))
    y1 = float(np.clip((90 - south) / 180 * field.height - 0.5, 0, field.height - 1))
    nx = max(0, math.floor(x1) - math.ceil(x0) + 1)
    ny = max(0, math.floor(y1) - math.ceil(y0) + 1)
    if not budget.reserve(4 * (nx + 2) * (ny + 2)):
        budget.reason = "source sample budget"
        if field.manifest.get("missing") != 0:
            return None
        maximum = float(field.manifest["maximum_source_units"])
    else:
        x = np.unique(np.r_[x0, np.arange(math.ceil(x0), math.floor(x1) + 1), x1])[None, :]
        y = np.unique(np.r_[y0, np.arange(math.ceil(y0), math.floor(y1) + 1), y1])[:, None]
        ix = np.floor(x).astype(int)
        iy = np.floor(y).astype(int)
        dx = x - ix
        dy = y - iy
        upper = (1 - dx) * field.samples[iy, ix % field.width] + dx * field.samples[iy, (ix + 1) % field.width]
        lower = (1 - dx) * field.samples[np.minimum(iy + 1, field.height - 1), ix % field.width] + dx * field.samples[
            np.minimum(iy + 1, field.height - 1), (ix + 1) % field.width
        ]
        values = (1 - dy) * upper + dy * lower
        if not np.isfinite(values).all():
            budget.reason = "missing source elevations"
            return None
        maximum = float(np.max(values))
    polar_edge = 90 - 90 / field.height
    # Bound polar blending as a convex combination, including interior extrema.
    if north > polar_edge or south < -polar_edge:
        extrema = [south, north] + ([0.0] if south <= 0 <= north else [])
        weights = np.clip((90 - np.abs(extrema)) / (90 / field.height), 0, 1)
        poles = []
        if north > polar_edge:
            poles.append(float(field.poles[0]))
        if south < -polar_edge:
            poles.append(float(field.poles[1]))
        if not np.isfinite(poles).all():
            budget.reason = "missing polar elevations"
            return None
        maximum = max(weight * maximum + (1 - weight) * pole for weight in (min(weights), max(weights)) for pole in poles)
    factor = float(field.factor)
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError("camera guard requires positive terrain height units")
    return maximum * factor


def _surface_upper(model, bounds, classify, budget, ocean_mask=None):
    elevation = _field_upper(model.elevation, bounds, budget)
    if elevation is None:
        return None
    geoid = _field_upper(model.geoid, bounds, budget) if model.geoid is not None else 0.0
    if geoid is None:
        return None
    ocean_possible = classify is not None
    if ocean_possible and ocean_mask is not None:
        west, south, east, north = bounds
        height, width = ocean_mask.shape
        x0 = math.floor((west + 180) / 360 * width)
        x1 = math.floor((east + 180) / 360 * width)
        y0 = max(0, min(height - 1, math.floor((90 - north) / 180 * height)))
        y1 = max(0, min(height - 1, math.floor((90 - south) / 180 * height)))
        if budget.reserve((x1 - x0 + 1) * (y1 - y0 + 1)):
            values = ocean_mask[np.arange(y0, y1 + 1)[:, None], np.arange(x0, x1 + 1)[None, :] % width]
            ocean_possible = not np.isfinite(values).all() or bool(np.any(values == 0))
            if np.all(values == 0):
                elevation = 0.0
    return (max(elevation, 0.0) if ocean_possible else elevation) + geoid


def _interval_geometry(start, end, model):
    midpoint = (start + end) / 2
    half = (end - start) / 2
    radius = float(np.linalg.norm(half))
    a = float(model.a)
    f = 1 / model.inverse_flattening if model.inverse_flattening else 0.0
    b = a * (1 - f)
    norm = float(np.linalg.norm(midpoint))
    minimum_curvature = b * b / a
    denominator = norm - radius - a + minimum_curvature
    if denominator <= 0:
        return None
    with SPICE_LOCK:
        lon, lat, height = spice.recgeo(midpoint, a, f)
    normal = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    height_lower = height - abs(float(np.dot(half, normal)))
    longitude = np.degrees(lon)
    latitude = np.degrees(lat)
    xy = end[:2] - start[:2]
    fraction = np.clip(-np.dot(start[:2], xy) / np.dot(xy, xy), 0.0, 1.0) if np.any(xy) else 0.0
    if np.linalg.norm(start[:2] + fraction * xy) > 0:
        angles = np.arctan2(np.sin(np.arctan2([start[1], end[1]], [start[0], end[0]]) - lon), np.cos(np.arctan2([start[1], end[1]], [start[0], end[0]]) - lon))
        west, east = longitude + np.degrees([min(angles), max(angles)])
    else:
        west, east = longitude - 180.0, longitude + 180.0
    # A normal ray keeps its geodetic footprint; curvature bounds nearby rays.
    transverse = float(np.linalg.norm(half - normal * np.dot(half, normal)))
    angular_bound = min(np.pi, radius / denominator)
    if radius and radius < denominator:
        normal_difference = transverse / radius * np.expm1(radius / denominator)
        angular_bound = min(angular_bound, 2 * np.arcsin(min(1.0, normal_difference / 2)))
    latitude_radius = np.degrees(angular_bound)
    bounds = (float(west), max(-90.0, latitude - latitude_radius), float(east), min(90.0, latitude + latitude_radius))
    return height_lower, bounds


def _terrain_segment(start, end, radii, model, classify, margin, telemetry, ocean_mask):
    began = time.perf_counter()
    budget = _SweepBudget()
    delta = end - start
    length = float(np.linalg.norm(delta))
    tolerance = knob("OBS_CAMERA_GUARD_TERRAIN_POSITION_TOL_M", 0.001)
    if tolerance <= 0:
        raise ValueError("camera terrain guard position tolerance must be positive")
    fields = [model.elevation] + ([model.geoid] if model.geoid is not None else [])
    maximum = sum(float(field.manifest["maximum_source_units"]) * field.factor for field in fields)
    if classify is not None:
        maximum = max(float(model.elevation.manifest["maximum_source_units"]) * model.elevation.factor, 0.0) + sum(
            float(field.manifest["maximum_source_units"]) * field.factor for field in fields[1:]
        )
    complete = all(field.manifest.get("missing") == 0 for field in fields)
    accepted = 0.0
    pending = [(0.0, 1.0)]
    reason = None
    while pending and budget.intervals < budget.interval_limit:
        lo, hi = pending.pop()
        budget.intervals += 1
        geometry = _interval_geometry(start + lo * delta, start + hi * delta, model)
        certified = False
        budget.reason = None
        if geometry is not None:
            height_lower, bounds = geometry
            if complete and height_lower >= maximum + margin:
                certified = True
            else:
                upper = _surface_upper(model, bounds, classify, budget, ocean_mask)
                certified = upper is not None and height_lower >= upper + margin
        if certified:
            accepted = hi
            continue
        if (hi - lo) * length <= tolerance or budget.samples >= budget.limit:
            reason = budget.reason or "terrain clearance bound"
            break
        middle = (lo + hi) / 2
        if middle in (lo, hi):
            reason = "floating-point subdivision limit"
            break
        pending.extend(((middle, hi), (lo, middle)))
    if pending and reason is None:
        reason = "interval budget"
    details = {
        "method": "ordered source-raster interval bounds",
        "accepted_fraction": accepted,
        "requested_m": length,
        "intervals": budget.intervals,
        "source_samples": budget.samples,
        "max_intervals": budget.interval_limit,
        "max_source_samples": budget.limit,
        "max_query_samples": budget.query_limit,
        "source_coverage": "complete" if complete else "local finite raster bounds only",
        "ocean_bound": "nearest source classification where budget permits; ocean otherwise possible"
        if ocean_mask is not None
        else ("ocean possible wherever a classifier is supplied" if classify is not None else "not applicable"),
        "position_tolerance_m": tolerance,
        "elapsed_s": time.perf_counter() - began,
        "limitation": "source bilinear geometry; renderer tessellation error and features below source resolution are not inferred",
    }
    if telemetry is not None:
        telemetry.update(details)
    if accepted == 1.0:
        return end, None
    point = start + accepted * delta
    return point, {"kind": "swept terrain clearance", "reason": reason, **details}


def constrain_segment(start, end, radii, model=None, classify=None, telemetry=None, ocean_mask=None):
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    radii = np.asarray(radii, dtype=float)
    if start.shape != (3,) or end.shape != (3,) or radii.shape != (3,) or not np.isfinite([start, end, radii]).all() or np.any(radii <= 0):
        raise ValueError("camera clearance requires finite three-dimensional points and positive body radii")
    if ocean_mask is not None and (classify is None or not isinstance(ocean_mask, np.ndarray) or ocean_mask.ndim != 2 or 0 in ocean_mask.shape):
        raise ValueError("camera ocean bounds require the matching nearest-neighbor classification raster")
    margin = knob("OBS_CAMERA_CLEARANCE_M", 1.0)
    if margin <= 0:
        raise ValueError("camera surface clearance must be positive")
    delta = end - start
    length = np.linalg.norm(delta)
    if not np.isfinite(length):
        raise ValueError("camera movement must be finite")
    minimum = 0.0
    if model:
        minimum = float(model.elevation.manifest["minimum_source_units"]) * model.elevation.factor
        if model.geoid:
            minimum += float(model.geoid.manifest["minimum_source_units"]) * model.geoid.factor
    core = max(np.finfo(float).eps, float(min(radii)) + min(0.0, minimum))
    closest = float(np.clip(-np.dot(start, delta) / np.dot(delta, delta), 0.0, 1.0)) if length else 0.0
    scaled_start = start / radii
    scaled_delta = delta / radii
    ellipsoid_closest = float(np.clip(-np.dot(scaled_start, scaled_delta) / np.dot(scaled_delta, scaled_delta), 0.0, 1.0)) if length else 0.0

    def clearance(fraction):
        point = start + fraction * delta
        if np.linalg.norm(point) <= core:
            return np.linalg.norm(point) - core - margin
        surface, normal = surface_point(point, radii, model, classify)
        return float(np.dot(point - surface, normal)) - margin

    try:
        before = clearance(0.0)
    except ValueError as exc:
        if model is None or str(exc) != "terrain query intersects missing source elevations":
            raise
        report = {"kind": "terrain coverage unavailable", "reason": str(exc), "requested_m": float(length), "accepted_fraction": 0.0}
        if telemetry is not None:
            telemetry.update(report)
        return start, report
    if before < (0.0 if model is not None else -knob("OBS_CAMERA_GUARD_POSITION_TOL_M", 0.001)):
        point = start if np.linalg.norm(start) > 0 else np.array([max(radii), 0.0, 0.0])
        surface, normal = surface_point(point, radii, model, classify)
        return surface + normal * margin, {"kind": "invalid starting clearance", "requested_m": float(length)}
    if length == 0:
        return end, None
    if model is not None:
        return _terrain_segment(start, end, radii, model, classify, margin, telemetry, ocean_mask)
    candidates = sorted(set((closest, ellipsoid_closest, 1.0)))
    limit = next((fraction for fraction in candidates if clearance(fraction) < 0), None)
    if limit is None:
        return end, None
    fraction = brentq(
        lambda fraction: max(0.0, before) if fraction == 0 else clearance(fraction),
        0.0,
        limit,
        xtol=knob("OBS_CAMERA_GUARD_FRACTION_TOL", 1e-13),
        rtol=knob("OBS_CAMERA_GUARD_RELATIVE_TOL", 1e-13),
    )
    point = start + fraction * delta
    surface, normal = surface_point(point, radii, model, classify)
    adjusted = surface + normal * (margin + knob("OBS_CAMERA_GUARD_ROUNDOFF_MARGIN_M", 0.0001))
    return adjusted, {"kind": "surface clearance", "requested_m": float(length), "accepted_fraction": float(fraction), "clearance_m": margin}
