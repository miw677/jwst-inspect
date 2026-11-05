"""Frame complete retained orbit bounds using the actual camera field of view."""

import numpy as np


def context_bound(focus, states, indices, radii, active, origin, coordinates, design_records):
    selected = indices[focus]
    names = [focus]
    offsets = np.asarray(states)[:, :3] - origin
    distances = np.linalg.norm(offsets, axis=1)
    body_radius = float(max(radii[selected]))
    if distances[selected] <= body_radius:
        candidates = np.flatnonzero(np.asarray(active) & (distances > body_radius))
        if len(candidates):
            names.append(next(name for name, index in indices.items() if index == candidates[np.argmin(distances[candidates])]))
    bound = body_radius
    for name in names:
        index = indices[name]
        radius = float(max(radii[index]))
        bound = max(bound, float(distances[index]) + radius)
        points = np.asarray(coordinates(name), dtype=float)
        if len(points):
            bound = max(bound, float(np.linalg.norm(points, axis=1).max()) + radius)
        for record in design_records:
            if record["body"] == name:
                bound = max(bound, float(np.linalg.norm(record["points"], axis=1).max()) + radius)
    if not np.isfinite(bound) or bound <= 0:
        raise ValueError("orbit bounds must be finite and positive")
    return bound, names


def point_bound(point, names, states, indices, radii, active, origin, coordinates, minimum=0.0):
    """Radius about a chosen point (frame coordinates) that holds every named body now and along its retained path, for framing a region such as L2; with no body active the point itself is framed at the minimum radius."""
    point = np.asarray(point, dtype=float)
    minimum = float(minimum)
    if not np.isfinite(minimum) or minimum < 0:
        raise ValueError("point bound minimum must be finite and non-negative")
    offsets = np.asarray(states)[:, :3] - origin
    bound = minimum
    framed = []
    for name in names:
        index = indices[name]
        if not active[index]:
            continue
        radius = float(max(radii[index]))
        bound = max(bound, float(np.linalg.norm(offsets[index] - point)) + radius)
        points = np.asarray(coordinates(name), dtype=float)
        if len(points):
            bound = max(bound, float(np.linalg.norm(points - point, axis=1).max()) + radius)
        framed.append(name)
    # the point is defined by its anchor body, not by the spacecraft parked there; outside their coverage (JWST and Roman past 2026 on the loaded kernels, owner 2026-09-22 19:57 UTC) the region is still framed
    if not framed and minimum <= 0:
        raise ValueError("no active body to frame about the point and no minimum radius to frame the point itself")
    if not np.isfinite(bound) or bound <= 0:
        raise ValueError("point bounds must be finite and positive")
    return bound, framed


def union_bound(names, states, indices, radii, active):
    """Center and radius of a sphere holding the named active bodies at their present positions, each grown by its own radius: the farthest pair sets the diameter and any body still outside grows the sphere."""
    positions = []
    sizes = []
    framed = []
    for name in names:
        index = indices[name]
        if not active[index]:
            continue
        positions.append(np.asarray(states)[index, :3])
        sizes.append(float(max(radii[index])))
        framed.append(name)
    if not framed:
        raise ValueError("no active body to frame together")
    positions = np.asarray(positions, dtype=float)
    sizes = np.asarray(sizes, dtype=float)
    center = positions[0].copy()
    radius = sizes[0]
    if len(framed) > 1:
        # the pair whose outer surfaces lie farthest apart defines the initial sphere
        best = None
        for a in range(len(framed)):
            for b in range(a + 1, len(framed)):
                span = float(np.linalg.norm(positions[a] - positions[b])) + sizes[a] + sizes[b]
                if best is None or span > best[0]:
                    best = (span, a, b)
        span, a, b = best
        axis = positions[b] - positions[a]
        length = float(np.linalg.norm(axis))
        direction = axis / length if length > 0 else np.zeros(3)
        center = positions[a] - direction * sizes[a] + direction * span / 2
        radius = span / 2
        # every remaining body is pulled inside by growing the sphere toward it
        for _ in range(len(framed)):
            reach = np.linalg.norm(positions - center, axis=1) + sizes
            far = int(np.argmax(reach))
            if reach[far] <= radius * (1 + 1e-12):
                break
            offset = positions[far] - center
            distance = float(np.linalg.norm(offset))
            grow = (reach[far] - radius) / 2
            center = center + offset / distance * grow if distance > 0 else center
            radius = radius + grow
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("union bounds must be finite and positive")
    return center, float(radius), framed


def fit_distance(radius, vertical_fov_rad, aspect, margin):
    values = np.asarray([radius, vertical_fov_rad, aspect, margin], dtype=float)
    if not np.isfinite(values).all() or radius <= 0 or not 0 < vertical_fov_rad < np.pi or aspect <= 0 or margin < 1:
        raise ValueError("invalid orbit framing parameters")
    vertical = vertical_fov_rad / 2
    horizontal = np.arctan(np.tan(vertical) * aspect)
    return float(radius / np.sin(min(vertical, horizontal)) * margin)
