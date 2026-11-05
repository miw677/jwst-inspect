"""Double-precision frames and perspective clipping independent of the renderer."""

from __future__ import annotations

import numpy as np


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    if v.ndim == 0 or not np.isfinite(v).all():
        raise ValueError("direction must be a finite vector")
    scale = np.max(np.abs(v), axis=-1, keepdims=True)
    if np.any(scale == 0):
        raise ValueError("zero direction has no orientation")
    scaled = v / scale
    return scaled / np.linalg.norm(scaled, axis=-1, keepdims=True)


def look_rotation(eye, target, up, previous_rotation=None):
    forward = unit(np.asarray(target) - eye)
    up = unit(up)
    from .common import knob

    if np.linalg.norm(np.cross(forward, up)) <= knob("OBS_CAMERA_UP_PARALLEL_TOL", 1e-12):
        up = np.asarray(previous_rotation)[:, 1] if previous_rotation is not None else np.eye(3)[np.argmin(abs(forward))]
        if np.linalg.norm(np.cross(forward, up)) <= knob("OBS_CAMERA_UP_PARALLEL_TOL", 1e-12):
            up = np.asarray(previous_rotation)[:, 0]
    right = unit(np.cross(forward, up))
    return np.column_stack((right, np.cross(right, forward), -forward))


def camera_pose(eye, target, rotation):
    from .common import knob

    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    rotation = np.asarray(rotation, dtype=np.float64)
    if eye.shape != (3,) or target.shape != (3,) or rotation.shape != (3, 3) or not all(np.isfinite(value).all() for value in (eye, target, rotation)):
        raise ValueError("camera pose requires finite positions and a three-dimensional rotation")
    tolerance = knob("OBS_CAMERA_ROTATION_TOL", 1e-8)
    if float(np.abs(rotation.T @ rotation - np.eye(3)).max()) > tolerance or abs(np.linalg.det(rotation) - 1) > tolerance:
        raise ValueError("camera rotation must be a right-handed orthonormal basis")
    if np.linalg.norm(eye - target) == 0:
        raise ValueError("camera eye and target must be distinct")
    return eye.copy(), target.copy(), rotation.copy()


def rotation_quaternion(matrix):
    """Unit quaternion (w, x, y, z) of a proper rotation matrix by Shepperd's method, matching scipy's convention without its per-call overhead."""
    m = np.asarray(matrix, dtype=np.float64)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        s = np.sqrt(trace + 1.0) * 2
        w, x, y, z = 0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w, x, y, z = (m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w, x, y, z = (m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w, x, y, z = (m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s
    return float(w), float(x), float(y), float(z)


def orthonormalize(rotation):
    """Nearest proper rotation to a matrix that drifted by round-off, so a rotation applied every frame never leaves the group."""
    u, _, vt = np.linalg.svd(np.asarray(rotation, dtype=np.float64))
    result = u @ vt
    if np.linalg.det(result) < 0:
        u[:, -1] *= -1
        result = u @ vt
    return result


def orbit_pose(eye, target, rotation, yaw_degrees, pitch_degrees):
    eye, target, rotation = camera_pose(eye, target, rotation)
    angles = np.asarray([yaw_degrees, pitch_degrees], dtype=np.float64)
    if not np.isfinite(angles).all():
        raise ValueError("camera orbit angles must be finite")
    yaw, pitch = np.radians(np.remainder(angles, 360.0))
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    local_yaw = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    local_pitch = np.array([[1.0, 0.0, 0.0], [0.0, cp, sp], [0.0, -sp, cp]])
    delta = rotation @ local_yaw @ local_pitch @ rotation.T
    # the product above accumulates round-off of order 1e-9 per call; a per-frame dwell orbit would leave the tolerance within seconds
    return target + delta @ (eye - target), target, orthonormalize(delta @ rotation)


def pan_pose(eye, target, rotation, horizontal, vertical, fov_y, aspect):
    eye, target, rotation = camera_pose(eye, target, rotation)
    parameters = np.asarray([horizontal, vertical, fov_y, aspect], dtype=np.float64)
    if not np.isfinite(parameters).all() or not 0 < fov_y < np.pi or aspect <= 0:
        raise ValueError("camera pan requires finite displacement and valid perspective geometry")
    span = 2 * np.linalg.norm(target - eye) * np.tan(fov_y / 2)
    translation = span * (horizontal * aspect * rotation[:, 0] + vertical * rotation[:, 1])
    return eye + translation, target + translation, rotation


def controller_rebase_state(values, matrix, origin_shift, coi, active):
    matrix = np.asarray(matrix, dtype=np.float64)
    shift = np.asarray(origin_shift, dtype=np.float64)
    coi = np.asarray(coi, dtype=np.float64)
    if matrix.shape != (4, 4) or shift.shape != (3,) or coi.shape != (3,) or not all(np.isfinite(value).all() for value in (matrix, shift, coi)):
        raise ValueError("controller rebasing requires finite camera coordinates")
    result = {"transform": matrix.ravel().tolist()}
    if active:
        initial = np.asarray(values["initial_transform"], dtype=np.float64).reshape(4, 4).copy()
        initial[3, :3] -= shift
        result["initial_transform"] = initial.ravel().tolist()
        picked = values.get("center_of_interest_picked", [])
        if len(picked):
            result["center_of_interest_picked"] = (np.asarray(picked, dtype=np.float64) - shift).tolist()
    else:
        result.update(
            initial_transform=matrix.ravel().tolist(), center_of_interest=coi.tolist(), center_of_interest_start=coi.tolist(), center_of_interest_picked=[]
        )
    return result


def perspective_ndc_scale(position, projection):
    p = np.asarray(projection, dtype=np.float64).reshape(4, 4)
    position = np.asarray(position, dtype=np.float64)
    if position.shape != (3,) or not np.isfinite(position).all() or not np.isfinite(p).all():
        raise ValueError("camera projection and pivot must be finite")
    if p[3, 3] != 0 or p[2, 3] != -1:
        return None
    if any(p[row, column] != 0 for row, column in ((0, 1), (0, 2), (0, 3), (1, 0), (1, 2), (1, 3), (3, 0), (3, 1))) or p[0, 0] <= 0 or p[1, 1] <= 0:
        raise ValueError("camera pinhole projection has unsupported cross-axis terms")
    xy = 2 * position[2] / np.diag(p)[:2]
    return np.array([xy[0], xy[1], (xy[0] + xy[1]) / 2])


def current_camera_pivot(center_of_interest, initial_transform, transform):
    initial = np.asarray(initial_transform, dtype=np.float64).reshape(4, 4)
    current = np.asarray(transform, dtype=np.float64).reshape(4, 4)
    pivot = np.asarray(center_of_interest, dtype=np.float64)
    if pivot.shape != (3,) or not all(np.isfinite(value).all() for value in (pivot, initial, current)):
        raise ValueError("camera gesture pivot must be finite")
    return (pivot @ initial[:3, :3] + (initial[3, :3] - current[3, :3])) @ current[:3, :3].T


def logarithmic_zoom_translation(pivot, movement, projection, world_speed, zoom_speed, move_speed):
    pivot = np.asarray(pivot, dtype=np.float64)
    movement = np.asarray(movement, dtype=np.float64)
    speed = np.asarray(world_speed, dtype=np.float64)
    if (
        pivot.shape != (3,)
        or movement.shape != (2,)
        or speed.shape != (3,)
        or not all(np.isfinite(value).all() for value in (pivot, movement, speed, [zoom_speed, move_speed]))
    ):
        raise ValueError("zoom inputs must be finite camera-space vectors")
    distance = np.linalg.norm(pivot)
    if distance <= 0:
        raise ValueError("zoom requires a nonzero pivot distance")
    span = perspective_ndc_scale(pivot, projection)
    if span is None:
        raise ValueError("logarithmic zoom requires a perspective camera")
    exponent = float(np.sum(movement) * np.linalg.norm(span / distance * speed) * zoom_speed * move_speed)
    with np.errstate(over="raise", invalid="raise"):
        fraction = -np.expm1(-exponent)
    fraction = min(fraction, np.nextafter(1.0, 0.0))
    result = pivot * fraction
    if not np.isfinite(result).all():
        raise ValueError("zoom displacement is outside floating-point range")
    return result


def frame_transform(name, states, indices):
    identity = np.eye(3)
    if name == "barycentric":
        return np.zeros(3), identity
    body = {"heliocentric": "Sun", "earth": "Earth", "moon": "Moon", "sun_earth_rotating": "Earth"}[name]
    origin = states[indices[body], :3]
    if name != "sun_earth_rotating":
        return origin.copy(), identity
    r = states[indices["Earth"], :3] - states[indices["Sun"], :3]
    v = states[indices["Earth"], 3:] - states[indices["Sun"], 3:]
    x = unit(r)
    z = unit(np.cross(r, v))
    return origin.copy(), np.column_stack((x, np.cross(z, x), z))


def context_radius(center, origin, positions, active, body_radius, factor):
    distance = float(np.linalg.norm(np.asarray(center) - origin))
    if distance == 0:
        neighbors = np.linalg.norm(np.asarray(positions)[active] - origin, axis=1)
        neighbors = neighbors[neighbors > body_radius]
        distance = float(neighbors.min()) if len(neighbors) else body_radius
    return max(distance * factor, body_radius * factor)


def sky_pose(center, radius, direction, observer_radii, look_distance):
    direction = unit(direction)
    eye = np.asarray(center) + direction * radius * observer_radii
    return eye, eye + direction * look_distance


def occulting_body(eye, target, positions, radii, orientations, names, ignore):
    """Name of the nearest oriented ellipsoid the eye-to-target segment enters, or None; every candidate body is tested in one vectorised pass."""
    eye = np.asarray(eye, dtype=np.float64)
    ray = np.asarray(target, dtype=np.float64) - eye
    chosen = [i for i, name in enumerate(names) if name != ignore and name in orientations]
    if not chosen:
        return None
    bases = np.stack([np.asarray(orientations[names[i]], dtype=np.float64) for i in chosen])
    scale = np.asarray(radii, dtype=np.float64)[chosen]
    offset = np.einsum("j,ijk->ik", eye, bases) - np.einsum("ij,ijk->ik", np.asarray(positions, dtype=np.float64)[chosen], bases)
    offset = offset / scale
    direction = np.einsum("j,ijk->ik", ray, bases) / scale
    a = np.einsum("ij,ij->i", direction, direction)
    b = np.einsum("ij,ij->i", offset, direction)
    c = np.einsum("ij,ij->i", offset, offset) - 1
    discriminant = b * b - a * c
    hit = (a != 0) & (discriminant >= 0)
    if not hit.any():
        return None
    root = np.sqrt(np.where(hit, discriminant, 0.0))
    safe_a = np.where(a != 0, a, 1.0)
    enter = np.maximum(0.0, (-b - root) / safe_a)
    leave = (-b + root) / safe_a
    hit &= (leave > 0) & (enter < 1)
    if not hit.any():
        return None
    order = np.flatnonzero(hit)
    return names[chosen[order[np.argmin(enter[order])]]]


def _clip_project(a, b, valid, fov_y, aspect, near):
    """Clip camera-space segments against the near plane and the four frustum sides in one parametric pass, then project the survivors to normalized device xy."""
    tan = np.tan(fov_y / 2)
    planes = np.array([[0, 0, -1, -near], [1, 0, -tan * aspect, 0], [-1, 0, -tan * aspect, 0], [0, 1, -tan, 0], [0, -1, -tan, 0]], dtype=float)
    valid = valid & np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
    # signed distances of both ends to every plane at once; a segment outside any one plane at both ends is gone
    da = a @ planes[:, :3].T + planes[:, 3]
    db = b @ planes[:, :3].T + planes[:, 3]
    valid &= ~np.any((da < 0) & (db < 0), axis=1)
    # the clipped segment is the parametric range that stays inside every plane: the latest entry to the earliest exit
    denominator = da - db
    t = np.divide(da, denominator, out=np.zeros_like(da), where=denominator != 0)
    entry = np.where(da < 0, t, 0.0).max(axis=1)
    exit_ = np.where(db < 0, t, 1.0).min(axis=1)
    valid &= entry <= exit_
    delta = b - a
    clipped_a = a + entry[:, None] * delta
    clipped_b = a + exit_[:, None] * delta
    segments = np.stack((clipped_a, clipped_b), axis=1)
    xy = np.full((len(segments), 2, 2), np.nan)
    depth = -segments[:, :, 2, None]
    np.divide(segments[:, :, :2], depth, out=xy, where=valid[:, None, None] & (depth != 0))
    xy /= np.array([tan * aspect, tan])
    # the image-plane depth rides with each end so a later pass can test the segment against the rendered depth buffer
    return np.concatenate((xy, np.where(valid[:, None, None], depth, np.nan)), axis=2), valid


def project_segments(points, eye, rotation, fov_y, aspect, near, depth=False):
    points = (np.asarray(points, dtype=np.float64) - np.asarray(eye)) @ rotation
    width = 3 if depth else 2
    if len(points) < 2:
        return np.empty((0, 2, width))
    xyz, valid = _clip_project(points[:-1], points[1:], np.ones(len(points) - 1, dtype=bool), fov_y, aspect, near)
    return xyz[valid][:, :, :width] if valid.any() else np.empty((0, 2, width))


def project_curves(curves, eye, rotation, fov_y, aspect, near, depth=False):
    """Project many polylines in one pass; returns one clipped segment array per curve (xy, or xy plus image-plane depth), identical to project_segments on each."""
    width = 3 if depth else 2
    lengths = np.array([len(curve) for curve in curves], dtype=int)
    if not len(curves) or lengths.sum() == 0:
        return [np.empty((0, 2, width)) for _ in curves]
    points = (np.concatenate([np.asarray(curve, dtype=np.float64).reshape(-1, 3) for curve in curves]) - np.asarray(eye)) @ rotation
    ends = np.cumsum(lengths)
    # a consecutive pair that straddles two curves is not a segment of either
    within = np.ones(len(points) - 1, dtype=bool)
    within[ends[:-1] - 1] = False
    xyz, valid = _clip_project(points[:-1], points[1:], within, fov_y, aspect, near)
    result = []
    start = 0
    for length, end in zip(lengths, ends, strict=True):
        keep = valid[start : end - 1] if length else np.zeros(0, dtype=bool)
        result.append(xyz[start : end - 1][keep][:, :, :width] if keep.any() else np.empty((0, 2, width)))
        start = end
    return result


def ndc_to_pixels(xy, shape):
    """Normalized device xy (y up) to depth-image pixel coordinates (column, row) with row zero at the top."""
    height, width = shape
    xy = np.asarray(xy, dtype=np.float64)
    return np.column_stack(((xy[..., 0] + 1.0) * 0.5 * width, (1.0 - xy[..., 1]) * 0.5 * height))


def depth_hidden_chains(chain, depth, bbox, step_px, tolerance, floor_m):
    """Split one projected chain (x, y, image-plane depth) into the runs the rendered depth buffer leaves in front; every segment is sampled at step_px along the screen with perspective-correct depth."""
    chain = np.asarray(chain, dtype=np.float64)
    if len(chain) < 2:
        return []
    if bbox is None:
        return [chain[:, :2]]
    shape = depth.shape
    pixels = ndc_to_pixels(chain[:, :2], shape)
    low, high = pixels.min(axis=0), pixels.max(axis=0)
    # a chain whose screen box misses every rendered pixel cannot be hidden
    if high[0] < bbox[0] or low[0] > bbox[2] or high[1] < bbox[1] or low[1] > bbox[3]:
        return [chain[:, :2]]
    lengths = np.linalg.norm(np.diff(pixels, axis=0), axis=1)
    counts = np.maximum(1, np.ceil(lengths / step_px)).astype(int)
    starts = np.concatenate(([0], np.cumsum(counts)))
    total = starts[-1] + 1
    segment = np.repeat(np.arange(len(counts)), counts)
    local = np.arange(total - 1) - starts[segment]
    t = local / counts[segment]
    t = np.append(t, 1.0)
    segment = np.append(segment, len(counts) - 1)
    a, b = pixels[segment], pixels[np.minimum(segment + 1, len(pixels) - 1)]
    sample_px = a + (b - a) * t[:, None]
    inverse = 1.0 / chain[:, 2]
    sample_depth = 1.0 / (inverse[segment] + (inverse[np.minimum(segment + 1, len(pixels) - 1)] - inverse[segment]) * t)
    column = np.clip(np.floor(sample_px[:, 0]).astype(int), 0, shape[1] - 1)
    row = np.clip(np.floor(sample_px[:, 1]).astype(int), 0, shape[0] - 1)
    rendered = depth[row, column]
    hidden = np.isfinite(rendered) & (rendered > 0) & (sample_depth > rendered * (1.0 + tolerance) + floor_m)
    if not hidden.any():
        return [chain[:, :2]]
    if hidden.all():
        return []
    vertex_sample = starts
    chains = []
    changes = np.flatnonzero(hidden[:-1] != hidden[1:])
    run_starts = np.concatenate(([0], changes + 1))
    run_ends = np.concatenate((changes, [total - 1]))
    for first, last in zip(run_starts, run_ends, strict=True):
        if hidden[first]:
            continue
        points = []
        if first > 0:
            # the silhouette lies between the last hidden sample and this visible one; take the midpoint in normalized coordinates
            points.append(_sample_ndc(chain, segment, t, first - 1, first))
        inside = np.flatnonzero((vertex_sample >= first) & (vertex_sample <= last))
        points.extend(chain[inside, :2])
        if last < total - 1:
            points.append(_sample_ndc(chain, segment, t, last, last + 1))
        if len(points) >= 2:
            chains.append(np.asarray(points, dtype=np.float64))
    return chains


def _sample_ndc(chain, segment, t, i, j):
    """Normalized xy midway between samples i and j of a chain sampling."""

    def at(k):
        s = segment[k]
        e = min(s + 1, len(chain) - 1)
        return chain[s, :2] + (chain[e, :2] - chain[s, :2]) * t[k]

    return 0.5 * (at(i) + at(j))


def depth_bbox(depth):
    """Pixel box (column min, row min, column max, row max) of every rendered pixel in a depth image, or None when nothing was rendered."""
    finite = np.isfinite(depth) & (depth > 0)
    rows = np.flatnonzero(finite.any(axis=1))
    if not len(rows):
        return None
    columns = np.flatnonzero(finite.any(axis=0))
    return (int(columns[0]), int(rows[0]), int(columns[-1]), int(rows[-1]))


def source_directions(ra_deg, dec_deg):
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    return np.column_stack((np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)))


def segment_chains(segments):
    segments = np.asarray(segments, dtype=np.float64)
    if not len(segments):
        return []
    breaks = np.flatnonzero(np.any(segments[:-1, 1] != segments[1:, 0], axis=1)) + 1
    return [np.concatenate((part[:, 0], part[-1:, 1])) for part in np.split(segments, breaks)]


def label_layout(anchors, sizes, canvas, padding, reserved=(), previous=None, hysteresis=0.0):
    """Place each label at the nearest free slot to its anchor; a label keeps its previous offset while that slot is free and within the hysteresis of the nearest one, so a tie above and below its anchor cannot flip it for a frame."""
    anchors = np.asarray(anchors, dtype=np.float64)
    sizes = np.asarray(sizes, dtype=np.float64)
    canvas = np.asarray(canvas, dtype=np.float64)
    placed = list(reserved)
    fixed = len(placed)
    chunk = 24
    previous = previous if previous is not None else [None] * len(anchors)
    for anchor, size, held in zip(anchors, sizes, previous, strict=False):
        if np.any(size + 2 * padding > canvas):
            raise ValueError("annotation label does not fit the viewport")
        step = size[1] + padding
        offsets = np.arange(int(np.ceil(canvas[1] / step)) + 1) * step
        vertical = np.ravel(np.column_stack((offsets, -offsets)))
        horizontal = np.array([0.0, size[0] + padding, -size[0] - padding])
        offsets = np.column_stack((np.repeat(horizontal, len(vertical)), np.tile(vertical, 3)))
        candidates = np.clip(anchor + offsets, padding, canvas - size - padding)
        # candidates are tested nearest first in small chunks; the first free chunk holds the answer, so a clear anchor costs one overlap test
        candidates = candidates[np.argsort(np.sum((candidates - anchor) ** 2, axis=1), kind="stable")]
        selected = None
        boxes = (np.asarray([position for position, _ in placed]), np.asarray([other_size for _, other_size in placed])) if placed else None

        def free_of(block, boxes=boxes, size=size, gap=padding):
            if boxes is None:
                return block
            overlap = np.all(block[:, None, :] < boxes[0] + boxes[1] + gap, axis=2) & np.all(block[:, None, :] + size + gap > boxes[0], axis=2)
            return block[~np.any(overlap, axis=1)]

        if held is not None and hysteresis > 0:
            # the previous offset stands while it still clears its neighbours, giving up the gap before the place; past that a slot on the same side wins unless another side is nearer by more than the hysteresis
            kept = free_of(np.clip(anchor + np.asarray(held, dtype=np.float64), padding, canvas - size - padding)[None, :], gap=0.0)
            free = free_of(candidates)
            nearest = float(np.linalg.norm(free[0] - anchor)) if len(free) else np.inf
            if len(kept) and float(np.linalg.norm(kept[0] - anchor)) <= nearest + hysteresis:
                selected = kept[0]
            elif len(free):
                same = np.all(np.sign(np.round(free - anchor, 6)) == np.sign(np.round(np.asarray(held, dtype=np.float64), 6)), axis=1)
                selected = free[np.argmin(np.linalg.norm(free - anchor, axis=1) + np.where(same, 0.0, hysteresis))]
        else:
            for start in range(0, len(candidates), chunk):
                free = free_of(candidates[start : start + chunk])
                if len(free):
                    selected = free[0]
                    break
        if selected is None:
            raise ValueError("annotation labels exceed the available viewport layout")
        placed.append((selected, size))
    return np.array([position for position, size in placed[fixed:]])


def camera_slerp(a, b, fraction):
    a = unit(a)
    b = unit(b)
    dot = float(np.clip(np.dot(a, b), -1, 1))
    if fraction <= 0:
        return a.copy()
    if fraction >= 1:
        return b.copy()
    tangent = b - dot * a
    norm = np.linalg.norm(tangent)
    if norm <= np.finfo(float).eps:
        if dot >= 0:
            return unit((1 - fraction) * a + fraction * b)
        axis = np.eye(3)[np.argmin(np.abs(a))]
        tangent = unit(axis - a * np.dot(axis, a))
        return np.cos(np.pi * fraction) * a + np.sin(np.pi * fraction) * tangent
    angle = np.arctan2(norm, dot)
    return np.cos(angle * fraction) * a + np.sin(angle * fraction) * tangent / norm


def ease_curve(t, kind, smoothness):
    """Blend progress for a camera transition: smoothstep rests at both ends; rolling keeps a floor of speed at the ends so a film never shows a still frame at a chapter edge."""
    t = float(np.clip(t, 0.0, 1.0))
    smooth = t * t * (3 - 2 * t)
    if kind == "smoothstep":
        return smooth
    if kind == "rolling":
        if not 0 <= smoothness < 1:
            raise ValueError("rolling ease smoothness must lie in [0, 1)")
        return (1 - smoothness) * t + smoothness * smooth
    raise ValueError(f"unknown ease curve {kind!r}")


def camera_arc(eye0, eye1, center, fraction):
    a = np.asarray(eye0) - center
    b = np.asarray(eye1) - center
    if fraction <= 0:
        return np.asarray(eye0).copy()
    if fraction >= 1:
        return np.asarray(eye1).copy()
    distance = np.exp((1 - fraction) * np.log(np.linalg.norm(a)) + fraction * np.log(np.linalg.norm(b)))
    return np.asarray(center) + camera_slerp(a, b, fraction) * distance
