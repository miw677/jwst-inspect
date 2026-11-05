"""Route camera transitions around finite body bounds with exact segment clearance."""

import numpy as np

from .common import knob
from .frames import unit


def line_distance(a, b, center):
    delta = b - a
    length2 = float(np.dot(delta, delta))
    fraction = np.clip(np.dot(center - a, delta) / length2, 0.0, 1.0) if length2 else 0.0
    return float(np.linalg.norm(a + fraction * delta - center))


def arc_distance(segment, center, lo=0.0, hi=1.0):
    offset = np.asarray(center) - segment["center"]
    u = segment["u"]
    v = segment["v"]
    radius = segment["radius"]
    angle = np.arctan2(np.dot(offset, v), np.dot(offset, u)) % (2 * np.pi)
    lower = lo * segment["angle"]
    upper = hi * segment["angle"]
    candidates = [lower, upper]
    if lower <= angle <= upper:
        candidates.append(angle)
    return min(float(np.linalg.norm(radius * (np.cos(t) * u + np.sin(t) * v) - offset)) for t in candidates)


def tangent_detour(a, b, center, radius):
    x = a - center
    y = b - center
    da = np.linalg.norm(x)
    db = np.linalg.norm(y)
    u = unit(x)
    end = unit(y)
    dot = float(np.clip(np.dot(u, end), -1, 1))
    v = np.cross(np.cross(u, end), u)
    if np.linalg.norm(v) <= knob("OBS_CAMERA_ROUTE_DIRECTION_TOL", 1e-12):
        axis = np.eye(3)[np.argmin(abs(u))]
        v = axis - u * np.dot(axis, u)
    v = unit(v)
    angle = np.arccos(dot)
    first = np.arccos(np.clip(radius / da, -1, 1))
    last = angle - np.arccos(np.clip(radius / db, -1, 1))
    if last <= first:
        raise RuntimeError("camera detour has no positive obstacle arc")
    entry = center + radius * (np.cos(first) * u + np.sin(first) * v)
    leave = center + radius * (np.cos(last) * u + np.sin(last) * v)
    axis_u = unit(entry - center)
    axis_v = -np.sin(first) * u + np.cos(first) * v
    return [
        {"kind": "line", "a": a, "b": entry},
        {"kind": "arc", "a": entry, "b": leave, "center": center.copy(), "radius": radius, "u": axis_u, "v": axis_v, "angle": last - first},
        {"kind": "line", "a": leave, "b": b},
    ]


class CameraRoute:
    def __init__(self, start, end, obstacles):
        self.start = np.asarray(start, dtype=float).copy()
        self.end = np.asarray(end, dtype=float).copy()
        self.obstacles = [{"name": o["name"], "center": np.asarray(o["center"], dtype=float).copy(), "radius": float(o["radius"])} for o in obstacles]
        if not np.isfinite([self.start, self.end]).all():
            raise ValueError("camera route endpoints must be finite")
        margin = knob("OBS_CAMERA_CLEARANCE_M", 1.0)
        padding = knob("OBS_CAMERA_ROUTE_PADDING_FRACTION", 0.001)
        if margin <= 0 or padding <= 0:
            raise ValueError("camera route clearance and padding must be positive")
        self.detours = []
        prefix = []
        suffix = []
        a = self.start.copy()
        b = self.end.copy()
        for obstacle in self.obstacles:
            center = obstacle["center"]
            radius = obstacle["radius"] * (1 + padding) + margin
            obstacle["planning_radius"] = radius
            for endpoint, name in [(a, "departure"), (b, "arrival")]:
                if np.linalg.norm(endpoint - center) < radius:
                    outside = center + unit(endpoint - center) * radius
                    if name == "departure":
                        prefix.append({"kind": "line", "a": a.copy(), "b": outside.copy()})
                        a = outside
                    else:
                        suffix.insert(0, {"kind": "line", "a": outside.copy(), "b": b.copy()})
                        b = outside
                    self.detours.append({"body": obstacle["name"], "kind": name + " within conservative surface bound"})
        pieces = [{"kind": "line", "a": a, "b": b}]
        for _ in range(knob("OBS_CAMERA_ROUTE_MAX_DETOURS", 128)):
            conflict = None
            for index, piece in enumerate(pieces):
                for obstacle in self.obstacles:
                    center = obstacle["center"]
                    radius = obstacle["planning_radius"]
                    distance = line_distance(piece["a"], piece["b"], center) if piece["kind"] == "line" else arc_distance(piece, center)
                    if distance < radius - knob("OBS_CAMERA_ROUTE_POSITION_TOL_M", 0.001):
                        conflict = (index, piece, obstacle)
                        break
                if conflict:
                    break
            if not conflict:
                break
            index, piece, obstacle = conflict
            if piece["kind"] != "line":
                raise RuntimeError(
                    f"camera detour intersects another expanded body: {obstacle['name']}; clearance_m={arc_distance(piece, obstacle['center']) - obstacle['planning_radius']}"
                )
            pieces[index : index + 1] = tangent_detour(piece["a"], piece["b"], obstacle["center"], obstacle["planning_radius"])
            self.detours.append({"body": obstacle["name"], "kind": "tangent approach, circular clearance arc and departure"})
        else:
            raise RuntimeError("camera route exceeded its configured obstacle-resolution bound")
        self.segments = [segment for segment in prefix + pieces + suffix if np.linalg.norm(segment["b"] - segment["a"]) > 0]
        if not self.segments:
            self.segments = [{"kind": "line", "a": self.start, "b": self.end}]
        weights = []
        self.length = 0.0
        for segment in self.segments:
            length = np.linalg.norm(segment["b"] - segment["a"]) if segment["kind"] == "line" else segment["radius"] * segment["angle"]
            segment["length"] = float(length)
            self.length += float(length)
            distances = [
                min((np.linalg.norm(point - o["center"]) - o["radius"] for o in self.obstacles), default=length) for point in (segment["a"], segment["b"])
            ]
            segment["scale"] = np.maximum(distances, knob("OBS_CAMERA_ROUTE_SCALE_FLOOR_M", 1.0))
            weights.append(np.log1p(length / min(segment["scale"])))
        weights = np.asarray(weights)
        self.knots = np.r_[0.0, np.cumsum(weights) / weights.sum()] if weights.sum() else np.array([0.0, 1.0])
        if not weights.sum():
            self.segments = [{"kind": "line", "a": self.start, "b": self.end, "scale": np.ones(2), "length": 0.0}]
        self.prepare_timing()

    def prepare_timing(self):
        samples = knob("OBS_CAMERA_ROUTE_TIMING_SAMPLES", 65)
        if samples < 3:
            raise ValueError("camera route timing requires at least three samples")
        self.timing_u = np.linspace(0.0, 1.0, samples)
        self.timing_values = []
        self.timing_slopes = []
        self.timing_secants = []
        for segment in self.segments:
            values = self.timing_u.copy()
            if segment["kind"] == "line":
                ratio = np.log(segment["scale"][1]) - np.log(segment["scale"][0])
                if abs(ratio) > knob("OBS_CAMERA_ROUTE_LOG_TOL", 1e-8):
                    values = np.expm1(values * ratio) / np.expm1(ratio)
            secants = np.diff(values) * (samples - 1)
            slopes = np.empty(samples)
            denominator = secants[:-1] + secants[1:]
            slopes[1:-1] = np.divide(2 * secants[:-1] * secants[1:], denominator, out=np.zeros_like(denominator), where=denominator > 0)
            slopes[0] = np.clip((3 * secants[0] - secants[1]) / 2, 0, 3 * secants[0])
            slopes[-1] = np.clip((3 * secants[-1] - secants[-2]) / 2, 0, 3 * secants[-1])
            self.timing_values.append(values)
            self.timing_slopes.append(slopes)
            self.timing_secants.append(secants)
        for index in range(len(self.segments) - 1):
            left, right = self.segments[index : index + 2]
            widths = np.diff(self.knots[index : index + 3])
            left_speed = self.timing_secants[index][-1] * left["length"] / widths[0]
            right_speed = self.timing_secants[index + 1][0] * right["length"] / widths[1]
            # One physical tangent speed crosses each geometric join without a second ease-to-rest.
            weight_left = 2 * widths[1] + widths[0]
            weight_right = widths[1] + 2 * widths[0]
            speed = (weight_left + weight_right) / (weight_left / left_speed + weight_right / right_speed) if min(left_speed, right_speed) > 0 else 0.0
            self.timing_slopes[index][-1] = speed * widths[0] / left["length"]
            self.timing_slopes[index + 1][0] = speed * widths[1] / right["length"]

    def fraction(self, index, t):
        lo, hi = self.knots[index : index + 2]
        fraction = float(np.clip((t - lo) / (hi - lo), 0.0, 1.0)) if hi > lo else float(t >= hi)
        count = len(self.timing_u) - 1
        cell = min(int(fraction * count), count - 1)
        local = fraction * count - cell
        start, end = self.timing_values[index][cell : cell + 2]
        first, last = self.timing_slopes[index][cell : cell + 2] / count
        square, cube = local * local, local * local * local
        return float((2 * cube - 3 * square + 1) * start + (cube - 2 * square + local) * first + (-2 * cube + 3 * square) * end + (cube - square) * last)

    def point(self, index, f):
        segment = self.segments[index]
        if f <= 0:
            return segment["a"].copy()
        if f >= 1:
            return segment["b"].copy()
        if segment["kind"] == "line":
            return segment["a"] + f * (segment["b"] - segment["a"])
        angle = f * segment["angle"]
        return segment["center"] + segment["radius"] * (np.cos(angle) * segment["u"] + np.sin(angle) * segment["v"])

    def position(self, t):
        if t <= 0:
            return self.start.copy()
        if t >= 1:
            return self.end.copy()
        index = min(int(np.searchsorted(self.knots, t, side="right") - 1), len(self.segments) - 1)
        return self.point(index, self.fraction(index, t))

    def minimum_distance(self, center, lo=0.0, hi=1.0):
        values = []
        for index, segment in enumerate(self.segments):
            if self.knots[index] > hi or self.knots[index + 1] < lo:
                continue
            first = self.fraction(index, lo)
            last = self.fraction(index, hi)
            values.append(
                line_distance(self.point(index, first), self.point(index, last), center)
                if segment["kind"] == "line"
                else arc_distance(segment, center, first, last)
            )
        return min(values)

    def transport(self, point_transform, rotation):
        self.start = point_transform(self.start)
        self.end = point_transform(self.end)
        for obstacle in self.obstacles:
            obstacle["center"] = point_transform(obstacle["center"])
        for segment in self.segments:
            for key in ("a", "b", "center"):
                if key in segment:
                    segment[key] = point_transform(segment[key])
            for key in ("u", "v"):
                if key in segment:
                    segment[key] = rotation @ segment[key]
