"""Frame-aware dated annotation curves and isolated observed simulation histories."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .frames import unit


def accepted_inspector_position(snapshot, packet):
    if not packet or not packet.get("active", False):
        return None
    if packet.get("name") != "VERITAS" or packet.get("frame") != "ECLIPJ2000" or packet.get("origin") != "SSB" or packet.get("units") != "m,m/s,kg,s,rad":
        raise ValueError("inspector annotation requires declared VERITAS barycentric ECLIPJ2000 SI state")
    if packet["et"] != snapshot["et"] or packet["environment_branch"] != snapshot["branch"]:
        raise ValueError("inspector annotation requires one synchronized accepted world epoch and branch")
    state = np.asarray(packet["body_state"], dtype=np.float64)
    if not packet.get("branch") or not np.isfinite(packet["et"]) or state.shape != (6,) or not np.isfinite(state).all():
        raise ValueError("inspector annotation requires a finite accepted body state and branch")
    return state[:3].copy()


def marker_projection(position, eye, rotation, fov, aspect, epsilon, margin):
    relative = (np.asarray(position, dtype=np.float64) - np.asarray(eye, dtype=np.float64)) @ rotation
    behind = bool(relative[2] >= 0)
    denominator = max(abs(relative[2]), epsilon)
    xy = relative[:2] / denominator / np.array([np.tan(fov / 2) * aspect, np.tan(fov / 2)])
    if behind or np.max(abs(xy)) > 1:
        norm = np.max(abs(xy))
        xy = (xy / norm if norm else np.array([1.0, 0.0])) * margin
    return xy, behind


def frame_coordinates(points, sun, earth, moon, frame):
    points = np.asarray(points, dtype=np.float64)
    if frame == "barycentric":
        return points.copy()
    origins = {"heliocentric": sun, "earth": earth, "moon": moon, "sun_earth_rotating": earth}
    if frame not in origins:
        raise ValueError(f"unsupported trajectory frame: {frame}")
    relative = points - np.asarray(origins[frame])[:, :3]
    if frame != "sun_earth_rotating":
        return relative
    displacement = np.asarray(earth) - sun
    x = unit(displacement[:, :3])
    z = unit(np.cross(displacement[:, :3], displacement[:, 3:]))
    y = np.cross(z, x)
    return np.stack([np.sum(relative * axis, axis=1) for axis in (x, y, z)], axis=1)


def curve_key(paths, name, frame):
    if name == "Moon" and frame in ("heliocentric", "barycentric") and "Moon_solar" in paths:
        return "Moon_solar"
    return name + "_cycle" if name + "_cycle" in paths else name


def coordinates(paths, name, frame):
    key = curve_key(paths, name, frame)
    if key + "__" + frame in paths:
        return np.asarray(paths[key + "__" + frame], dtype=np.float64)
    points = np.asarray(paths[key], dtype=np.float64)
    times = np.asarray(paths.get(key + "_et", paths["et"]))
    if frame == "barycentric":
        return points
    if key + "_et" in paths and (times[0] < paths["et"][0] or times[-1] > paths["et"][-1]):
        raise ValueError("legacy trajectory cache lacks epoch-matched origins outside the calendar; prepare reference_paths v2")
    origins = {}
    for body in ("Sun", "Earth", "Moon"):
        values = np.asarray(paths[body])
        positions = np.column_stack([np.interp(times, paths["et"], values[:, axis]) for axis in range(3)])
        velocity = np.column_stack([np.interp(times, paths["et"], np.gradient(values[:, axis], paths["et"])) for axis in range(3)])
        origins[body] = np.column_stack((positions, velocity))
    return frame_coordinates(points, origins["Sun"], origins["Earth"], origins["Moon"], frame)


class TraveledPaths:
    """The path every body has actually traveled since day zero: reference states sampled from the origin epoch to the latest epoch shown, extended as time advances and refilled when the origin moves, so a body shows nothing at day zero and as many loops as the years it has been followed."""

    def __init__(self, names, cadence_s):
        if cadence_s <= 0:
            raise ValueError("traveled path cadence must be positive")
        self.history = BranchHistory(names)
        self.cadence = float(cadence_s)
        self.origin = None
        self.version = 0

    @property
    def branch(self):
        return f"traveled:{self.origin!r}"

    def reset(self, origin_et):
        """A new day zero discards every sampled path."""
        self.origin = float(origin_et)
        self.history = BranchHistory(self.history.names)
        self.version += 1

    def filled_to(self):
        rows = self.history.branches.get(self.branch)
        if rows is None or rows["count"] == 0:
            return None
        return float(rows["times"][rows["count"] - 1])

    def extend(self, states_fn, epoch, limit):
        """Sample the reference from the last filled epoch up to epoch at the cadence, at most limit samples per call so a long jump fills over several frames; returns how many were added."""
        if self.origin is None or epoch < self.origin:
            return 0
        last = self.filled_to()
        start = self.origin if last is None else last + self.cadence
        added = 0
        t = start
        # samples sit on the cadence grid from the origin; the drawing closes the open end at the body's current position
        while t <= epoch and added < limit:
            states, active = states_fn(t)
            self.history.add({"mode": "dynamics", "branch": self.branch, "et": t, "states": states, "active": active})
            added += 1
            t += self.cadence
        if added:
            self.version += 1
        return added

    def pending(self, epoch):
        """Samples still missing between the filled end and the epoch."""
        if self.origin is None or epoch < self.origin:
            return 0
        last = self.filled_to()
        start = self.origin if last is None else last + self.cadence
        return max(0, int((epoch - start) // self.cadence) + 1) if start <= epoch else 0

    def segments(self, name, frame, epoch):
        return self.history.segments(self.branch, name, frame, epoch)


def year_window(times, year_start_et, year_end_et):
    """Index range of a trajectory inside one calendar year, sharing a sample at each boundary so the drawn arc reaches the year's edges."""
    times = np.asarray(times)
    if np.any(np.diff(times) <= 0):
        raise ValueError("trajectory epochs must be unique and ordered")
    start = max(0, int(np.searchsorted(times, float(year_start_et), side="right")) - 1)
    stop = min(len(times), int(np.searchsorted(times, float(year_end_et), side="left")) + 1)
    return slice(start, stop)


def dated_ranges(times, epoch):
    """Index ranges of a dated trajectory before and after an epoch, sharing the boundary sample so the curve stays continuous."""
    times = np.asarray(times)
    if np.any(np.diff(times) <= 0):
        raise ValueError("trajectory epochs must be unique and ordered")
    split = int(np.searchsorted(times, float(epoch), side="right"))
    result = []
    if split > 1:
        result.append(("reference_past", slice(0, split)))
    if split < len(times):
        result.append(("reference_future", slice(max(0, split - 1), len(times))))
    return result


def dated_parts(times, points, epoch):
    times = np.asarray(times)
    points = np.asarray(points)
    if len(times) != len(points):
        raise ValueError("trajectory epochs must be paired with points")
    return [(style, points[part]) for style, part in dated_ranges(times, epoch)]


def path_importance(points, floor):
    """Douglas-Peucker importance of every vertex: the largest chord deviation at which it enters the simplified curve; endpoints are infinite."""
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or len(points) == 0 or not np.isfinite(points).all():
        raise ValueError("path importance needs a finite two-dimensional point array")
    if floor <= 0:
        raise ValueError("importance floor must be positive")
    importance = np.zeros(len(points))
    importance[0] = importance[-1] = np.inf
    if len(points) < 3:
        return importance
    pending = [(0, len(points) - 1)]
    while pending:
        start, end = pending.pop()
        if end - start < 2:
            continue
        delta = points[end] - points[start]
        length = float(delta @ delta)
        interior = points[start + 1 : end]
        offsets = interior - points[start]
        fraction = np.clip(offsets @ delta / length, 0.0, 1.0) if length else np.zeros(len(interior))
        distance = np.linalg.norm(offsets - fraction[:, None] * delta, axis=1)
        index = int(np.argmax(distance))
        if distance[index] < floor:
            continue
        middle = start + 1 + index
        importance[middle] = distance[index]
        pending.extend(((start, middle), (middle, end)))
    return importance


def pyramid_identity_for(source):
    """Disk cache identity of a path importance pyramid: the exact path archive bytes, the contract, and the floor policy."""
    from .common import cache_contract, knob, sha256

    payload = {"source_sha256": sha256(source), "contract": cache_contract("path_pyramid"), "floor_fraction": knob("OBS_ORBIT_PYRAMID_FLOOR_FRACTION", 1e-7)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest(), payload


def load_or_build_pyramid(directory, payload, paths, year, curve_keys, log=print):
    """Return (importance by (frame, year, name), source) from the cache directory, building and writing it when absent."""
    from .common import atomic_json, sha256, utc

    directory = Path(directory)
    archive = directory / "importance.npz"
    manifest = directory / "manifest.json"
    if archive.is_file() and manifest.is_file():
        record = json.loads(manifest.read_text())
        if record.get("identity") == payload and record.get("year") == int(year) and sha256(archive) == record.get("sha256"):
            data = np.load(archive)
            loaded = {}
            for name in data.files:
                frame, stored_year, body = name.split("|")
                loaded[(frame, int(stored_year), body)] = data[name]
            log(f"Path pyramid cache hit path={archive} curves={len(loaded)} age_s={time.time() - archive.stat().st_mtime:.0f}")
            return loaded, "cache hit"
    started = time.perf_counter()
    built = {}
    for frame, name in curve_keys:
        points = np.asarray(coordinates(paths, name, frame), dtype=np.float64)
        extent = float(np.max(np.linalg.norm(points - points.mean(axis=0), axis=1))) if len(points) else 0.0
        importance = path_importance(points, max(extent * payload["floor_fraction"], np.finfo(float).tiny))
        built[(frame, int(year), name)] = importance
        log(
            f"Path pyramid built frame={frame} body={name} points={len(points)} kept_at_1e-3={int(np.sum(importance >= extent * 1e-3))} elapsed_s={time.perf_counter() - started:.1f}"
        )
    directory.mkdir(parents=True, exist_ok=True)
    temporary = archive.with_name(archive.name + ".tmp.npz")
    np.savez(temporary, **{"|".join(map(str, key)): value for key, value in built.items()})
    temporary.replace(archive)
    atomic_json(
        manifest,
        {
            "schema": "observatory-path-pyramid-v1",
            "utc": utc(),
            "identity": payload,
            "year": int(year),
            "sha256": sha256(archive),
            "curves": len(built),
            "elapsed_s": time.perf_counter() - started,
        },
    )
    return built, "built"


def pyramid_preflight(manifest_path, years):
    """Refuse a film whose calendar years lack a prefetched pyramid; returns the verified rows so the receipt can cite them."""
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"path pyramid prefetch manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema") != "observatory-path-pyramid-prefetch-v1":
        raise ValueError(f"unexpected path pyramid prefetch schema: {manifest.get('schema')}")
    rows = {int(row["year"]): row for row in manifest.get("years", [])}
    verified = []
    for year in years:
        row = rows.get(int(year))
        if row is None:
            raise RuntimeError(f"film year {year} has no prefetched path pyramid in {manifest_path}")
        archive = Path(row["pyramid"])
        record_path = archive.with_name("manifest.json")
        if not archive.is_file() or not record_path.is_file():
            raise RuntimeError(f"path pyramid for {year} is missing on disk: {archive}")
        record = json.loads(record_path.read_text())
        if int(record.get("year", -1)) != int(year):
            raise RuntimeError(f"path pyramid at {archive} records year {record.get('year')}, not {year}")
        verified.append({"year": int(year), "pyramid": str(archive), "curves": record.get("curves"), "sha256": record.get("sha256")})
    return {"status": "ok", "manifest": str(manifest_path), "years": verified}


def level_indices(importance, tolerance, part=None):
    """Vertices whose importance reaches the tolerance (a scalar or a per-vertex profile), always keeping both ends of the requested range."""
    importance = np.asarray(importance)
    part = slice(0, len(importance)) if part is None else part
    start, stop, _ = part.indices(len(importance))
    tolerance = np.asarray(tolerance)
    keep = importance[start:stop] >= (tolerance[start:stop] if tolerance.ndim else tolerance)
    if stop - start:
        keep[0] = keep[-1] = True
    return np.flatnonzero(keep) + start


def distance_tolerance(distances, sample, count, pixel_scale, floor):
    """Per-vertex chord tolerance from camera distances at a sparse, increasing vertex sample: the stretch around each sampled vertex is bounded by the nearer of its neighbours, so a far sample never coarsens a near stretch."""
    distances = np.asarray(distances, dtype=np.float64)
    sample = np.asarray(sample, dtype=int)
    if count == 0:
        return np.zeros(0)
    if len(sample) != len(distances) or len(sample) == 0:
        raise ValueError("distance tolerance needs one distance per sampled vertex")
    per_sample = np.maximum(distances, floor) * pixel_scale
    nearer = per_sample.copy()
    if len(per_sample) > 1:
        nearer[:-1] = np.minimum(per_sample[:-1], per_sample[1:])
        nearer[1:] = np.minimum(nearer[1:], per_sample[:-1])
    edges = np.r_[0, (sample[1:] + sample[:-1]) // 2 + 1, count] if len(sample) > 1 else np.array([0, count])
    return np.repeat(nearer, np.diff(edges))


class BranchHistory:
    """Accepted snapshots per branch in contiguous, amortized-growth arrays with incremental per-curve frame coordinates, so drawing stays O(new rows) per frame."""

    def __init__(self, names):
        self.names = tuple(names)
        self.indices = {name: i for i, name in enumerate(names)}
        self.branches = {}
        self.version = 0

    def _rows(self, branch):
        rows = self.branches.get(branch)
        if rows is None:
            rows = self.branches[branch] = {
                "times": np.empty(0, dtype=np.float64),
                "count": 0,
                "states": np.empty((0, len(self.names), 6), dtype=np.float64),
                "active": np.empty((0, len(self.names)), dtype=bool),
                "curves": {},
            }
        return rows

    @staticmethod
    def _grow(array, minimum):
        if array.shape[0] >= minimum:
            return array
        grown = np.empty((max(minimum, 2 * array.shape[0], 256), *array.shape[1:]), dtype=array.dtype)
        grown[: array.shape[0]] = array
        return grown

    def add(self, snapshot):
        if snapshot.get("mode") == "reference":
            return False
        branch = str(snapshot.get("branch", ""))
        epoch = float(snapshot["et"])
        states = np.asarray(snapshot["states"], dtype=np.float64)
        active = np.asarray(snapshot["active"], dtype=bool)
        if (
            not branch
            or states.shape != (len(self.names), 6)
            or active.shape != (len(self.names),)
            or not np.isfinite(states[active]).all()
            or not np.isfinite(epoch)
        ):
            raise ValueError("active trajectory history requires a valid branch and finite physical snapshot")
        rows = self._rows(branch)
        count = rows["count"]
        index = int(np.searchsorted(rows["times"][:count], epoch, side="left"))
        if index < count and rows["times"][index] == epoch:
            if not np.array_equal(rows["states"][index], states) or not np.array_equal(rows["active"][index], active):
                raise ValueError("one simulation branch supplied contradictory states at the same epoch")
            return False
        rows["times"] = self._grow(rows["times"], count + 1)
        rows["states"] = self._grow(rows["states"], count + 1)
        rows["active"] = self._grow(rows["active"], count + 1)
        if index < count:
            # an out-of-order epoch shifts later rows; every cached curve is rebuilt from that row on
            rows["times"][index + 1 : count + 1] = rows["times"][index:count]
            rows["states"][index + 1 : count + 1] = rows["states"][index:count]
            rows["active"][index + 1 : count + 1] = rows["active"][index:count]
            for curve in rows["curves"].values():
                curve["count"] = min(curve["count"], index)
        rows["times"][index] = epoch
        rows["states"][index] = states
        rows["active"][index] = active
        rows["count"] = count + 1
        self.version += 1
        return True

    def _curve(self, rows, name, frame, count):
        """Frame coordinates and validity for the first count rows, extended from the cached prefix rather than recomputed."""
        curve = rows["curves"].get((name, frame))
        if curve is None:
            curve = rows["curves"][(name, frame)] = {"count": 0, "points": np.empty((0, 3), dtype=np.float64), "valid": np.empty(0, dtype=bool)}
        done = curve["count"]
        if count > done:
            states = rows["states"][done:count]
            active = rows["active"][done:count]
            index = self.indices[name]
            valid = active[:, index].copy()
            for central in ("Sun", "Earth", "Moon"):
                valid &= active[:, self.indices[central]]
            points = frame_coordinates(
                states[:, index, :3], states[:, self.indices["Sun"]], states[:, self.indices["Earth"]], states[:, self.indices["Moon"]], frame
            )
            curve["points"] = self._grow(curve["points"], count)
            curve["valid"] = self._grow(curve["valid"], count)
            curve["points"][done:count] = points
            curve["valid"][done:count] = valid
            curve["count"] = count
        return curve["points"][:count], curve["valid"][:count]

    def segments(self, branch, name, frame, epoch):
        if branch not in self.branches:
            return []
        rows = self.branches[branch]
        count = int(np.searchsorted(rows["times"][: rows["count"]], epoch, side="right"))
        if count < 2:
            return []
        points, valid = self._curve(rows, name, frame, count)
        edges = np.diff(np.r_[False, valid, False].astype(int))
        result = []
        for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=False):
            if end - start < 2:
                continue
            result.append(points[start:end])
        return result

    def state(self, branch):
        rows = self.branches.get(branch)
        count = rows["count"] if rows else 0
        return {
            "branch": branch,
            "observed_snapshots": count,
            "start_et": float(rows["times"][0]) if count else None,
            "end_et": float(rows["times"][count - 1]) if count else None,
            "qualification": "recorded accepted snapshots only; no uncomputed future, no transfer between branches",
        }


class EncounterHistory:
    def __init__(self, names):
        self.names = tuple(names)
        self.history = BranchHistory((*self.names, "VERITAS"))
        self.relative = {}
        self.targets = {}

    def add(self, snapshot, packet, target):
        if packet is None:
            return False
        # the recorded mission is not target-relative flight; its trail is the archived trajectory the design paths already draw
        if packet.get("state_kind") == "recorded":
            return False
        if packet["et"] != snapshot["et"] or packet["environment_branch"] != snapshot["branch"]:
            raise ValueError("inspector trajectory requires one synchronized accepted world epoch and branch")
        branch = packet["branch"]
        if target not in self.names or branch in self.targets and self.targets[branch] != target:
            raise ValueError("inspector trajectory target changed within one branch")
        relative = np.asarray(packet["relative_com_state"][:3], dtype=np.float64) - np.asarray(packet["body_to_inertial"]) @ np.asarray(
            packet["center_of_mass_body_m"]
        )
        if not np.isfinite(relative).all():
            raise ValueError("inspector target-relative trajectory must be finite")
        rows = self.relative.setdefault(branch, {"times": np.empty(0, dtype=np.float64), "points": np.empty((0, 3), dtype=np.float64), "count": 0})
        epoch = float(packet["et"])
        index = int(np.searchsorted(rows["times"][: rows["count"]], epoch, side="left"))
        if index < rows["count"] and rows["times"][index] == epoch and not np.array_equal(rows["points"][index], relative):
            raise ValueError("inspector branch supplied contradictory target-relative positions")
        combined = {
            **snapshot,
            "mode": "dynamics",
            "branch": branch,
            "states": np.vstack((snapshot["states"], packet["body_state"])),
            "active": np.r_[snapshot["active"], True],
        }
        changed = self.history.add(combined)
        self.targets[branch] = target
        if not (index < rows["count"] and rows["times"][index] == epoch):
            count = rows["count"]
            rows["times"] = BranchHistory._grow(rows["times"], count + 1)
            rows["points"] = BranchHistory._grow(rows["points"], count + 1)
            if index < count:
                rows["times"][index + 1 : count + 1] = rows["times"][index:count]
                rows["points"][index + 1 : count + 1] = rows["points"][index:count]
            rows["times"][index] = epoch
            rows["points"][index] = relative
            rows["count"] = count + 1
        return changed

    def forget(self, branch):
        """Drop one inspector branch's trail. The branch identity names the solver and its environment, not the initial state, so a new initialization of the same encounter at the same epoch from another state reuses it and starts a new trail."""
        self.relative.pop(branch, None)
        self.targets.pop(branch, None)
        if self.history.branches.pop(branch, None) is not None:
            self.history.version += 1

    def segments(self, branch, frame, epoch):
        return self.history.segments(branch, "VERITAS", frame, epoch)

    def local_points(self, branch, epoch):
        if branch not in self.relative:
            return np.empty((0, 3), dtype=np.float64)
        rows = self.relative[branch]
        count = int(np.searchsorted(rows["times"][: rows["count"]], epoch, side="right"))
        return rows["points"][:count].copy()

    def state(self, branch):
        return {
            **self.history.state(branch),
            "target": self.targets.get(branch),
            "local_frame": "target origin with ECLIPJ2000 axes; measured controlled inspection motion, not a gravitational orbit",
        }


def pixel_style(chain, canvas, style, dash_px, gap_px):
    """Cut a screen-space chain into pixel-length dashes for the dashed styles; every dash is a two-point part, computed for the whole chain at once."""
    chain = np.asarray(chain, dtype=np.float64)
    if style not in ("reference_future", "design"):
        return [chain]
    if dash_px <= 0 or gap_px <= 0:
        raise ValueError("annotation dash and gap lengths must be positive")
    if len(chain) < 2:
        return []
    points = chain * np.asarray(canvas) / 2
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    keep = lengths > 0
    if not keep.any():
        return []
    starts = np.r_[0.0, np.cumsum(lengths)][:-1]
    period = dash_px + gap_px
    # every dash cycle that overlaps a polyline edge, as (edge index, cycle index) pairs
    first = np.floor(starts / period).astype(int)
    last = np.floor((starts + lengths) / period).astype(int)
    counts = np.where(keep, last - first + 1, 0)
    edge = np.repeat(np.arange(len(lengths)), counts)
    cycle = first[edge] + (np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts))
    on = np.maximum(starts[edge], cycle * period)
    off = np.minimum(starts[edge] + lengths[edge], cycle * period + dash_px)
    valid = off > on
    edge, on, off = edge[valid], on[valid], off[valid]
    if not len(edge):
        return []
    a = chain[edge]
    direction = chain[edge + 1] - a
    fraction_on = ((on - starts[edge]) / lengths[edge])[:, None]
    fraction_off = ((off - starts[edge]) / lengths[edge])[:, None]
    dashes = np.stack((a + direction * fraction_on, a + direction * fraction_off), axis=1)
    return list(dashes)


def simplify_chain(chain, canvas, error_px):
    chain = np.asarray(chain, dtype=np.float64)
    if error_px <= 0:
        raise ValueError("annotation screen-space error must be positive")
    if len(chain) < 3:
        return chain
    points = chain * np.asarray(canvas) / 2
    keep = {0, len(points) - 1}
    pending = [(0, len(points) - 1)]
    while pending:
        start, end = pending.pop()
        if end - start < 2:
            continue
        delta = points[end] - points[start]
        length = float(delta @ delta)
        interior = points[start + 1 : end]
        fraction = np.clip((interior - points[start]) @ delta / length, 0, 1) if length else np.zeros(len(interior))
        distance = np.linalg.norm(interior - points[start] - fraction[:, None] * delta, axis=1)
        index = int(np.argmax(distance))
        if distance[index] > error_px:
            middle = start + 1 + index
            keep.add(middle)
            pending.extend(((start, middle), (middle, end)))
    return chain[sorted(keep)]


def pack_segments(parts):
    """One vertex list for several polylines: consecutive parts are bridged by two transparent vertices so a single curve draws them all."""
    parts = [np.asarray(part, dtype=np.float64) for part in parts]
    parts = [part for part in parts if len(part) >= 2]
    if not parts:
        return np.empty((0, 2), dtype=np.float64), []
    if len(parts) > 1 and all(len(part) == 2 for part in parts):
        # the dashed case: n two-point dashes become n dashes plus n-1 transparent bridges in one vectorized layout
        dashes = np.stack(parts)
        bridges = np.stack((dashes[:-1, 1], dashes[1:, 0]), axis=1)
        vertices = np.empty((len(dashes) * 4 - 2, 2), dtype=np.float64)
        vertices[0::4] = dashes[:, 0]
        vertices[1::4] = dashes[:, 1]
        vertices[2::4] = bridges[:, 0]
        vertices[3::4] = bridges[:, 1]
        opacity = np.ones(len(vertices))
        opacity[2::4] = 0.0
        opacity[3::4] = 0.0
        return vertices, opacity.tolist()
    pieces = []
    opacity = []
    for index, part in enumerate(parts):
        if index:
            pieces.append(np.stack((parts[index - 1][-1], part[0])))
            opacity.append(np.zeros(2))
        pieces.append(part)
        opacity.append(np.ones(len(part)))
    return np.concatenate(pieces).reshape(-1, 2), np.concatenate(opacity).tolist()
