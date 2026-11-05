"""Prepare a body-fixed navigation route over retained terrain and ocean sources."""

import hashlib
import json
import sys
import time
import traceback
from concurrent.futures import CancelledError
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .common import atomic_json, cache_contract, knob, sha256
from .frames import look_rotation, unit
from .terrain import geodetic_xyz
from .terrain_planner import TerrainPlanner
from .terrain_tiles import children, roots


class SurfaceRoute:
    def __init__(self, factory, body, longitude, latitude, heading, span, altitude):
        self.factory = factory
        self.body = body
        self.model = factory.models[body]
        values = np.asarray([longitude, latitude, heading, span, altitude], dtype=float)
        if not np.isfinite(values).all() or abs(latitude) > 90 or not 0 < span <= 360 or altitude <= 0:
            raise ValueError("surface route requires finite coordinates, a positive angular span and positive terrain clearance")
        self.parameters = {
            "body": body,
            "longitude_deg": float(longitude),
            "latitude_deg": float(latitude),
            "heading_deg": float(heading),
            "span_deg": float(span),
            "altitude_above_source_m": float(altitude),
            "look_ahead_altitudes": knob("OBS_FLYOVER_LOOK_AHEAD_ALTITUDES", 0.75),
        }
        lon, lat, bearing = np.radians([longitude, latitude, heading])
        self.normal = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
        east = np.array([-np.sin(lon), np.cos(lon), 0.0])
        north = np.cross(self.normal, east)
        self.tangent = north * np.cos(bearing) + east * np.sin(bearing)
        self.altitude = float(altitude)
        self.span = np.radians(span)
        self.look_ahead = self.altitude / self.model.a * self.parameters["look_ahead_altitudes"]
        if self.look_ahead <= 0:
            raise ValueError("surface route look-ahead must be positive")

    def location(self, fraction, offset=0.0):
        angle = self.span * float(fraction) + offset
        normal = unit(self.normal * np.cos(angle) + self.tangent * np.sin(angle))
        return float(np.degrees(np.arctan2(normal[1], normal[0]))), float(np.degrees(np.arctan2(normal[2], np.hypot(normal[0], normal[1])))), normal

    def surface(self, longitude, latitude):
        point = self.model.coordinates(longitude, latitude)
        if self.body == "Earth" and self.factory.classify(longitude, latitude) == 0:
            point = geodetic_xyz(longitude, latitude, self.model.geoid.sample(longitude, latitude), self.model.a, self.model.inverse_flattening)
        return point

    def pose(self, fraction):
        lon, lat, normal = self.location(fraction)
        target_lon, target_lat, _ = self.location(fraction, self.look_ahead)
        surface = self.surface(lon, lat)
        eye = surface + normal * self.altitude
        target = self.surface(target_lon, target_lat)
        return {
            "eye": eye,
            "target": target,
            "up": normal,
            "rotation": look_rotation(eye, target, normal),
            "longitude_deg": lon,
            "latitude_deg": lat,
            "clearance_m": float(np.dot(eye - surface, normal)),
        }


def finest_cover(requested):
    requested = set(requested)
    result = set()

    def visit(key, inherited=False):
        level, x, y = key
        descendants = {
            child for child in requested if child[0] >= level and child[1] // 2 ** (child[0] - level) == x and child[2] // 2 ** (child[0] - level) == y
        }
        present = inherited or key in requested
        if not present and not descendants:
            return
        if not descendants - {key}:
            result.add(key)
            return
        for child in children(key):
            visit(child, present)

    for key in roots():
        visit(key)
    return result


def prepare_route(route, focal_pixels, tangents, progress_path, cancel=None):
    """Retain the actual preparation outcome without treating progress as an error."""
    started = time.perf_counter()
    try:
        return _prepare_route(route, focal_pixels, tangents, progress_path, cancel)
    except CancelledError as exc:
        try:
            atomic_json(progress_path, {"phase": "cancelled", "body": route.body, "reason": str(exc), "elapsed_s": time.perf_counter() - started})
        except Exception as receipt_error:
            print(
                f"Surface route cancellation receipt failed body={route.body} error={type(receipt_error).__name__}: {receipt_error} progress={progress_path}",
                file=sys.stderr,
                flush=True,
            )
        print(f"Surface route cancelled body={route.body} reason={exc} elapsed_s={time.perf_counter() - started} progress={progress_path}", flush=True)
        raise
    except Exception as exc:
        try:
            atomic_json(
                progress_path,
                {
                    "phase": "failed",
                    "body": route.body,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                    "elapsed_s": time.perf_counter() - started,
                },
            )
        except Exception as receipt_error:
            print(
                f"Surface route failure receipt failed body={route.body} error={type(receipt_error).__name__}: {receipt_error} progress={progress_path}",
                file=sys.stderr,
                flush=True,
            )
        print(
            f"Surface route failed body={route.body} error={type(exc).__name__}: {exc} elapsed_s={time.perf_counter() - started} progress={progress_path}",
            file=sys.stderr,
            flush=True,
        )
        raise


def _prepare_route(route, focal_pixels, tangents, progress_path, cancel=None):
    started = time.perf_counter()
    fraction = knob("OBS_FLYOVER_PREFETCH_FOOTPRINT_FRACTION", 0.25)
    if not 0 < fraction < 1:
        raise ValueError("prefetch spacing must be a positive fraction of the projected footprint")
    step = 2 * route.altitude * min(tangents) * fraction / route.model.a
    samples = max(2, int(np.ceil(route.span / step)) + 1)
    margin = min(tangents) * fraction
    if margin >= 1:
        raise ValueError("route prefetch spacing exceeds the camera altitude")
    guarded_tangents = tuple(value + margin for value in tangents)
    guarded_focal = focal_pixels / (1 - margin)
    identity = {
        "route": route.parameters,
        "terrain_key": route.factory.key,
        "focal_pixels": float(focal_pixels),
        "tangents": list(map(float, tangents)),
        "prefetch_focal_pixels": float(guarded_focal),
        "prefetch_tangents": list(map(float, guarded_tangents)),
        "prefetch_samples": samples,
        "screen_error_px": knob("OBS_TERRAIN_SCREEN_ERROR_PX", 2.0),
        "contract": cache_contract("terrain_routes"),
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    directory = route.factory.root / "outputs/terrain/routes" / key
    manifest_path = directory / "manifest.json"
    cached = None
    if manifest_path.exists():
        cached = json.loads(manifest_path.read_text())
        print(f"Surface route cache hit path={manifest_path} age_s={time.time() - manifest_path.stat().st_mtime}", flush=True)
        desired = {tuple(tile) for tile in cached["desired"]}
        planned = cached["sample_plans"]
    else:
        print(f"Surface route prepare body={route.body} samples={samples} source={route.factory.directory} output={directory}", flush=True)
        planner = TerrainPlanner(route.factory)
        wanted = set(roots())
        planned = []
        for index, value in enumerate(tqdm(np.linspace(0.0, 1.0, samples), desc=f"{route.body} route viewpoints", file=sys.stdout)):
            if cancel and cancel.is_set():
                raise CancelledError("surface route preparation cancelled")
            pose = route.pose(value)
            selection = planner.select({route.body: (pose["eye"], pose["rotation"])}, guarded_focal, guarded_tangents)
            wanted.update(tile for body, tile in selection["desired"])
            nominal = planner.select({route.body: (pose["eye"], pose["rotation"])}, focal_pixels, tangents)
            wanted.update(tile for body, tile in nominal["desired"])
            planned.append(
                {
                    "fraction": float(value),
                    "longitude_deg": pose["longitude_deg"],
                    "latitude_deg": pose["latitude_deg"],
                    "maximum_bound_px": selection["maximum_bound_px"],
                    "source_resolution_limited": selection["source_resolution_limited"],
                    "desired": [list(tile) for body, tile in sorted(selection["desired"])],
                }
            )
            atomic_json(progress_path, {"phase": "selecting terrain", "completed": index + 1, "total": samples, "elapsed_s": time.perf_counter() - started})
        desired = finest_cover(wanted)
    needed = set(desired)
    for level, x, y in desired:
        for parent in range(level):
            needed.add((parent, x // 2 ** (level - parent), y // 2 ** (level - parent)))
    tiles = []
    for index, tile in enumerate(tqdm(sorted(needed), desc=f"{route.body} route tiles", file=sys.stdout)):
        if cancel and cancel.is_set():
            raise CancelledError("surface route preparation cancelled")
        built = route.factory.build(route.body, tile)
        path = Path(built["directory"]) / "manifest.json"
        tiles.append({"tile": list(tile), "path": str(path), "sha256": sha256(path)})
        atomic_json(progress_path, {"phase": "preparing terrain", "completed": index + 1, "total": len(needed), "elapsed_s": time.perf_counter() - started})
    result = {
        "identity": identity,
        "directory": str(directory),
        "desired": [list(tile) for tile in sorted(desired)],
        "tiles": tiles,
        "sample_plans": planned,
        "navigation": "body-fixed geodetic-normal great-circle camera route; camera motion never enters spacecraft dynamics",
        "elapsed_s": time.perf_counter() - started,
    }
    if cached is None:
        atomic_json(manifest_path, result)
    atomic_json(
        progress_path,
        {
            "phase": "terrain prepared",
            "completed": len(needed),
            "total": len(needed),
            "elapsed_s": time.perf_counter() - started,
            "manifest": str(manifest_path),
        },
    )
    print(f"Surface route prepared body={route.body} tiles={len(needed)} elapsed_s={result['elapsed_s']} manifest={manifest_path}", flush=True)
    return result
