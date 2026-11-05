"""Decide, build and verify the terrain tiles a film script will ask for, so nothing is built live on screen."""

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .common import atomic_json, knob, sha256, utc
from .film import load_script
from .frames import look_rotation, unit

# presets whose camera stands off the body center at a knob multiple of the body radius; far presets need only root tiles
STANDOFF_PRESETS = {
    "body": ("OBS_BODY_CAMERA_RADII", 3.5),
    "north_pole": ("OBS_BODY_CAMERA_RADII", 3.5),
    "south_pole": ("OBS_BODY_CAMERA_RADII", 3.5),
    "terminator": ("OBS_BODY_CAMERA_RADII", 3.5),
    "limb": ("OBS_LIMB_CAMERA_RADII", 1.35),
}
SCHEMA = "observatory-film-terrain-prefetch-v1"


def sphere_directions(count):
    """Evenly spread unit vectors over the sphere so every camera azimuth and elevation of a dwell orbit is covered."""
    if count < 1:
        raise ValueError("sphere sample count must be positive")
    index = np.arange(count) + 0.5
    phi = np.arccos(1 - 2 * index / count)
    theta = np.pi * (1 + 5**0.5) * index
    return np.column_stack((np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)))


def chapter_views(script, bodies):
    """Every (chapter, body, preset) a script asks for on a terrain body, following focus changes across chapters."""
    views = []
    focus = None
    for chapter in script["chapters"]:
        for action, params in chapter.get("actions", []):
            if action == "focus":
                focus = params.get("target")
                preset = params.get("preset", "body")
            elif action == "preset":
                preset = params.get("preset")
            else:
                continue
            if focus in bodies:
                views.append({"chapter": chapter["id"], "body": focus, "preset": preset, "params": params})
    return views


def camera_optics(root):
    camera = json.loads((Path(root) / "outputs/camera.json").read_text())
    if sha256(Path(root) / "outputs/solar_system_observatory.usdc") != camera["stage_sha256"]:
        raise ValueError("camera calibration belongs to a different stage")
    focal = camera["focal_length"]
    horizontal = camera["horizontal_aperture"]
    vertical = camera["vertical_aperture"]
    return {
        "focal_pixels": knob("OBS_RENDER_WIDTH", 2560) * focal / horizontal,
        "tangents": (horizontal / (2 * focal), vertical / (2 * focal)),
        "camera": camera,
    }


def requested_tiles(factory, planner, script, optics, samples=None):
    """Union of the tiles the planner would request from every sampled camera pose of every standoff chapter, plus the roots."""
    from .terrain_tiles import roots

    samples = knob("OBS_FILM_TERRAIN_SPHERE_SAMPLES", 96) if samples is None else samples
    directions = sphere_directions(samples)
    requests = {body: set(roots()) for body in factory.models}
    views = chapter_views(script, set(factory.models))
    surface = []
    detail = []
    for view in views:
        body, preset = view["body"], view["preset"]
        if preset == "surface":
            surface.append(view)
            continue
        if preset not in STANDOFF_PRESETS:
            continue
        name, default = STANDOFF_PRESETS[preset]
        model = factory.models[body]
        radius = max(model.a, model.a * (1 - (1 / model.inverse_flattening if model.inverse_flattening else 0.0)))
        distance = radius * knob(name, default)
        target_offset = np.array([0.0, 0.0, radius * knob("OBS_LIMB_TARGET_RADII", 0.75)]) if preset == "limb" else np.zeros(3)
        before = sum(len(v) for v in requests.values())
        for direction in directions:
            eye = direction * distance
            rotation = look_rotation(eye, target_offset, unit([0.0, 0.0, 1.0]))
            selection = planner.select({body: (eye, rotation)}, optics["focal_pixels"], optics["tangents"])
            requests[body].update(key for owner, key in selection["desired"] if owner == body)
            requests[body].update(key for owner, key in selection["requests"] if owner == body)
        detail.append({**view, "distance_m": float(distance), "samples": int(samples), "tiles_added": sum(len(v) for v in requests.values()) - before})
    return {"requests": {body: [list(key) for key in sorted(keys)] for body, keys in requests.items()}, "standoff_views": detail, "surface_views": surface}


def tile_manifest_path(cache_directory, body, key):
    return Path(cache_directory) / body / ("_".join(map(str, key))) / "manifest.json"


def cache_status(cache_directory, requests):
    """Which requested tiles already have a manifest in the given cache directory."""
    rows = []
    for body, keys in requests.items():
        for key in keys:
            path = tile_manifest_path(cache_directory, body, tuple(key))
            rows.append({"body": body, "tile": list(key), "cached": path.is_file(), "manifest": str(path)})
    return rows


_worker_factory = None


def _worker_init(root):
    global _worker_factory
    from .terrain_tiles import TileFactory

    _worker_factory = TileFactory(root)


def _worker_build(body, key):
    started = time.perf_counter()
    manifest = _worker_factory.build(body, tuple(key))
    return {
        "body": body,
        "tile": list(key),
        "elapsed_s": time.perf_counter() - started,
        "manifest_path": str(tile_manifest_path(_worker_factory.directory, body, tuple(key))),
    }


def prefetch(root, script_name, workers=None, samples=None, output=None):
    """Build every tile a film will request with a process per worker, each holding its own raster handles, and write a manifest."""
    from .terrain_planner import TerrainPlanner
    from .terrain_tiles import TileFactory

    root = Path(root)
    workers = knob("OBS_TERRAIN_WORKERS", 1) if workers is None else int(workers)
    if workers < 1:
        raise ValueError("terrain workers must be positive")
    loaded = load_script(script_name)
    script = loaded["script"]
    optics = camera_optics(root)
    started = time.perf_counter()
    factory = TileFactory(root)
    try:
        planner = TerrainPlanner(factory)
        plan = requested_tiles(factory, planner, script, optics, samples)
        cache_directory = factory.directory
        cache_key = factory.key
        identity = json.loads((cache_directory / "manifest.json").read_text())["identity"]
    finally:
        factory.close()
    before = cache_status(cache_directory, plan["requests"])
    pending = [(row["body"], row["tile"]) for row in before if not row["cached"]]
    total = len(before)
    print(
        f"Film terrain prefetch script={loaded['path']} cache_key={cache_key[:12]} tiles={total} cached={total - len(pending)} pending={len(pending)} workers={workers} samples={plan['standoff_views'][0]['samples'] if plan['standoff_views'] else 0}",
        flush=True,
    )
    built = []
    if pending:
        with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init, initargs=(str(root),)) as pool:
            for index, row in enumerate(pool.map(_worker_build, [b for b, _ in pending], [k for _, k in pending]), start=1):
                built.append(row)
                if index % knob("OBS_FILM_TERRAIN_REPORT_EVERY", 10) == 0 or index == len(pending):
                    elapsed = time.perf_counter() - started
                    print(
                        f"Film terrain prefetch progress built={index}/{len(pending)} elapsed_s={elapsed:.1f} rate_tiles_per_s={index / elapsed:.3f} last={row['body']}:{row['tile']} last_s={row['elapsed_s']:.2f}",
                        flush=True,
                    )
    after = cache_status(cache_directory, plan["requests"])
    missing = [row for row in after if not row["cached"]]
    output = Path(output) if output else root / "outputs/terrain/film_prefetch" / Path(loaded["path"]).stem / utc().replace(":", "").replace("-", "")[:15]
    manifest = {
        "schema": SCHEMA,
        "utc": utc(),
        "script": {"path": loaded["path"], "sha256": sha256(loaded["path"]), "title": script.get("title")},
        "cache_key": cache_key,
        "cache_directory": str(cache_directory),
        "identity": identity,
        "optics": {"focal_pixels": optics["focal_pixels"], "tangents": list(optics["tangents"])},
        "standoff_views": plan["standoff_views"],
        "surface_views": plan["surface_views"],
        "requests": plan["requests"],
        "tiles_total": total,
        "tiles_cached_before": total - len(pending),
        "tiles_built": len(built),
        "built": built,
        "workers": workers,
        "elapsed_s": time.perf_counter() - started,
        "build_wall_s": sum(row["elapsed_s"] for row in built),
        "missing_after": missing,
        "status": "complete" if not missing else "incomplete",
        "job_id": os.environ.get("SLURM_JOB_ID"),
    }
    atomic_json(output / "manifest.json", manifest)
    print(
        f"Film terrain prefetch finished status={manifest['status']} built={len(built)} elapsed_s={manifest['elapsed_s']:.1f} manifest={output / 'manifest.json'}",
        flush=True,
    )
    if missing:
        raise RuntimeError(f"film terrain prefetch left {len(missing)} tile(s) uncached; first {missing[0]}")
    return output / "manifest.json"


def preflight(manifest_path, live_cache_key, live_cache_directory=None, script_path=None):
    """Refuse a recording unless the prefetch manifest matches the live cache key, was built from the script about to run, and every requested tile is still cached."""
    manifest = json.loads(Path(manifest_path).read_text())
    if manifest.get("schema") != SCHEMA:
        raise ValueError(f"unexpected prefetch manifest schema {manifest.get('schema')}")
    if script_path is not None and manifest.get("script", {}).get("sha256") != sha256(script_path):
        raise RuntimeError(
            f"film terrain prefetch was built from script {str(manifest.get('script', {}).get('sha256'))[:12]} but {script_path} now hashes {sha256(script_path)[:12]}; rebuild the prefetch"
        )
    if manifest["cache_key"] != live_cache_key:
        raise RuntimeError(
            f"film terrain prefetch was built for cache {manifest['cache_key'][:12]} but the live session uses {str(live_cache_key)[:12]}; rebuild the prefetch"
        )
    directory = Path(live_cache_directory) if live_cache_directory else Path(manifest["cache_directory"])
    rows = cache_status(directory, manifest["requests"])
    missing = [row for row in rows if not row["cached"]]
    result = {
        "tiles": len(rows),
        "missing": missing,
        "cache_key": live_cache_key,
        "manifest": str(manifest_path),
        "script": manifest.get("script"),
        "status": "ready" if not missing else "missing tiles",
    }
    if missing:
        raise RuntimeError(f"film terrain preflight found {len(missing)} uncached tile(s); first {missing[0]}")
    return result
