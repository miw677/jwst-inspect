"""Label geometry correspondence: pixels the renderer tags with one prim are back-projected through depth and the pinhole calibration, and their extent must fit inside that prim's own bound; a renderer whose instance ids drifted from its id map fails this even when every label count still agrees."""

import json
import os
from pathlib import Path

import numpy as np

from .common import knob

RENDERER_LABELS = ("BACKGROUND", "UNLABELLED")
# camera-frame directions an instance's width is measured along: axes, face and body diagonals; the widest is a lower bound of the instance's diameter
DIRECTIONS = np.asarray(
    [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, -1, 0], [1, 0, 1], [1, 0, -1], [0, 1, 1], [0, 1, -1], [1, 1, 1], [1, 1, -1], [1, -1, 1], [-1, 1, 1]],
    dtype=np.float32,
)
DIRECTIONS /= np.linalg.norm(DIRECTIONS, axis=1, keepdims=True)


def _backend(backend):
    if backend == "numpy-test":
        return np
    if backend != "cuda":
        raise ValueError(f"unknown label geometry backend: {backend}")
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("GPU label geometry requires a Slurm allocation; numpy-test is an explicit test oracle only")
    import cupy as cp

    return cp


def instance_widths(instance, id_to_path, depth, aperture, focal_length, *, minimum_pixels, quantile, backend="cuda"):
    """Metric width of every labelled instance with at least minimum_pixels pixels: its back-projected points' quantile span along each direction, widest kept."""
    xp = _backend(backend)
    height, width = np.asarray(instance).shape[:2]
    if np.asarray(depth).shape[:2] != (height, width):
        raise ValueError("depth and instance buffers differ in resolution")
    horizontal, vertical = float(aperture[0]), float(aperture[1])
    if not (horizontal > 0 and vertical > 0 and focal_length > 0):
        raise ValueError(f"label geometry needs positive aperture and focal length, found {aperture} and {focal_length}")
    x = (xp.arange(width, dtype=xp.float32) + 0.5 - width / 2) * (horizontal / (width * focal_length))
    y = -(xp.arange(height, dtype=xp.float32) + 0.5 - height / 2) * (vertical / (height * focal_length))
    ids = xp.asarray(instance).reshape(-1)
    distance = xp.asarray(depth, dtype=xp.float32).reshape(-1)
    order = xp.argsort(ids)
    sorted_ids = ids[order]
    unique, starts, counts = xp.unique(sorted_ids, return_index=True, return_counts=True)
    directions = xp.asarray(DIRECTIONS)
    rows = []
    for identifier, start, count in zip(unique.tolist(), starts.tolist(), counts.tolist(), strict=True):
        path = id_to_path.get(int(identifier))
        if count < minimum_pixels or path is None or path in RENDERER_LABELS:
            continue
        pixels = order[start:start + count]
        rays = xp.stack((x[pixels % width], y[pixels // width], -xp.ones(count, dtype=xp.float32)), axis=1)
        rays /= xp.linalg.norm(rays, axis=1, keepdims=True)
        span = distance[pixels]
        projected = (rays * span[:, None]) @ directions.T
        low, high = xp.quantile(projected, xp.asarray([quantile, 1.0 - quantile], dtype=xp.float32), axis=0)
        median = float(xp.median(span))
        rows.append({
            "id": int(identifier),
            "path": path,
            "pixels": int(count),
            "width_m": float((high - low).max()),
            "depth_median_m": median,
            "pixel_m": median * horizontal / (width * focal_length),
        })
    return rows


def prim_diameters(stage, paths):
    """World-space bounding-box diagonal in metres of each path's nearest boundable prim (a GeomSubset reads its mesh); None when the path has no bound on this stage."""
    from pxr import Gf, Usd, UsdGeom

    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    meters = UsdGeom.GetStageMetersPerUnit(stage)
    result = {}
    for path in paths:
        prim = stage.GetPrimAtPath(path)
        while prim and prim.IsValid() and not prim.IsPseudoRoot() and not prim.IsA(UsdGeom.Boundable):
            prim = prim.GetParent()
        if not prim or not prim.IsValid() or prim.IsPseudoRoot():
            result[path] = None
            continue
        box = cache.ComputeWorldBound(prim)
        extent = box.GetRange()
        if extent.IsEmpty():
            result[path] = None
            continue
        matrix = box.GetMatrix()
        scales = [Gf.Vec3d(matrix[row][0], matrix[row][1], matrix[row][2]).GetLength() for row in range(3)]
        size = extent.GetSize()
        result[path] = {"bound_prim": str(prim.GetPath()), "diameter_m": float(np.sqrt(sum((size[axis] * scales[axis]) ** 2 for axis in range(3))) * meters)}
    return result


def sizes_table(stage):
    """Diameter of every boundable prim on a stage, for checks run where the stage cannot be opened."""
    from pxr import UsdGeom

    paths = [str(prim.GetPath()) for prim in stage.Traverse() if prim.IsA(UsdGeom.Boundable)]
    return {path: row for path, row in prim_diameters(stage, paths).items() if row is not None}


def table_sizes(table):
    """A size lookup over a sizes table: a path reads its nearest tabulated ancestor, as a GeomSubset reads its mesh."""

    def lookup(paths):
        result = {}
        for path in paths:
            probe = path
            while probe and probe not in table:
                probe = probe.rpartition("/")[0]
            result[path] = table.get(probe) if probe else None
        return result

    return lookup


def judge(widths, diameters, *, relative_tolerance, margin_pixels):
    """Pass when every sized instance fits its prim's diagonal with the relative tolerance plus a margin of pixel footprints at its depth."""
    violations, unsized, checked, worst = [], [], 0, None
    for row in widths:
        bound = diameters.get(row["path"])
        if bound is None:
            unsized.append({"path": row["path"], "pixels": row["pixels"]})
            continue
        checked += 1
        allowed = bound["diameter_m"] * (1.0 + relative_tolerance) + margin_pixels * row["pixel_m"]
        entry = {**row, "diameter_m": bound["diameter_m"], "bound_prim": bound["bound_prim"], "allowed_m": allowed, "ratio": row["width_m"] / allowed}
        if worst is None or entry["ratio"] > worst["ratio"]:
            worst = entry
        if entry["ratio"] > 1.0:
            violations.append(entry)
    return {
        "status": "failed" if violations or not checked else "passed",
        "checked_instances": checked,
        "violations": sorted(violations, key=lambda item: -item["pixels"]),
        "unsized": unsized,
        "worst": worst,
        "relative_tolerance": relative_tolerance,
        "margin_pixels": margin_pixels,
    }


def knobs():
    """The documented defaults, read at the call site so a reviewer can move each without editing source."""
    values = {
        "minimum_pixels": int(knob("OBS_LABEL_GEOMETRY_MIN_PIXELS", 64)),
        "quantile": float(knob("OBS_LABEL_GEOMETRY_QUANTILE", 0.005)),
        "relative_tolerance": float(knob("OBS_LABEL_GEOMETRY_REL_TOL", 0.25)),
        "margin_pixels": float(knob("OBS_LABEL_GEOMETRY_MARGIN_PX", 4.0)),
    }
    if values["minimum_pixels"] < 1 or not 0 <= values["quantile"] < 0.5 or values["relative_tolerance"] < 0 or values["margin_pixels"] < 0:
        raise ValueError(f"label geometry knobs out of range: {values}")
    return values


def check(instance, id_to_path, depth, aperture, focal_length, sizes, *, backend="cuda"):
    """Label geometry correspondence of one frame; sizes maps prim paths to their diameters on the scene the frame was rendered from."""
    settings = knobs()
    widths = instance_widths(instance, id_to_path, depth, aperture, focal_length, minimum_pixels=settings["minimum_pixels"], quantile=settings["quantile"], backend=backend)
    result = judge(widths, sizes([row["path"] for row in widths]), relative_tolerance=settings["relative_tolerance"], margin_pixels=settings["margin_pixels"])
    return {**result, "backend": backend, "minimum_pixels": settings["minimum_pixels"], "quantile": settings["quantile"],
            "rule": "an instance's back-projected pixel span along thirteen camera-frame directions must not exceed its prim's world bounding-box diagonal"}


def validate_payload_label_geometry(payload, stage, *, backend="cuda"):
    """Reject a synchronized payload whose instance ids no longer name the prims they were rendered from."""
    annotators = payload["annotators"]
    instance = next(iter(annotators["instance_segmentation"].values()))
    depth = next(iter(annotators["distance_to_camera"].values()))["data"]
    params = next(iter(annotators["CameraParams"].values()))
    id_to_path = {int(key): value for key, value in instance["idToLabels"].items()}

    def sizes(paths):
        return prim_diameters(stage, paths)

    result = check(instance["data"], id_to_path, depth, np.asarray(params["cameraAperture"]).reshape(-1), float(params["cameraFocalLength"]), sizes, backend=backend)
    if result["status"] != "passed":
        worst = (result["violations"] or [result["worst"] or {}])[0]
        raise ValueError(
            "renderer instance labels disagree with scene geometry: "
            f"{worst.get('path')} spans {worst.get('width_m', float('nan')):.2f} m of pixels against its {worst.get('diameter_m', float('nan')):.2f} m bound "
            f"({len(result['violations'])} of {result['checked_instances']} instances); relaunch the session before capturing"
        )
    return result


def capture_label_geometry(capture_directory, sizes, *, backend="cuda"):
    """Label geometry of one retained capture, read from its Replicator arrays."""
    directory = Path(capture_directory)
    annotators = json.loads((directory / "replicator.json").read_text())["annotators"]

    def array(entry):
        return np.load(directory / entry["array_file"], allow_pickle=False)

    instance = next(iter(annotators["instance_segmentation"].values()))
    depth = next(iter(annotators["distance_to_camera"].values()))
    params = next(iter(annotators["CameraParams"].values()))
    id_to_path = {int(key): value for key, value in instance["idToLabels"].items()}
    return check(array(instance["data"]), id_to_path, array(depth["data"]), array(params["cameraAperture"]).reshape(-1), float(params["cameraFocalLength"]), sizes, backend=backend)
