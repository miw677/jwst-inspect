"""Confirm each drawn anomaly where its label maps it, and measure whether an image detects it.

Location: the mapped centre, projected into a capture of its scene, must lie within the anomaly's own footprint of the pixels of its own prims in that capture's instance
buffer; a through-hole has no prim pixels at its centre, so its prims ring the centre at the hole's radius.
Detection: the change from the healthy twin to the damaged capture inside the anomaly's physical footprint, against the same pair's noise in a ring around it, and
against windows of the same size on the anomaly's own replacement patch away from its footprint, so a patch that shades differently from healthy film is not read as
the damage, and against seeded windows elsewhere in the frame where nothing is drawn, so a change counts only when it exceeds every such control of its own capture; the
connected change around the peak must also lie inside the footprint, since damage cannot change pixels beyond its own projection, while a patch that shades differently
from healthy film shifts streaks across many of them.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from dtlib.anomaly_atlas import camera

try:
    import cupy as xp
except ImportError:  # pragma: no cover - a login shell without CUDA
    xp = None

WINDOW_MIN_PX = float(os.environ.get("DT_CONFIRM_WINDOW_MIN_PX", "3"))  # smallest footprint radius searched around the projected centre
RING_GAP_PX = float(os.environ.get("DT_CONFIRM_RING_GAP_PX", "4"))  # gap between the footprint and the noise ring
RING_WIDTH_PX = float(os.environ.get("DT_CONFIRM_RING_WIDTH_PX", "24"))  # width of the noise ring
DETECT_SIGMA = float(os.environ.get("DT_CONFIRM_DETECT_SIGMA", "5"))  # footprint change over ring noise that counts as a detection
SIGMA_FLOOR = float(os.environ.get("DT_CONFIRM_SIGMA_FLOOR_LEVELS", str(1 / math.sqrt(12))))  # noise floor in 8-bit levels: the quantisation of one level
HIT_TOL_PX = float(os.environ.get("DT_CONFIRM_HIT_TOL_PX", "1.5"))  # pixel tolerance on the anomaly prims lying within its footprint radius of the projected centre
NORMAL_LEVEL = float(os.environ.get("DT_CONFIRM_NORMAL_LEVEL", "1"))  # 8-bit normals change that counts as geometry
CONTROL_WINDOWS = int(os.environ.get("DT_CONFIRM_CONTROL_WINDOWS", "64"))  # seeded windows per capture where nothing is drawn
PATCH_CONTROLS = int(os.environ.get("DT_CONFIRM_PATCH_CONTROLS", "16"))  # seeded windows per capture on the anomaly's own patch, away from its footprint
VIEWS = tuple(os.environ.get("DT_CONFIRM_VIEWS", "closeup,survey,diagnostic,glint_closeup,glint_survey").split(","))
SENSOR_STOP = os.environ.get("DT_CONFIRM_SENSOR_STOP", "ev+0")  # the camera-model exposure the detection reads
EXTENT_SIGMA = float(os.environ.get("DT_CONFIRM_EXTENT_SIGMA", "3"))  # change over noise that joins the connected change around the peak
EXTENT_SEARCH = float(os.environ.get("DT_CONFIRM_EXTENT_SEARCH", "4"))  # crop half-width, in footprint radii, the connected change is traced in


@dataclass(frozen=True)
class Capture:
    """One damaged capture of an anomaly and its healthy twin, by file stem, with the camera-model images when the run kept them."""

    scene: str
    anomaly_key: str
    preset: str
    view: str
    damaged: Path
    healthy: Path
    sensor_damaged: Path | None
    sensor_healthy: Path | None


def scene_stems(scene_kind: str, scene: str, size_m: float, sizes_in_scene: list[float]) -> tuple[str, str]:
    """Damaged and healthy file-stem templates of a scene's captures, by how each scene run names its renders."""
    if scene_kind == "combined":
        return "combined__{preset}__{key}_{view}", "healthy__{preset}__{key}_{view}"
    if scene.startswith("perforation_"):
        band_scene = scene.split("_", 2)[2]
        return f"damaged__{band_scene}__{{preset}}__{{view}}", f"healthy__{band_scene}__{{preset}}__{{view}}"
    if scene.startswith("tear_"):
        # a tear run draws the recorded tear and the same tear arrested at a rip-stop; the arrested one is the longer
        state = "arrested" if size_m == max(sizes_in_scene) and len(set(sizes_in_scene)) > 1 else "recorded"
        return f"{state}__{{preset}}__{{view}}", "healthy__{preset}__{view}"
    return "damaged__{preset}__{view}", "healthy__{preset}__{view}"


def captures(renders: Path, scene_kind: str, scene: str, anomaly_key: str, size_m: float, sizes_in_scene: list[float], presets: tuple[str, ...]) -> list[Capture]:
    """Every capture the scene run kept for an anomaly, refusing a damaged capture whose healthy twin is missing."""
    damaged_t, healthy_t = scene_stems(scene_kind, scene, size_m, sizes_in_scene)
    found = []
    for preset in presets:
        for view in VIEWS:
            damaged = renders / damaged_t.format(preset=preset, key=anomaly_key, view=view)
            if not Path(f"{damaged}__rgb.png").is_file():
                continue
            healthy = renders / healthy_t.format(preset=preset, key=anomaly_key, view=view)
            for stem in (damaged, healthy):
                for suffix in ("__rgb.png", "__normals.png", "__instance_segmentation.png", ".sidecar.json", ".labels.json"):
                    if not Path(f"{stem}{suffix}").is_file():
                        raise FileNotFoundError(f"{scene} {anomaly_key} {preset} {view}: {stem.name}{suffix} is missing from {renders}")
            sd, sh = (renders / "sensor" / SENSOR_STOP / f"{s.name}__rgb.npy" for s in (damaged, healthy))
            found.append(Capture(scene, anomaly_key, preset, view, damaged, healthy, sd if sd.is_file() and sh.is_file() else None, sh if sd.is_file() and sh.is_file() else None))
    if not found:
        raise FileNotFoundError(f"{scene} {anomaly_key}: no capture under {renders} for presets {presets}")
    return found


def lib():
    """The array module: CuPy on a granted GPU, NumPy otherwise."""
    return xp or np


def host(a):
    """A device array back on the host, or the array itself."""
    return a.get() if hasattr(a, "get") else a


def read_png(path: Path) -> np.ndarray:
    """Pixels of a PNG as stored, 8-bit RGB or 16-bit gray."""
    with Image.open(path) as image:
        return np.asarray(image)


def part_mask(stem: Path, part_roots: list[str]):
    """Pixels of the capture whose instance prim is one of the anomaly's prims or below it."""
    labels = json.loads(Path(f"{stem}.labels.json").read_text(encoding="utf-8"))["annotators"]["instance_segmentation"]["idToLabels"]
    ids = [int(i) for i, path in labels.items() if isinstance(path, str) and any(path == root or path.startswith(root + "/") for root in part_roots)]
    instance = lib().asarray(read_png(Path(f"{stem}__instance_segmentation.png")).astype(np.int32))
    return lib().isin(instance, lib().asarray(ids, dtype=np.int32)) if ids else lib().zeros(instance.shape, dtype=bool)


def disc(shape: tuple[int, int], u: float, v: float, radius: float):
    """Pixels whose centres lie within a radius of a point."""
    a = lib()
    rows, cols = a.ogrid[: shape[0], : shape[1]]
    return (cols + 0.5 - u) ** 2 + (rows + 0.5 - v) ** 2 <= radius**2


def ring(shape: tuple[int, int], u: float, v: float, inner: float, outer: float):
    """Pixels between two radii of a point."""
    return disc(shape, u, v, outer) & ~disc(shape, u, v, inner)


def robust_sigma(values) -> float:
    """Noise scale of a signed difference about zero, from the median absolute value, floored at the quantisation of one level."""
    a = lib()
    if int(values.size) == 0:
        return float("nan")
    return max(float(a.median(a.abs(values))) * 1.4826, SIGMA_FLOOR)


def window_peak(diff, window) -> tuple[float, float, float]:
    """Largest absolute change inside a window and the pixel centre it sits at."""
    a = lib()
    masked = a.where(window, a.abs(diff), -1.0)
    flat = int(a.argmax(masked))
    row, col = divmod(flat, diff.shape[1])
    return float(masked.ravel()[flat]), col + 0.5, row + 0.5


def change_extent(diff, u: float, v: float, peak_u: float, peak_v: float, sigma: float, radius: float) -> float:
    """Farthest pixel of the connected change around the peak, at EXTENT_SIGMA or more, from the projected centre; infinite when it reaches the edge of the traced crop."""
    if xp is not None:
        from cupyx.scipy import ndimage
    else:  # pragma: no cover - a login shell without CUDA
        from scipy import ndimage
    a = lib()
    half = int(math.ceil(EXTENT_SEARCH * radius)) + 1
    r0, c0 = max(int(v) - half, 0), max(int(u) - half, 0)
    r1, c1 = min(int(v) + half + 1, diff.shape[0]), min(int(u) + half + 1, diff.shape[1])
    strong = a.abs(diff[r0:r1, c0:c1]) >= EXTENT_SIGMA * sigma
    labels, _ = ndimage.label(strong, structure=a.ones((3, 3), dtype=bool))
    pr, pc = int(peak_v - 0.5) - r0, int(peak_u - 0.5) - c0
    if not (0 <= pr < labels.shape[0] and 0 <= pc < labels.shape[1]) or int(labels[pr, pc]) == 0:
        return 0.0
    rows_, cols_ = a.nonzero(labels == labels[pr, pc])
    if bool((rows_.min() == 0) | (cols_.min() == 0) | (rows_.max() == labels.shape[0] - 1) | (cols_.max() == labels.shape[1] - 1)):
        return float("inf")
    return float(a.sqrt((cols_ + c0 + 0.5 - u) ** 2 + (rows_ + r0 + 0.5 - v) ** 2).max())


def measure(capture: Capture, truth_xyz: tuple[float, float, float], size_m: float, part_roots: list[str], patch_roots: list[str], inspector: dict, minimum_clearance_m: float, seed: int) -> dict[str, Any]:
    """Location and detection of one anomaly in one capture: part_roots are all its prims, patch_roots the replacement patches of the surface its footprint sits on."""
    a = lib()
    sidecar = json.loads(Path(f"{capture.damaged}.sidecar.json").read_text(encoding="utf-8"))
    project, position, intrinsics = camera(sidecar)
    u, v, depth = project(truth_xyz)
    height, width = int(sidecar["height"]), int(sidecar["width"])
    range_m = float(np.linalg.norm(np.asarray(truth_xyz, dtype=float) - np.asarray(position, dtype=float)))
    in_frame = depth > 0 and 0 <= u < width and 0 <= v < height
    footprint_px = size_m * float(intrinsics["fx"]) / depth if depth > 0 else float("nan")
    inspector_view = abs(float(sidecar["focal_length_mm"]) - inspector["focal_length_mm"]) < 1e-6 and range_m >= minimum_clearance_m * (1 - 1e-6)
    row = {"scene": capture.scene, "anomaly_key": capture.anomaly_key, "preset": capture.preset, "view": capture.view, "tag": sidecar.get("tag"), "focal_length_mm": float(sidecar["focal_length_mm"]),
           "inspector_view": bool(inspector_view), "range_m": range_m, "u_px": u, "v_px": v, "in_frame": bool(in_frame), "footprint_px": footprint_px,
           "image_source": "camera_model" if capture.sensor_damaged is not None else "render"}
    if not in_frame:
        return row | {"part_px": 0, "hit_distance_px": float("nan"), "location_confirmed": False, "detected": False}

    parts = part_mask(capture.damaged, part_roots)
    part_px = int(parts.sum())
    if part_px:
        rows_, cols_ = a.nonzero(parts)
        hit = float(a.sqrt(((cols_ + 0.5 - u) ** 2 + (rows_ + 0.5 - v) ** 2).min()))
    else:
        hit = float("nan")
    normals = [a.asarray(read_png(Path(f"{s}__normals.png"))[..., :3], dtype=a.float32) for s in (capture.damaged, capture.healthy)]
    geometry = a.abs(normals[0] - normals[1]).max(axis=-1) > NORMAL_LEVEL
    radius = max(WINDOW_MIN_PX, 0.5 * footprint_px + WINDOW_MIN_PX)
    footprint = disc((height, width), u, v, radius)
    geometry_in = int((geometry & footprint).sum())
    if geometry_in:
        rows_, cols_ = a.nonzero(geometry & footprint)
        geometry_offset = float(a.hypot(cols_.mean() + 0.5 - u, rows_.mean() + 0.5 - v))
    else:
        geometry_offset = float("nan")

    if capture.sensor_damaged is not None:
        images = [a.asarray(np.load(p)[..., :3], dtype=a.float32) for p in (capture.sensor_damaged, capture.sensor_healthy)]
    else:
        images = [a.asarray(read_png(Path(f"{s}__rgb.png"))[..., :3], dtype=a.float32) for s in (capture.damaged, capture.healthy)]
    diff = (images[0] - images[1]).mean(axis=-1)
    noise_ring = ring((height, width), u, v, radius + RING_GAP_PX, radius + RING_GAP_PX + RING_WIDTH_PX) & ~geometry
    sigma = robust_sigma(diff[noise_ring])
    peak, pu, pv = window_peak(diff, footprint)
    z = peak / sigma if sigma == sigma else float("nan")

    rng = np.random.default_rng(seed)
    exclusion = disc((height, width), u, v, radius + RING_GAP_PX + RING_WIDTH_PX) | parts
    control_z = []
    for _ in range(CONTROL_WINDOWS):
        cu, cv = rng.uniform(radius + RING_GAP_PX + RING_WIDTH_PX, width - radius - RING_GAP_PX - RING_WIDTH_PX), rng.uniform(radius + RING_GAP_PX + RING_WIDTH_PX, height - radius - RING_GAP_PX - RING_WIDTH_PX)
        window = disc((height, width), cu, cv, radius)
        if bool((window & (exclusion | geometry)).any()):
            continue
        csigma = robust_sigma(diff[ring((height, width), cu, cv, radius + RING_GAP_PX, radius + RING_GAP_PX + RING_WIDTH_PX) & ~geometry])
        control_z.append(window_peak(diff, window)[0] / csigma)
    patch_z = []
    patch = part_mask(capture.damaged, patch_roots) if patch_roots != part_roots else parts
    if bool(patch.any()):
        rows_, cols_ = (host(c) for c in a.nonzero(patch & ~disc((height, width), u, v, 2 * radius + RING_GAP_PX)))
        picks = rng.choice(len(rows_), size=min(PATCH_CONTROLS, len(rows_)), replace=False) if len(rows_) else []
        for i in picks:
            window = disc((height, width), cols_[i] + 0.5, rows_[i] + 0.5, radius) & patch
            patch_z.append(window_peak(diff, window)[0] / sigma)
    above_controls = not patch_z or z > max(patch_z)
    above_frame = not control_z or z > max(control_z)
    extent = change_extent(diff, u, v, pu, pv, sigma, radius) if peak > 0 else 0.0
    contained = extent <= radius
    detected = bool(z >= DETECT_SIGMA and above_controls and above_frame and contained)
    located = bool(part_px and hit <= 0.5 * footprint_px + HIT_TOL_PX)
    return row | {"part_px": part_px, "hit_distance_px": hit, "location_confirmed": located, "geometry_px_in_footprint": geometry_in,
                  "geometry_offset_px": geometry_offset, "footprint_radius_px": radius, "noise_sigma_levels": sigma, "peak_change_levels": peak, "peak_z": z,
                  "peak_offset_px": float(math.hypot(pu - u, pv - v)), "patch_controls": len(patch_z), "patch_control_max_z": max(patch_z) if patch_z else float("nan"),
                  "above_patch_controls": bool(above_controls), "frame_controls": len(control_z), "frame_control_max_z": max(control_z) if control_z else float("nan"),
                  "above_frame_controls": bool(above_frame), "change_extent_px": extent, "change_contained": bool(contained), "frame_control_z": control_z, "detected": detected}
