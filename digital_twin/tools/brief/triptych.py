#!/usr/bin/env python3
"""Photo triptychs: a real photograph of a telescope, the original NASA model and our reconstruction, path traced from one camera fitted to the photograph and under one clean-room light fitted to its shading.

The method is the sim-to-real study's (research/studies/lighting_epochs/protocols/sim_to_real_gap_analysis_v1.md), adapted: the camera's intrinsics come from the photograph's EXIF, its pose is fitted on the device to the photographed gold-mirror silhouette and the secondary-mirror keypoint, and the clean-room dome's intensity and colour are solved from one neutral render so the rendered mirror's median radiance and chromaticity match the photograph's, then confirmed. Run inside a GPU allocation.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import cupy as cp
import cupyx.scipy.ndimage as cnd
import numpy as np
from PIL import ExifTags, Image, ImageDraw, ImageFont
from pxr import Gf, Sdf, Usd, UsdGeom
from scipy import optimize
from scipy.spatial import ConvexHull, QhullError

PACKAGE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE / "src"))
sys.path.insert(0, str(PACKAGE / "tools"))

from render_version_comparison import CLEANROOM_PRIM, author_scene  # noqa: E402

from dtlib import config, renderstage  # noqa: E402

LUMA = np.array([0.2126, 0.7152, 0.0722])


def knob(name: str, default):
    return type(default)(os.environ.get(name, default))


def floats(name: str, default: str) -> list[float]:
    return [float(v) for v in os.environ.get(name, default).split(",") if v.strip()]


def srgb_to_linear(values):
    xp = cp.get_array_module(values)
    return xp.where(values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4)


def exif_camera(image: Image.Image, resample_factor: float | None = None) -> dict:
    """Focal length and sensor aperture of the exported frame from its EXIF focal-plane resolution; an export whose EXIF drops its pixel width takes the image width over the resample factor measured for it."""
    base = image.getexif()
    exif = {ExifTags.TAGS.get(k, k): v for k, v in {**base, **base.get_ifd(0x8769)}.items()}
    missing = [k for k in ("FocalLength", "FocalPlaneXResolution", "FocalPlaneResolutionUnit") if exif.get(k) is None]
    if missing:
        raise SystemExit(f"photograph EXIF lacks {missing}; its intrinsics cannot be derived")
    native, source = exif.get("ExifImageWidth"), "EXIF pixel width"
    if native is None:
        if resample_factor is None:
            raise SystemExit("photograph EXIF lacks its pixel width; record the export's measured exif_resample_factor in the photo entry")
        native, source = image.width / float(resample_factor), f"image width over the measured resample factor {resample_factor}"
    unit_mm = {2: 25.4, 3: 10.0, 4: 1.0}[int(exif["FocalPlaneResolutionUnit"])]
    aperture_w = float(native) / float(exif["FocalPlaneXResolution"]) * unit_mm
    return {"make": exif.get("Make"), "model": exif.get("Model"), "lens": exif.get("LensModel"), "taken": exif.get("DateTimeOriginal"), "focal_mm": float(exif["FocalLength"]),
            "horizontal_aperture_mm": aperture_w, "aperture_source": source, "exposure_s": float(exif.get("ExposureTime", float("nan"))), "f_number": float(exif.get("FNumber", float("nan"))), "iso": float(exif.get("ISOSpeedRatings", float("nan")))}


def fill_holes(mask: cp.ndarray) -> cp.ndarray:
    labels, _ = cnd.label(~mask)
    border = cp.unique(cp.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    return ~cp.isin(labels, border[border > 0])


def close(mask: cp.ndarray, radius: int) -> cp.ndarray:
    yy, xx = cp.mgrid[-radius:radius + 1, -radius:radius + 1]
    padded = cp.pad(mask, radius)
    return cnd.binary_closing(padded, structure=(xx * xx + yy * yy) <= radius * radius)[radius:-radius, radius:-radius]


def erode(mask: cp.ndarray, radius: int) -> cp.ndarray:
    if radius <= 0:
        return mask
    yy, xx = cp.mgrid[-radius:radius + 1, -radius:radius + 1]
    return cnd.binary_erosion(mask, structure=(xx * xx + yy * yy) <= radius * radius)


def subject(mask: cp.ndarray, keep_fraction: float, reach: float, anchor: tuple[int, int] | None = None, exclude: tuple[int, int] | None = None) -> cp.ndarray:
    """The largest component and every component at least keep_fraction of its size whose centroid lies within reach equivalent radii of it, so a subject split by an occluder stays whole while distant look-alikes drop out."""
    labels, count = cnd.label(mask)
    if int(count) == 0:
        raise SystemExit("mask is empty")
    sizes = cp.bincount(labels.ravel()).astype(cp.float64)
    sizes[0] = 0
    index = cp.arange(sizes.size)
    ys, xs = cp.indices(mask.shape)
    cy = cp.bincount(labels.ravel(), weights=ys.ravel()) / cp.maximum(sizes, 1)
    cx = cp.bincount(labels.ravel(), weights=xs.ravel()) / cp.maximum(sizes, 1)
    # a photo with other gold in frame (a painted crane, a blanket) names a pixel on its mirror; the subject grows from that component instead of the largest
    big = int(cp.argmax(sizes)) if anchor is None else int(labels[anchor[1], anchor[0]])
    if big == 0:
        raise SystemExit(f"mask anchor {anchor} lies on no gold component; read the anchor on the photographed mirror")
    radius = float(cp.sqrt(sizes[big] / cp.pi))
    near = cp.hypot(cy - cy[big], cx - cx[big]) <= reach * radius
    # the gold secondary mirror is not part of the primary outline the model silhouettes
    other = -1 if exclude is None else int(labels[exclude[1], exclude[0]])
    keep = index[(sizes >= keep_fraction * sizes[big]) & near & (index > 0) & (index != other)]
    return fill_holes(cp.isin(labels, keep))


def largest(mask: cp.ndarray) -> cp.ndarray:
    labels, count = cnd.label(mask)
    if int(count) == 0:
        raise SystemExit("mask is empty")
    sizes = cp.bincount(labels.ravel())
    sizes[0] = 0
    return labels == int(cp.argmax(sizes))


def gold_mask(rgb: cp.ndarray, width: int, overrides: dict, scale: float = 1.0, exclude_px=None) -> tuple[cp.ndarray, cp.ndarray, dict]:
    """The photographed mirror outline (gold band, small components dropped, closed across struts, filled, largest component) and its raw gold pixels; a photo's own calibration overrides the knob defaults."""
    def pick(key, name, default):
        return float(overrides[key]) if key in overrides else knob(name, default)

    hue_low, hue_high = pick("hue_low", "BRIEF_GOLD_HUE_LOW", 0.10), pick("hue_high", "BRIEF_GOLD_HUE_HIGH", 0.18)
    sat_min, val_min = pick("sat_min", "BRIEF_GOLD_SAT_MIN", 0.45), pick("val_min", "BRIEF_GOLD_VAL_MIN", 0.35)
    min_component, close_frac = pick("min_component_fraction", "BRIEF_MASK_MIN_COMPONENT_FRACTION", 0.002), pick("close_fraction", "BRIEF_MASK_CLOSE_FRACTION", 0.0075)
    maxc, minc = rgb.max(axis=2), rgb.min(axis=2)
    delta = maxc - minc
    safe = cp.where(delta > 0, delta, 1.0)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    hue = cp.where(maxc == r, ((g - b) / safe) % 6.0, cp.where(maxc == g, (b - r) / safe + 2.0, (r - g) / safe + 4.0)) / 6.0
    hue = cp.where(delta > 0, hue, 0.0)
    sat = cp.where(maxc > 0, delta / cp.where(maxc > 0, maxc, 1.0), 0.0)
    raw = (hue >= hue_low) & (hue <= hue_high) & (sat >= sat_min) & (maxc >= val_min)
    labels, count = cnd.label(raw)
    sizes = cp.bincount(labels.ravel())
    sizes[0] = 0
    kept = cp.isin(labels, cp.nonzero(sizes >= min_component * raw.size)[0])
    radius = max(1, int(round(close_frac * width)))
    keep_fraction, reach = pick("keep_fraction", "BRIEF_MASK_KEEP_FRACTION", 0.1), pick("reach", "BRIEF_MASK_REACH", 1.5)
    anchor = None if "anchor_px" not in overrides else tuple(int(round(v * scale)) for v in overrides["anchor_px"])
    exclude = None if exclude_px is None else tuple(int(round(v * scale)) for v in exclude_px)
    outline = subject(fill_holes(close(kept, radius)), keep_fraction, reach, anchor, exclude)
    stats = {"hue": [hue_low, hue_high], "sat_min": sat_min, "val_min": val_min, "components": int(count), "close_radius_px": radius, "keep_fraction": keep_fraction, "reach": reach, "anchor_px": overrides.get("anchor_px"), "raw_fraction": float(raw.mean()), "outline_fraction": float(outline.mean())}
    return outline, raw & outline, stats


def value_mask(rgb: cp.ndarray, width: int, overrides: dict, scale: float = 1.0) -> tuple[cp.ndarray, cp.ndarray, dict]:
    """A subject darker and greyer than a bright clean room (a blanketed spacecraft against white walls): value at most val_max and saturation at most sat_max, grown from the photo's anchor, closed and filled."""
    val_max, sat_max = float(overrides.get("val_max", knob("BRIEF_VALUE_MAX", 0.8))), float(overrides.get("sat_max", knob("BRIEF_VALUE_SAT_MAX", 0.25)))
    close_frac = float(overrides.get("close_fraction", knob("BRIEF_MASK_CLOSE_FRACTION", 0.0075)))
    maxc, minc = rgb.max(axis=2), rgb.min(axis=2)
    sat = cp.where(maxc > 0, (maxc - minc) / cp.where(maxc > 0, maxc, 1.0), 0.0)
    raw = (maxc <= val_max) & (sat <= sat_max)
    radius = max(1, int(round(close_frac * width)))
    anchor = tuple(int(round(v * scale)) for v in overrides["anchor_px"])
    keep_fraction, reach = float(overrides.get("keep_fraction", knob("BRIEF_MASK_KEEP_FRACTION", 0.1))), float(overrides.get("reach", knob("BRIEF_MASK_REACH", 1.5)))
    outline = subject(fill_holes(close(raw, radius)), keep_fraction, reach, anchor)
    return outline, raw & outline, {"kind": "value", "val_max": val_max, "sat_max": sat_max, "close_radius_px": radius, "keep_fraction": keep_fraction, "reach": reach, "anchor_px": overrides["anchor_px"], "raw_fraction": float(raw.mean()), "outline_fraction": float(outline.mean())}


def polygon_mask(polygons: list[list[list[float]]], scale: float, width: int, height: int) -> cp.ndarray:
    """Pixels inside any of the photo's don't-care polygons (people, ground equipment), given in full-resolution photo pixels."""
    canvas = Image.new("1", (width, height), 0)
    draw = ImageDraw.Draw(canvas)
    for polygon in polygons:
        draw.polygon([(x * scale, y * scale) for x, y in polygon], fill=1)
    return cp.asarray(np.asarray(canvas, dtype=bool))


def class_parts(stage: Usd.Stage, root: str, classes: list[str], hidden: set[str] = frozenset(), rotations: dict | None = None, per_mesh: bool = False) -> list[np.ndarray]:
    """World vertices of the meshes labelled with the classes, one array per top-level component (or per mesh, for thin occluders whose shared hull would cover the space between them), with the configuration's hidden meshes left out and its rotated components turned."""
    groups: dict[str, list[np.ndarray]] = {}
    for row in mesh_records(stage, root):
        if row["class"] not in classes or row["path"] in hidden:
            continue
        component = "/".join(row["path"].split("/")[:3])
        points = row["points"]
        if rotations and component in rotations:
            matrix = rotations[component]
            points = np.c_[points, np.ones(len(points))] @ matrix[:, :3]
        groups.setdefault(row["path"] if per_mesh else component, []).append(points)
    if not groups:
        raise SystemExit(f"no mesh under {root} carries the classes {classes}")
    return [np.vstack(parts) for parts in groups.values()]


def keypoint_centre(stage: Usd.Stage, root: str, semantic_class: str, rotations: dict) -> np.ndarray:
    """A keypoint's world centre: the bounds centre of its turned meshes when a configuration rotates their component, its labelled prims' bounds centre otherwise."""
    if rotations:
        turned = [r for r in mesh_records(stage, root) if r["class"] == semantic_class and "/".join(r["path"].split("/")[:3]) in rotations]
        if turned:
            points = np.vstack(class_parts(stage, root, [semantic_class], frozenset(), rotations))
            return (points.min(0) + points.max(0)) / 2
    return class_centre(stage, semantic_class)


def hinge_rotation(stage: Usd.Stage, spec: dict) -> np.ndarray:
    """The row-vector world matrix turning one component about a hinge axis through a point on its bounds, the closing angle a knob since the twin carries no stow articulation."""
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    box = cache.ComputeWorldBound(stage.GetPrimAtPath(spec["prim"])).ComputeAlignedRange()
    lo, hi = np.asarray(box.GetMin(), dtype=float), np.asarray(box.GetMax(), dtype=float)
    pick = {"min": lo, "max": hi, "mid": (lo + hi) / 2}
    pivot = np.array([pick[spec["pivot_from_bounds"][axis]][i] for i, axis in enumerate("xyz")])
    angle = np.radians(float(os.environ.get(spec["angle_knob"], spec["angle_deg"])))
    axis = np.asarray(spec["axis"], dtype=float) / np.linalg.norm(spec["axis"])
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    turn = np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k
    matrix = np.eye(4)
    # row-vector convention: p' = (p - pivot) @ turn.T + pivot
    matrix[:3, :3], matrix[3, :3] = turn.T, pivot - pivot @ turn.T
    return matrix


def segments(stage: Usd.Stage, pattern: str) -> list[np.ndarray]:
    """World-space vertices of each mirror segment matched by the contract pattern."""
    cache = UsdGeom.XformCache()
    out = []
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if pattern not in path or not path.rsplit("/", 1)[-1].startswith(pattern.rsplit("/", 1)[-1]):
            continue
        points = []
        for mesh in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
            if mesh.IsA(UsdGeom.Mesh):
                local = np.asarray(UsdGeom.Mesh(mesh).GetPointsAttr().Get(), dtype=float)
                matrix = np.asarray(cache.GetLocalToWorldTransform(mesh), dtype=float)
                points.append(local @ matrix[:3, :3] + matrix[3, :3])
        if points:
            out.append(np.vstack(points))
    if not out:
        raise SystemExit(f"no mirror segment matches {pattern}")
    return out


def class_centre(stage: Usd.Stage, semantic_class: str) -> np.ndarray:
    """Centre of the world bounds of every prim labelled with the semantic class."""
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    hits = [p for p in stage.Traverse() if any(p.GetAttribute(a).Get() == semantic_class for a in ("semantic:class", "semantics:class") if p.HasAttribute(a))]
    if not hits:
        hits = [p for p in stage.Traverse() if p.GetName().lower().replace("_", "") == semantic_class.replace("_", "")]
    if not hits:
        raise SystemExit(f"no prim carries the semantic class {semantic_class}")
    lo = np.min([np.array(cache.ComputeWorldBound(p).ComputeAlignedRange().GetMin()) for p in hits], axis=0)
    hi = np.max([np.array(cache.ComputeWorldBound(p).ComputeAlignedRange().GetMax()) for p in hits], axis=0)
    return (lo + hi) / 2


_HULL_VERTICES: dict[int, tuple[np.ndarray, np.ndarray]] = {}
# one launch fills a convex hull's bounding box: a pixel centre is inside when it is on the inner side of every edge, each edge moved out by its seam allowance
_INSIDE_HULL = cp.RawKernel(r"""
extern "C" __global__ void inside_hull(const float* edges, const int n, const int x0, const int y0, const int w, const int h, bool* out) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= w * h) return;
    float x = x0 + (i % w) + 0.5f, y = y0 + (i / w) + 0.5f;
    bool inside = true;
    for (int e = 0; e < n; ++e) {
        const float* g = edges + 5 * e;
        if (g[2] * (y - g[1]) - g[3] * (x - g[0]) < g[4]) { inside = false; break; }
    }
    out[i] = inside;
}
""", "inside_hull")


def hull_vertices(points: np.ndarray) -> np.ndarray:
    """The vertices of a part's 3D convex hull, computed once per part: a perspective projection of points all in front of the camera keeps convexity, so their projections bound the same 2D hull as every vertex's."""
    entry = _HULL_VERTICES.get(id(points))
    if entry is not None and entry[0] is points:
        return entry[1]
    try:
        reduced = points[ConvexHull(points).vertices] if len(points) > 4 else points
    except QhullError:
        reduced = points
    _HULL_VERTICES[id(points)] = (points, reduced)
    return reduced


class CameraFit:
    """The sim-to-real camera model: a pose on a sphere about the subject centre from its least-spread axis, rolled about the view axis and looking at the centre shifted in its image plane; the subject's own occluders and the photo's don't-care regions leave the scored pixels."""

    def __init__(self, parts: list[np.ndarray], keypoints: np.ndarray, up: np.ndarray, width: int, height: int, focal_px: float, occluders: list[np.ndarray] = (), dont_care: cp.ndarray | None = None):
        self.parts, self.up, self.w, self.h, self.f = parts, up, width, height, focal_px
        self.keypoints = np.atleast_2d(np.asarray(keypoints, dtype=float))
        self.occluders = list(occluders)
        self.dont_care = dont_care
        self.seam_px = knob("BRIEF_FIT_SEAM_PX", 3.0)
        everything = np.vstack(parts)
        self.centre = everything.mean(0)
        _, _, vt = np.linalg.svd(everything - self.centre, full_matrices=False)
        self.normal = vt[2] * (np.sign(np.dot(vt[2], self.keypoints[0] - self.centre)) or 1.0)
        side = np.cross(up, self.normal)
        self.side = side / np.linalg.norm(side)
        self.width_m = float(np.ptp(everything @ self.side))
        self.gx = cp.arange(width, dtype=cp.float32)[None, :] + 0.5
        self.gy = cp.arange(height, dtype=cp.float32)[:, None] + 0.5

    def strided(self, stride: int) -> CameraFit:
        """The same camera model on every stride-th pixel of the image, for the coarse pass of the search; a mask strided alike has its shape."""
        width, height = len(range(0, self.w, stride)), len(range(0, self.h, stride))
        dont_care = None if self.dont_care is None else self.dont_care[::stride, ::stride]
        return CameraFit(self.parts, self.keypoints, self.up, width, height, self.f * width / self.w, self.occluders, dont_care)

    def pose(self, params):
        az, el, roll, distance, shift_right, shift_up = params
        a, e, r = np.radians(az), np.radians(el), np.radians(roll)
        direction = np.cos(e) * (np.cos(a) * self.normal + np.sin(a) * self.side) + np.sin(e) * self.up
        eye = self.centre + direction * distance
        right0 = np.cross(-direction, self.up)
        right0 /= np.linalg.norm(right0)
        up0 = np.cross(right0, -direction)
        look = self.centre + shift_right * right0 + shift_up * up0
        forward = (look - eye) / np.linalg.norm(look - eye)
        side = np.cross(forward, self.up)
        up = np.cos(r) * self.up + np.sin(r) * side / np.linalg.norm(side)
        return eye, look, up

    def project(self, params, points):
        eye, look, up = self.pose(params)
        forward = (look - eye) / np.linalg.norm(look - eye)
        right = np.cross(forward, up)
        right /= np.linalg.norm(right)
        true_up = np.cross(right, forward)
        rel = points - eye
        depth = rel @ forward
        return np.c_[self.w / 2 + self.f * (rel @ right) / depth, self.h / 2 - self.f * (rel @ true_up) / depth], depth

    def hulls(self, params, parts, seam_px) -> cp.ndarray | None:
        """The union of the projected convex hulls of parts, each edge moved out by seam_px; None when a part reaches behind the camera."""
        mask = cp.zeros((self.h, self.w), dtype=bool)
        for pts in parts:
            px, depth = self.project(params, hull_vertices(pts))
            if np.any(depth <= 0):
                return None
            hull = px[ConvexHull(px).vertices]
            x0, y0 = np.maximum(np.floor(hull.min(0) - seam_px).astype(int), 0)
            x1, y1 = np.ceil(hull.max(0) + seam_px).astype(int)
            x1, y1 = min(x1, self.w), min(y1, self.h)
            if x1 <= x0 or y1 <= y0:
                continue
            delta = np.roll(hull, -1, axis=0) - hull
            edges = cp.asarray(np.column_stack((hull, delta, -seam_px * np.hypot(delta[:, 0], delta[:, 1]))).astype(np.float32).ravel())
            w, h = x1 - x0, y1 - y0
            inside = cp.empty(w * h, dtype=bool)
            threads = 256
            _INSIDE_HULL(((w * h + threads - 1) // threads,), (threads,), (edges, np.int32(len(hull)), np.int32(x0), np.int32(y0), np.int32(w), np.int32(h), inside))
            mask[y0:y1, x0:x1] |= inside.reshape(h, w)
        return mask

    def silhouette(self, params) -> cp.ndarray:
        # each edge moves out by the seam margin, closing the gaps between segment hulls as the photo mask's closing does, so the central opening is enclosed and filled like the photo's
        mask = self.hulls(params, self.parts, self.seam_px)
        return cp.zeros((self.h, self.w), dtype=bool) if mask is None else fill_holes(mask)

    def visible(self, params) -> cp.ndarray:
        """The pixels a comparison scores: everything but the subject's own occluders in front of it and the photo's don't-care regions."""
        hidden = cp.zeros((self.h, self.w), dtype=bool) if self.dont_care is None else self.dont_care.copy()
        if self.occluders:
            occluded = self.hulls(params, self.occluders, 0.0)
            if occluded is not None:
                hidden |= occluded
        return ~hidden


def iou(a: cp.ndarray, b: cp.ndarray, visible: cp.ndarray | None = None) -> float:
    if visible is not None:
        a, b = a & visible, b & visible
    return float(cp.count_nonzero(a & b)) / max(float(cp.count_nonzero(a | b)), 1.0)


def fit_camera(model: CameraFit, mask: cp.ndarray, keypoints_px: np.ndarray, starts_spec: dict | None = None) -> dict:
    """Multi-start bounded simplex on the visible outline IoU minus the weighted mean keypoint pixel error, the sim-to-real objective."""
    weight = knob("BRIEF_FIT_KEYPOINT_WEIGHT", 10.0)
    min_visible = knob("BRIEF_FIT_MIN_VISIBLE_FRAC", 0.5)
    keypoints_px = np.atleast_2d(np.asarray(keypoints_px, dtype=float))
    ys, xs = (v.get() for v in cp.nonzero(mask))
    distance = model.width_m * model.f / float(xs.max() - xs.min())
    shift_r, shift_u = -(xs.mean() - model.w / 2) * distance / model.f, (model.h / 2 - ys.mean()) * distance / model.f
    step = np.array(floats("BRIEF_FIT_STEP", "10,10,3,0.1,1.0,1.0"))
    scale = np.array([step[0], step[1], step[2], step[3] * distance, step[4], step[5]])

    def scorer(m: CameraFit, target: cp.ndarray, points_px: np.ndarray):
        def keypoint_error(params):
            px, _ = m.project(params, m.keypoints)
            return np.linalg.norm(px - points_px, axis=1)

        def objective(params):
            visible = m.visible(params)
            # a pose that hides most of the photographed outline behind the subject's own occluders scores nothing it can be judged on
            shown = float(cp.count_nonzero(target & visible)) / max(float(cp.count_nonzero(target)), 1.0)
            if shown < min_visible:
                return -1.0 - (min_visible - shown) - weight * float(keypoint_error(params).mean()) / m.w
            return iou(m.silhouette(params), target, visible) - weight * float(keypoint_error(params).mean()) / m.w

        return keypoint_error, objective

    def search(m: CameraFit, target: cp.ndarray, points_px: np.ndarray, z0: np.ndarray, label: str) -> dict:
        keypoint_error, objective = scorer(m, target, points_px)
        started = time.perf_counter()
        result = optimize.minimize(lambda z: -objective(z * scale), z0, method="Nelder-Mead", options={"maxfev": knob("BRIEF_FIT_MAXFEV", 600), "xatol": 1e-3, "fatol": 1e-5, "initial_simplex": np.vstack([z0, z0 + np.eye(6)])})
        params = result.x * scale
        errors = keypoint_error(params)
        shown = float(cp.count_nonzero(target & m.visible(params))) / max(float(cp.count_nonzero(target)), 1.0)
        row = {"params": params.tolist(), "objective": float(-result.fun), "iou": iou(m.silhouette(params), target, m.visible(params)), "iou_all_pixels": iou(m.silhouette(params), target), "outline_visible_fraction": shown,
               "keypoint_error_px": errors.tolist(), "secondary_error_px": float(errors[0]), "evaluations": int(result.nfev), "elapsed_s": round(time.perf_counter() - started, 2), "fit_width_px": m.w}
        print(f"[TRIPTYCH fit] {label} width={m.w} objective={row['objective']:.4f} visible_iou={row['iou']:.4f} iou_all={row['iou_all_pixels']:.4f} keypoint_px_err={np.round(errors, 1).tolist()} evals={result.nfev} elapsed_s={row['elapsed_s']}", flush=True)
        return row

    # every start is searched on a strided image, then the best few are refined from their coarse optima at the full fit width, where the reported IoU is measured
    stride = knob("BRIEF_FIT_COARSE_STRIDE", 4)
    refine = knob("BRIEF_FIT_REFINE_TOP", 3)
    coarse = model.strided(stride) if stride > 1 else model
    coarse_mask = mask[::stride, ::stride] if stride > 1 else mask
    coarse_px = keypoints_px * coarse.w / model.w
    spec = starts_spec or {}
    pick = lambda key, name, default: [float(v) for v in spec[key]] if key in spec else floats(name, default)  # noqa: E731
    starts = [(az0, el0, roll0) for az0 in pick("azimuth_deg", "BRIEF_FIT_START_AZIMUTH_DEG", "-40,-20,0,20,40") for el0 in pick("elevation_deg", "BRIEF_FIT_START_ELEVATION_DEG", "-30,-15,0,15") for roll0 in pick("roll_deg", "BRIEF_FIT_START_ROLL_DEG", "0")]
    coarse_rows = []
    for az0, el0, roll0 in starts:
        row = search(coarse, coarse_mask, coarse_px, np.array([az0, el0, roll0, distance, shift_r, shift_u]) / scale, f"start az={az0:+.0f} el={el0:+.0f} roll={roll0:+.0f}")
        coarse_rows.append({"start": [az0, el0, roll0], **row})
    coarse_rows.sort(key=lambda r: -r["objective"])
    rows = []
    for rank, seed in enumerate(coarse_rows[: max(1, refine)] if coarse is not model else []):
        row = search(model, mask, keypoints_px, np.asarray(seed["params"]) / scale, f"refine {rank + 1} from start {seed['start']}")
        rows.append({"start": seed["start"], "coarse_objective": seed["objective"], **row})
    rows = rows or coarse_rows
    rows.sort(key=lambda r: -r["objective"])
    best = rows[0]
    eye, look, up = model.pose(np.asarray(best["params"]))
    return {"best": best, "starts": rows, "coarse_starts": coarse_rows, "coarse_stride": stride, "position": eye.tolist(), "look_at": look.tolist(), "up": up.tolist()}


def render_knobs(target: str) -> tuple[dict, dict]:
    layers = [PACKAGE / "config/common/pipeline.yaml", PACKAGE / "config/experiments/appearance_audit_v1.yaml", PACKAGE / f"config/targets/{target}/target.yaml", PACKAGE / "config/experiments/lookdev_review_v1.yaml"]
    K = config.Registry("lookdev_review_v1", layers)
    knobs = {name: K(name, default, cast) if cast else K(name, default) for name, default, cast in (
        ("KIT_EXPERIENCE", "/isaac-sim/apps/isaacsim.exp.base.kit", None), ("RENDER_DENOISER", True, config.as_bool), ("KIT_WARMUP_STEPS", 2, int),
        ("EXPOSURE_LADDER", "2.0,2e-9,1", None), ("EXPOSURE_LADDER_SPP", 32, int), ("EXPOSURE_BAND_LOW", 0.05, float), ("EXPOSURE_BAND_HIGH", 0.90, float),
        ("EXPOSURE_TARGET_MEDIAN", 0.2121, float), ("EXPOSURE_CLIPPED_MAX", 0.25, float), ("EXPOSURE_SUBJECT_MIN_FRACTION", 0.02, float),
        ("EXPOSURE_DEPTH_BACKGROUND_FACTOR", 3.0, float), ("EXPOSURE_PROBE_STOPS", 2.0, float), ("EXPOSURE_SETTLE_STEPS", 1, int), ("EXPOSURE_TONEMAP_OP", 1, int),
        ("EXPOSURE_FILM_ISO", 100.0, float), ("EXPOSURE_F_NUMBER", 5.0, float), ("EXPOSURE_RESPONSIVITY", 1.0, float), ("EXPOSURE_SRGB_TO_GAMMA", True, config.as_bool))}
    gates = {"timeout_s": K("LOOKDEV_RENDER_TIMEOUT_S", 3600.0, float)}
    K.freeze()
    return knobs, gates


def resolved_rig(rig: dict, scene: Path) -> dict:
    """The camera rig with every intensity read once from the twin's own Sun, so NASA's model, which carries no lights, is lit exactly as the twin."""
    stage = Usd.Stage.Open(str(scene))

    def intensity(spec: dict) -> float:
        light = stage.GetPrimAtPath(spec["intensity_from"])
        if not light:
            raise SystemExit(f"{scene} has no {spec['intensity_from']} to take the rig's intensity from")
        return float(light.GetAttribute("inputs:intensity").Get()) * float(spec.get("intensity_scale", 1.0))

    drop = ("intensity_from", "intensity_scale")
    resolved = {**rig, "lights": [{k: v for k, v in light.items() if k not in drop} | {"intensity": intensity(light)} if "intensity_from" in light else light for light in rig["lights"]]}
    if "intensity_from" in rig.get("environment", {}):
        # without a source prim the environment's intensity is its scale alone
        resolved["environment"] = {k: v for k, v in rig["environment"].items() if k not in drop} | {"intensity_scale": intensity(rig["environment"])}
    return resolved


def lit_stage(out: Path, scene: Path, root: str, radiance: float, colour: list[float], up: np.ndarray, hidden: list[str] = (), rotations: dict | None = None, camera_lighting: dict | None = None, view: dict | None = None) -> tuple[Path, list[str]]:
    """The scene under the camera lights when a rig is given, else under the clean-room dome at the fitted radiance and colour, with the components the photographed configuration lacked made invisible and its stowed components turned about their hinges."""
    if camera_lighting:
        path, lights = author_scene(out, scene, root, camera_lighting, [view], up)
        stage = Usd.Stage.Open(str(path))
    else:
        path, lights = author_scene(out, scene, root, {"kind": "cleanroom", "radiance": radiance}, [], up)
        stage = Usd.Stage.Open(str(path))
        dome = stage.GetPrimAtPath(CLEANROOM_PRIM)
        if not dome:
            raise SystemExit(f"{path} has no clean-room dome at {CLEANROOM_PRIM}")
        dome.GetAttribute("inputs:color").Set(Gf.Vec3f(*colour))
        # the fitted dome lights the scene and every reflection either way; seen directly it would paint the background in the mirror-matched colour
        dome.CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(bool(knob("BRIEF_TRIPTYCH_DOME_VISIBLE", 0)))
    for prim_path in hidden:
        UsdGeom.Imageable(stage.OverridePrim(prim_path)).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
    for prim_path, matrix in (rotations or {}).items():
        xformable = UsdGeom.Xformable(stage.OverridePrim(prim_path))
        if xformable.GetOrderedXformOps():
            raise SystemExit(f"{prim_path} carries its own transform ops; a stow rotation composes only on a component placed by its parent")
        xformable.AddTransformOp(UsdGeom.XformOp.PrecisionDouble, "stow").Set(Gf.Matrix4d(matrix.tolist()))
    stage.GetRootLayer().Save()
    return path, lights


def mesh_records(stage: Usd.Stage, root: str) -> list[dict]:
    """World-space points and semantic class of every mesh under root."""
    cache = UsdGeom.XformCache()
    rows = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        points = UsdGeom.Mesh(prim).GetPointsAttr().Get()
        if not points:
            continue
        matrix = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=float)
        attr = prim.GetAttribute("semantic:class")
        rows.append({"path": str(prim.GetPath()), "points": np.asarray(points, dtype=float) @ matrix[:3, :3] + matrix[3, :3], "class": attr.Get() if attr else None})
    return rows


def configuration_hidden(target: dict, configuration: dict, out: Path) -> dict:
    """The meshes of both scenes the photographed configuration lacked: the reconstruction by its semantic classes, the original by classes transferred from the nearest labelled reconstruction vertices."""
    from collections import Counter

    from scipy.spatial import cKDTree

    keep, mixed = set(configuration["keep_classes"]), set(configuration.get("mixed_classes", []))
    recon = mesh_records(Usd.Stage.Open(target["reconstruction"]), target["root"])
    kept = np.vstack([r["points"] for r in recon if r["class"] in keep])
    lo, hi = kept.min(0), kept.max(0)

    # a class that spans both configurations, such as thermal blankets, stays where its mesh lies inside the kept classes' bounds
    def keeps(cls, centroid):
        return cls in keep or (cls in mixed and bool(np.all(centroid >= lo) and np.all(centroid <= hi)))

    hidden = {"reconstruction": [r["path"] for r in recon if not keeps(r["class"], r["points"].mean(0))]}
    labelled = [r for r in recon if r["class"]]
    tree = cKDTree(np.vstack([r["points"] for r in labelled]))
    owner = np.concatenate([np.full(len(r["points"]), i) for i, r in enumerate(labelled)])
    stride = max(1, int(knob("BRIEF_TRANSFER_SAMPLE_STRIDE", 4)))
    hidden["original"], transfer = [], []
    for r in mesh_records(Usd.Stage.Open(target["original"]), target.get("original_root", "/")):
        distance, index = tree.query(r["points"][::stride])
        cls = Counter(labelled[owner[i]]["class"] for i in np.atleast_1d(index)).most_common(1)[0][0]
        transfer.append({"path": r["path"], "class": cls, "median_distance_m": float(np.median(distance)), "points": len(r["points"])})
        # an original built as too few meshes to carry the configuration is shown complete, as its configuration names
        if configuration.get("original") != "complete" and not keeps(cls, r["points"].mean(0)):
            hidden["original"].append(r["path"])
    record = {"configuration": configuration, "kept_bounds_m": [lo.tolist(), hi.tolist()], "hidden_counts": {k: len(v) for k, v in hidden.items()},
              "transfer_median_distance_m": float(np.median([row["median_distance_m"] for row in transfer])), "transfer": transfer, "hidden": hidden}
    (out / "configuration.json").write_text(json.dumps(record, indent=1) + "\n")
    print(f"[TRIPTYCH configuration] hidden reconstruction={len(hidden['reconstruction'])} of {len(recon)} original={len(hidden['original'])} of {len(transfer)} transfer_median_m={record['transfer_median_distance_m']:.4f}", flush=True)
    return hidden


def class_pixels(out_dir: Path, view: str, classes: list[str], required: bool = True) -> cp.ndarray:
    """Rendered pixels whose semantic class is one of classes; a part carrying several classes reports them joined by commas and counts for each."""
    labels = json.loads((out_dir / f"{view}.labels.json").read_text())["annotators"]["semantic_segmentation"]["idToLabels"]
    ids = [int(k) for k, v in labels.items() if set(str(v.get("class", "")).split(",")) & set(classes)]
    segmentation = cp.asarray(np.load(out_dir / f"{view}__semantic_segmentation.npy"))
    if not ids:
        if required:
            raise SystemExit(f"none of {classes} in the semantic labels of {out_dir / view}")
        return cp.zeros(segmentation.shape, dtype=bool)
    return cp.isin(segmentation, cp.asarray(ids))


def linear_stats(rgb_uint8: cp.ndarray, pixels: cp.ndarray) -> dict:
    lin = srgb_to_linear(rgb_uint8[..., :3].astype(cp.float64) / 255.0)[pixels]
    if lin.shape[0] == 0:
        raise SystemExit("no pixels to measure")
    return {"median_luminance": float(cp.median(lin @ cp.asarray(LUMA))), "mean_rgb": cp.asnumpy(lin.mean(axis=0)).tolist(), "pixels": int(lin.shape[0])}


FIT_CODE = (exif_camera, fill_holes, close, subject, largest, gold_mask, value_mask, polygon_mask, class_parts, keypoint_centre, hinge_rotation, segments, class_centre, CameraFit, iou, fit_camera)


def fit_key(digest: str, item: dict, target: dict, width: int) -> str:
    """The cache key of one camera fit: the photo, its config entry, the target, the width, every fit and mask knob set, and the fitting code."""
    knobs = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("BRIEF_FIT_", "BRIEF_GOLD_", "BRIEF_MASK_"))}
    code = hashlib.sha256("".join(inspect.getsource(f) for f in FIT_CODE).encode()).hexdigest()
    # the render gate's floor and its note decide nothing about the camera, so they stay out of the fit's key
    fitted = {k: v for k, v in item.items() if k not in ("min_iou", "min_iou_note")}
    # nor does whether the original is shown complete, which only its render reads
    if "configuration" in fitted:
        fitted["configuration"] = {k: v for k, v in fitted["configuration"].items() if k not in ("original", "original_note")}
    blob = json.dumps({"photo": digest, "item": fitted, "target": target, "width": width, "knobs": knobs, "code": code}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def capture(requests: dict) -> dict:
    # concurrent captures share one card; 0 runs one per request
    workers = min(len(requests), knob("BRIEF_TRIPTYCH_WORKERS", 0) or len(requests))
    print(f"[TRIPTYCH capture] requests={len(requests)} workers={workers}", flush=True)
    results = renderstage.capture_many(requests, workers=workers)
    failed = {n: r.reason for n, r in results.items() if not r.ok}
    if failed:
        raise SystemExit(f"triptych captures failed: {failed}")
    return results


def compose(panels: list[tuple[str, Path]], path: Path) -> int:
    """One sheet of the labelled panels side by side, the label sized to the panel width so it stays legible however many panels share the page."""
    images = [Image.open(p).convert("RGB") for _, p in panels]
    font = ImageFont.truetype(knob("BRIEF_FONT", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"), int(knob("BRIEF_CAPTION_WIDTH_FRAC", 0.06) * images[0].width))
    caption = int(font.size * 2.2)
    sheet = Image.new("RGB", (sum(i.width for i in images), images[0].height + caption), (18, 18, 18))
    draw = ImageDraw.Draw(sheet)
    x = 0
    for (label, _), image in zip(panels, images, strict=True):
        sheet.paste(image, (x, caption))
        draw.text((x + font.size, int(font.size * 0.5)), label, font=font, fill=(240, 240, 240))
        x += image.width
    sheet.save(path)
    return font.size


def recompose(out_dir: Path, ids: list[str]) -> int:
    """Rebuild each sheet from the renders its sidecar names, without fitting or rendering again."""
    for pid in ids:
        sidecar_path = out_dir / pid / f"{pid}_triptych.sidecar.json"
        sidecar = json.loads(sidecar_path.read_text())
        panels = [(label, Path(p)) for label, p in sidecar["renders"].items()]
        path = Path(sidecar["triptych"])
        label_px = compose(panels, path)
        sidecar.update({"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "label_px": label_px, "composed_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")})
        sidecar_path.write_text(json.dumps(sidecar, indent=1, default=float) + "\n")
        print(f"[TRIPTYCH recompose] {pid} triptych={path} label_px={label_px} panels={[label for label, _ in panels]}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=PACKAGE / "config/brief/triptych_v1.json")
    parser.add_argument("--photos", default="", help="comma-separated photo ids; all when empty")
    parser.add_argument("--out-dir", type=Path, required=True, help="the allocated attempt's outputs directory")
    parser.add_argument("--fit-only", action="store_true", help="fit and record the cameras without rendering")
    parser.add_argument("--recompose", action="store_true", help="rebuild the sheets from the renders their sidecars name")
    args = parser.parse_args()
    started = time.time()
    spec = json.loads(args.config.read_text())
    ids = [p for p in args.photos.split(",") if p] or list(spec["photos"])
    if args.recompose:
        return recompose(args.out_dir, ids)
    # a configuration naming a camera rig lights NASA's model and the twin alike with neutral lights that travel with the fitted camera, exposed on the twin, nothing fitted to the photograph's colour or brightness
    rig = spec.get("lighting")
    for name, value in spec.get("render_knobs", {}).items():
        current = os.environ.setdefault(f"DT_{name}", str(value))
        print(f"[TRIPTYCH knob] DT_{name}={current} ({'configuration' if current == str(value) else 'environment'})", flush=True)
    still_width, total_spp, radiance0 = knob("BRIEF_STILL_WIDTH", 3840), knob("BRIEF_TRIPTYCH_TOTAL_SPP", 64), knob("BRIEF_CLEANROOM_RADIANCE", 1000.0)
    min_iou, luma_tol, rounds = knob("BRIEF_TRIPTYCH_MIN_IOU", 0.80), knob("BRIEF_TRIPTYCH_LUMA_TOLERANCE", 0.05), knob("BRIEF_TRIPTYCH_LIGHT_ROUNDS", 3)
    erode_px = knob("BRIEF_COLOUR_ERODE_PX", 2)
    device = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    print(f"[TRIPTYCH] start photos={ids} width={still_width} spp={total_spp} min_iou={min_iou} luma_tol={luma_tol} device={device['name'].decode()} job={os.environ.get('SLURM_JOB_ID', 'absent')}", flush=True)
    plans = {}
    for pid in ids:
        item = spec["photos"][pid]
        target = spec["targets"][item["target"]]
        photo = Path(item["photo"])
        digest = hashlib.sha256(photo.read_bytes()).hexdigest()
        if digest != item["sha256"]:
            raise SystemExit(f"{photo} sha256 {digest} differs from its pin {item['sha256']}")
        image = Image.open(photo)
        # a small copy renders at its own width rather than an upscale of it
        width = int(item.get("render_width", still_width))
        # a copy without EXIF names a nominal lens; its resample ladder then spans the plausible fields of view and the fit keeps the best
        camera = exif_camera(image, item.get("exif_resample_factor")) if "lens" not in item else {"make": None, "model": None, "lens": None, "taken": item.get("taken"), "focal_mm": float(item["lens"]["focal_mm"]),
                                                                                                   "horizontal_aperture_mm": float(item["lens"]["horizontal_aperture_mm"]), "aperture_source": "nominal lens of the photo entry, field of view fitted by the resample ladder"}
        height = int(round(width * image.height / image.width))
        scale = width / image.width
        focal_px = width * camera["focal_mm"] / camera["horizontal_aperture_mm"]
        rgb_host = np.asarray(image.convert("RGB").resize((width, height), Image.LANCZOS))
        rgb = cp.asarray(rgb_host, dtype=cp.float32) / 255.0
        keypoints = item.get("keypoints") or [{"class": target["secondary_class"], "px": item["secondary_px"]}]
        mask_spec = item.get("mask", {})
        if mask_spec.get("kind", "gold") == "value":
            outline, gold, mask_stats = value_mask(rgb, width, mask_spec, scale)
        else:
            outline, gold, mask_stats = gold_mask(rgb, width, mask_spec, scale, keypoints[0]["px"])
        dont_care = polygon_mask(item["dont_care_px"], scale, width, height) if item.get("dont_care_px") else None
        out = args.out_dir / pid
        out.mkdir(parents=True, exist_ok=True)
        Image.fromarray(cp.asnumpy(outline).astype(np.uint8) * 255).save(out / "photo_mask.png")
        Image.fromarray(rgb_host).save(out / "photo.png")
        stage = Usd.Stage.Open(target["reconstruction"])
        up = np.asarray(target["up"], dtype=float) if "up" in target else (np.array([0.0, 0.0, 1.0]) if UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z else np.array([0.0, 1.0, 0.0]))
        stowed = item.get("stowed") or {}
        rotations = {spec_row["prim"]: hinge_rotation(stage, spec_row) for spec_row in stowed.get("rotations", [])}
        hidden_stowed = {r["path"] for r in mesh_records(stage, target["root"]) if r["class"] in set(stowed.get("hide_classes", []))}
        parts = segments(stage, target["mirror_pattern"]) if "mirror_pattern" in target else class_parts(stage, target["root"], item.get("silhouette_classes", target["silhouette_classes"]), hidden_stowed, rotations)
        keypoint_world = np.array([keypoint_centre(stage, target["root"], row["class"], rotations) for row in keypoints])
        occluders = class_parts(stage, target["root"], item["occluder_classes"], hidden_stowed, rotations, per_mesh=True) if item.get("occluder_classes") else []
        keypoints_px = np.array([row["px"] for row in keypoints], dtype=float) * scale
        model = CameraFit(parts, keypoint_world, up, width, height, focal_px, occluders, dont_care)
        print(f"[TRIPTYCH photo] {pid} {image.width}x{image.height} -> {width}x{height} focal_mm={camera['focal_mm']} aperture_mm={camera['horizontal_aperture_mm']:.3f} ({camera['aperture_source']}) focal_px={focal_px:.1f} mask={json.dumps(mask_stats)} parts={len(model.parts)} occluder_parts={len(occluders)} keypoints={[k['class'] for k in keypoints]} dont_care_px={float(dont_care.mean()) if dont_care is not None else 0:.4f} subject_width_m={model.width_m:.2f}", flush=True)
        key = fit_key(digest, item, target, width)
        cached = json.loads((out / "camera_fit.json").read_text()) if (out / "camera_fit.json").exists() else {}
        if cached.get("cache_key") == key:
            camera, focal_px, fit = cached["camera"], cached["focal_px"], cached["fit"]
            age_s = time.time() - (out / "camera_fit.json").stat().st_mtime
            print(f"[TRIPTYCH fit cache] hit {pid} key={key[:12]} path={out / 'camera_fit.json'} age_s={age_s:.0f} saved_s={cached.get('fit_elapsed_s', 0):.0f}", flush=True)
        else:
            print(f"[TRIPTYCH fit cache] miss {pid} key={key[:12]} photo={photo}", flush=True)
            fit_started = time.time()
            # EXIF gives the lens and the native pixel pitch; an export resampled after cropping changes the focal length in pixels by its factor, so each candidate factor is fitted and the best kept:
            # the full multi-start runs at the seed factor, every other factor refines from that pose, and the best factor, when it is not the seed, gets the full multi-start again
            factors = [float(v) for v in item["resample_factors"]] if "resample_factors" in item else floats("BRIEF_FIT_RESAMPLE_FACTORS", "1.0")
            seed = float(item.get("seed_factor", min(factors, key=lambda f: abs(f - 1.0))))
            sweep, best, pose, queue = [], None, None, [(seed, "seed")]
            while queue:
                factor, phase = queue.pop(0)
                candidate = CameraFit(model.parts, model.keypoints, up, width, height, focal_px * factor, model.occluders, model.dont_care)
                result = fit_camera(candidate, outline, keypoints_px, pose if phase == "ladder" else item.get("fit_starts"))
                sweep.append({"resample_factor": factor, "stage": phase, "focal_px": focal_px * factor, "objective": result["best"]["objective"], "iou": result["best"]["iou"], "keypoint_error_px": result["best"]["keypoint_error_px"]})
                print(f"[TRIPTYCH resample] {pid} {phase} factor={factor:.3f} focal_px={focal_px * factor:.1f} objective={sweep[-1]['objective']:.4f} visible_iou={sweep[-1]['iou']:.4f}", flush=True)
                if best is None or result["best"]["objective"] > best[1]["best"]["objective"]:
                    best = (candidate, result, factor)
                if phase == "seed":
                    pose = {key: [float(v)] for key, v in zip(("azimuth_deg", "elevation_deg", "roll_deg"), result["best"]["params"][:3], strict=True)}
                    queue += [(f, "ladder") for f in factors if f != seed]
                if not queue and phase != "final" and best[2] != seed:
                    queue.append((best[2], "final"))
            model, fit, factor = best
            fit["resample_sweep"] = sweep
            camera = {**camera, "resample_factor": factor, "horizontal_aperture_mm": camera["horizontal_aperture_mm"] / factor}
            focal_px *= factor
            params = np.asarray(fit["best"]["params"])
            projected = cp.asnumpy(model.silhouette(params))
            scored = cp.asnumpy(model.visible(params))
            overlay = rgb_host.astype(np.float32) * 0.6
            photo_mask = cp.asnumpy(outline)
            overlay[projected & ~photo_mask & scored] = [255, 0, 0]
            overlay[photo_mask & ~projected & scored] = [0, 0, 255]
            overlay[projected & photo_mask & scored] = overlay[projected & photo_mask & scored] * 0.5 + np.array([0, 128, 0])
            # unscored pixels (the subject's own occluders and the don't-care regions) are greyed
            overlay[~scored] = overlay[~scored] * 0.4 + np.array([60, 60, 60])
            Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8)).save(out / "fit_overlay.png")
            record = {"photo": str(photo), "sha256": digest, "camera": camera, "render_px": [width, height], "focal_px": focal_px, "mask": mask_stats, "fit": fit, "cache_key": key, "fit_elapsed_s": time.time() - fit_started}
            tmp = out / "camera_fit.json.partial"
            tmp.write_text(json.dumps(record, indent=1, default=float) + "\n")
            tmp.replace(out / "camera_fit.json")
        print(f"[TRIPTYCH fit done] {pid} visible_iou={fit['best']['iou']:.4f} keypoint_err_px={np.round(fit['best'].get('keypoint_error_px', [fit['best']['secondary_error_px']]), 1).tolist()} position={np.round(fit['position'], 3).tolist()} overlay={out / 'fit_overlay.png'}", flush=True)
        hidden = configuration_hidden(target, item["configuration"], out) if item.get("configuration") else {}
        if stowed:
            hidden = {"reconstruction": sorted(hidden_stowed)}
            (out / "configuration.json").write_text(json.dumps({"stowed": stowed, "hidden": hidden, "rotations": {k: v.tolist() for k, v in rotations.items()}}, indent=1) + "\n")
        params = np.asarray(fit["best"]["params"])
        fitted = CameraFit(model.parts, model.keypoints, up, width, height, focal_px, model.occluders, dont_care)
        silhouette_classes = target.get("silhouette_classes") or [target["mirror_class"]]
        light_classes = item.get("light_classes") or target.get("light_classes") or [target["mirror_class"]]
        if mask_spec.get("kind", "gold") == "value":
            # the lit material is matched on the photo pixels the fitted light-class hulls cover inside the subject and off its occluders
            covered = fitted.hulls(params, class_parts(stage, target["root"], light_classes, hidden_stowed, rotations), 0.0)
            matched = (cp.zeros_like(outline) if covered is None else covered) & outline & fitted.visible(params)
        else:
            matched = gold
        plans[pid] = {"hidden": hidden, "rotations": rotations if stowed else {}, "item": item, "target": target, "camera": camera, "fit": fit, "width": width, "height": height, "out": out, "outline": outline, "gold": erode(matched, erode_px),
                      "rgb": cp.asarray(rgb_host), "up": up, "close_radius": mask_stats["close_radius_px"], "keep_fraction": mask_stats["keep_fraction"], "reach": mask_stats["reach"], "knobs": render_knobs(item["target"]), "silhouette_classes": silhouette_classes, "light_classes": light_classes,
                      "occluder_classes": item.get("occluder_classes", []), "dont_care": dont_care, "panels": item.get("panels", ["photo", "original", "reconstruction"]),
                      "rig": resolved_rig(rig, Path(target["reconstruction"])) if rig else None}
    if args.fit_only:
        print(f"[TRIPTYCH] fit only; elapsed_s={time.time() - started:.1f}", flush=True)
        return 0

    def view(plan):
        fit = plan["fit"]
        return {"name": "photo_view", "position": fit["position"], "look_at": fit["look_at"], "up": fit["up"], "focal_length_mm": plan["camera"]["focal_mm"], "horizontal_aperture_mm": plan["camera"]["horizontal_aperture_mm"]}

    def request(pid, plan, scene_key, radiance, colour, exposure_mode, exposure_s, tag):
        scene = Path(plan["target"][scene_key])
        lit, lights = lit_stage(plan["out"] / f"{scene_key}_{tag}.usda", scene, plan["target"]["root"], radiance, colour, plan["up"], plan["hidden"].get(scene_key, []), plan["rotations"] if scene_key == "reconstruction" else None, plan["rig"], view(plan))
        knobs, gates = plan["knobs"]
        # the exposure ladder and the capture probe both need depth to find the subject
        annotators = ("rgb,semantic_segmentation" if scene_key == "reconstruction" else "rgb") + ",distance_to_camera"
        return {"name": f"triptych_{pid}_{scene_key}_{tag}", "stage_path": lit, "views": [view(plan)], "out_dir": plan["out"] / f"render_{scene_key}_{tag}", "log_path": plan["out"] / f"capture_{scene_key}_{tag}.log",
                "width": plan["width"], "height": plan["height"], "total_spp": total_spp, "knobs": knobs, "exposure_mode": exposure_mode, "exposure_time_s": exposure_s, "exposure_scope": "set",
                "calibration_view": "photo_view" if exposure_mode == "ladder" else None, "require_semantic_classes": 1 if scene_key == "reconstruction" else 0, "max_unlabelled_fraction": 1.0,
                "annotators": annotators, "cache": None, **gates}, lights

    def score(plan, out_dir):
        """The rendered twin's outline against the photographed one, kept by the photograph's own subject rule and counted off the twin's occluders and the photo's don't-care regions, as the fit did."""
        rendered_outline = subject(fill_holes(close(class_pixels(out_dir, "photo_view", plan["silhouette_classes"]), plan["close_radius"])), plan["keep_fraction"], plan["reach"])
        visible = ~class_pixels(out_dir, "photo_view", plan["occluder_classes"], required=False) if plan["occluder_classes"] else cp.ones_like(rendered_outline)
        if plan["dont_care"] is not None:
            visible &= ~plan["dont_care"]
        plan["rendered_iou"] = iou(rendered_outline, plan["outline"], visible)
        plan["rendered_iou_all_pixels"] = iou(rendered_outline, plan["outline"])
        plan["reconstruction_dir"] = out_dir

    ladder_max = lambda plan: float(str(plan["knobs"][0]["EXPOSURE_LADDER"]).split(",")[0])  # noqa: E731
    if rig:
        # one render of the twin under the rig, exposed on the subject by the ladder, is both its panel and its score
        first = {}
        for pid, plan in plans.items():
            first[pid], plan["lights_off"] = request(pid, plan, "reconstruction", 0.0, [1.0, 1.0, 1.0], "ladder", ladder_max(plan), "camera")
        results = capture(first)
        for pid, plan in plans.items():
            report = json.loads((results[pid].out_dir / "capture_report.json").read_text())
            plan["exposure_s"] = float(report["exposure"]["base"]["exposure_time_s"])
            plan["radiance"], plan["colour"], plan["light_rounds"] = None, None, []
            score(plan, results[pid].out_dir)
            print(f"[TRIPTYCH camera] {pid} exposure_s={plan['exposure_s']} rendered_visible_iou={plan['rendered_iou']:.4f} all_pixels={plan['rendered_iou_all_pixels']:.4f}", flush=True)
    else:
        # the neutral render fixes the exposure and measures the mirror's radiance per unit dome radiance
        neutral = {}
        for pid, plan in plans.items():
            neutral[pid], plan["lights_off"] = request(pid, plan, "reconstruction", radiance0, [1.0, 1.0, 1.0], "ladder", ladder_max(plan), "neutral")
        results = capture(neutral)
        for pid, plan in plans.items():
            out_dir = results[pid].out_dir
            report = json.loads((out_dir / "capture_report.json").read_text())
            plan["exposure_s"] = float(report["exposure"]["base"]["exposure_time_s"])
            render = cp.asarray(np.load(out_dir / "photo_view__rgb.npy"))
            pixels = erode(class_pixels(out_dir, "photo_view", plan["light_classes"]) & plan["outline"], erode_px)
            photo_stats, render_stats = linear_stats(plan["rgb"], plan["gold"]), linear_stats(render, pixels)
            # one dome is the only light, so radiance scales linearly with its intensity and each channel with its colour
            ratio = np.asarray(photo_stats["mean_rgb"]) / np.maximum(np.asarray(render_stats["mean_rgb"]), 1e-9)
            # a photo whose light-class pixels carry the material's own colour rather than the light's keeps a white dome and matches luminance only
            colour = np.ones(3) if plan["item"].get("neutral_light") else ratio / ratio.max()
            lum_scale = photo_stats["median_luminance"] / max(render_stats["median_luminance"], 1e-12)
            plan["radiance"] = radiance0 * lum_scale / float(colour @ LUMA) if float(colour @ LUMA) > 0 else radiance0 * lum_scale
            plan["colour"] = colour.tolist()
            plan["light_rounds"] = [{"round": 0, "radiance": radiance0, "colour": [1, 1, 1], "photo": photo_stats, "render": render_stats, "exposure_s": plan["exposure_s"]}]
            print(f"[TRIPTYCH light] {pid} exposure_s={plan['exposure_s']} photo_lum={photo_stats['median_luminance']:.5f} neutral_lum={render_stats['median_luminance']:.5f} radiance={plan['radiance']:.2f} colour={np.round(colour, 4).tolist()}", flush=True)
        # confirm the fitted dome, refitting its intensity while the luminance misses the tolerance; the confirmed render is the reconstruction panel
        pending = set(plans)
        for round_index in range(1, rounds + 1):
            if not pending:
                break
            confirm = {}
            for pid in pending:
                confirm[pid], _ = request(pid, plans[pid], "reconstruction", plans[pid]["radiance"], plans[pid]["colour"], "fixed", plans[pid]["exposure_s"], f"fit{round_index}")
            results = capture(confirm)
            for pid in list(pending):
                plan = plans[pid]
                out_dir = results[pid].out_dir
                render = cp.asarray(np.load(out_dir / "photo_view__rgb.npy"))
                stats = linear_stats(render, erode(class_pixels(out_dir, "photo_view", plan["light_classes"]) & plan["outline"], erode_px))
                photo_lum = plan["light_rounds"][0]["photo"]["median_luminance"]
                miss = stats["median_luminance"] / photo_lum - 1.0
                score(plan, out_dir)
                plan["light_rounds"].append({"round": round_index, "radiance": plan["radiance"], "colour": plan["colour"], "render": stats, "luminance_miss": miss, "rendered_iou": plan["rendered_iou"], "rendered_iou_all_pixels": plan["rendered_iou_all_pixels"]})
                print(f"[TRIPTYCH confirm] {pid} round={round_index} lum={stats['median_luminance']:.5f} photo={photo_lum:.5f} miss={miss:+.4f} rendered_visible_iou={plan['rendered_iou']:.4f} all_pixels={plan['rendered_iou_all_pixels']:.4f}", flush=True)
                if abs(miss) <= luma_tol:
                    pending.discard(pid)
                else:
                    plan["radiance"] /= 1.0 + miss
        if pending:
            raise SystemExit(f"lighting did not converge within {rounds} rounds for {sorted(pending)}")
    # a photo whose configuration the twin can only approximate names its own floor, recorded as a decision with its reason
    low = {pid: plan["rendered_iou"] for pid, plan in plans.items() if plan["rendered_iou"] < float(plan["item"].get("min_iou", min_iou))}
    if low:
        raise SystemExit(f"rendered silhouette IoU below its floor (BRIEF_TRIPTYCH_MIN_IOU={min_iou} unless the photo names one): {low}")
    originals = {}
    for pid, plan in plans.items():
        if "original" in plan["panels"]:
            originals[pid], plan["original_lights_off"] = request(pid, plan, "original", plan["radiance"], plan["colour"], "fixed", plan["exposure_s"], "camera" if rig else "final")
    results = capture(originals) if originals else {}
    for pid, plan in plans.items():
        sources = {"photo": ("Photograph", plan["out"] / "photo.png"), "reconstruction": ("Digital twin", plan["reconstruction_dir"] / "photo_view__rgb.png")}
        if pid in results:
            sources["original"] = ("NASA reference model", results[pid].out_dir / "photo_view__rgb.png")
        panels = [sources[name] for name in plan["panels"]]
        path = plan["out"] / f"{pid}_triptych.png"
        label_px = compose(panels, path)
        sidecar = {
            "schema": "brief-triptych-v1", "photo_id": pid, "built_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), "slurm_job": os.environ.get("SLURM_JOB_ID", "absent"),
            "photo": plan["item"]["photo"], "photo_sha256": plan["item"]["sha256"], "keypoints": plan["item"].get("keypoints") or [{"class": plan["target"].get("secondary_class"), "px": plan["item"].get("secondary_px")}],
            "occluder_classes": plan["occluder_classes"], "dont_care_px": plan["item"].get("dont_care_px", []), "stowed": plan["item"].get("stowed"), "camera": plan["camera"], "fit": plan["fit"]["best"], "position": plan["fit"]["position"],
            "look_at": plan["fit"]["look_at"], "up": plan["fit"]["up"], "rendered_iou": plan["rendered_iou"], "rendered_iou_scope": "pixels off the twin's own occluders and the photo's don't-care regions", "rendered_iou_all_pixels": plan["rendered_iou_all_pixels"],
            "min_iou": float(plan["item"].get("min_iou", min_iou)), "panels": plan["panels"], "lighting": ({"kind": "camera rig", "rig": plan["rig"], "exposure_s": plan["exposure_s"], "exposure": "ladder on the twin's subject; NASA's model at the same exposure", "scene_lights_off": plan["lights_off"]} if plan["rig"] else
                         {"kind": "cleanroom dome", "radiance": plan["radiance"], "colour": plan["colour"], "exposure_s": plan["exposure_s"], "rounds": plan["light_rounds"], "scene_lights_off": plan["lights_off"]}),
            "scenes": {"original": plan["target"]["original"], "reconstruction": plan["target"]["reconstruction"]}, "renders": {label: str(p) for label, p in panels}, "total_spp": total_spp, "render_px": [plan["width"], plan["height"]],
            "triptych": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "label_px": label_px,
        }
        (plan["out"] / f"{pid}_triptych.sidecar.json").write_text(json.dumps(sidecar, indent=1, default=float) + "\n")
        print(f"[TRIPTYCH done] {pid} triptych={path} rendered_iou={plan['rendered_iou']:.4f}", flush=True)
    print(f"[TRIPTYCH] finished elapsed_s={time.time() - started:.1f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
