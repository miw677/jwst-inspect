#!/usr/bin/env python3
"""Two-axis exploded views of a published telescope scene: the upper half blows out horizontally, the lower half vertically, each component in its scene contract's order and spaced by its own bounds, path traced in the clean room as a still with label leaders and as a frame-locked explode-and-assemble sequence.

The explosion is an override layer over the pinned published stage: one translate per component unit with a time sample per
frame, so the published scene is never edited, its default is the assembled pose, and stepping frames never recomposes the stage.
Run inside a GPU allocation; the renders are capture_suite steps on the granted device.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom

PACKAGE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE / "src"))
sys.path.insert(0, str(PACKAGE / "tools"))

from render_version_comparison import LIGHTS_PRIM, LIGHTS_VARIANT_SET, author_scene  # noqa: E402

from dtlib import config, renderstage  # noqa: E402
from dtlib.camerafit import fitted_view  # noqa: E402
from dtlib.framing import surface_bounds, triangles  # noqa: E402

OP_NAME = "explode"


def knob(name: str, default):
    return type(default)(os.environ.get(name, default))


def unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return v / float(np.linalg.norm(v))


def bounds(cache: UsdGeom.BBoxCache, stage: Usd.Stage, paths: list[str]) -> tuple[np.ndarray, np.ndarray]:
    box = Gf.Range3d()
    for path in paths:
        box.UnionWith(cache.ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange())
    if box.IsEmpty():
        raise ValueError(f"no geometry bounds under {paths}")
    return np.array(box.GetMin(), dtype=float), np.array(box.GetMax(), dtype=float)


def component_units(stage: Usd.Stage, contract: dict, spec: dict) -> list[dict]:
    """The units to move, in contract order: each declared component's topmost matching prims, one unit per prim for a split component, else one unit for all; a unit inside another unit moves with it."""
    order = [c["name"] for c in contract["components"]]
    declared = spec["top"] + spec["bottom"]
    riders, shared = spec.get("riders", {}), spec.get("shared_riders", {})
    carried = [name for names in riders.values() for name in names] + list(shared)
    hosts_named = list(riders) + [host for names in shared.values() for host in names]
    unknown = [name for name in declared + carried + hosts_named if name not in order]
    if unknown:
        raise SystemExit(f"components {unknown} are not in the scene contract {order}")
    if set(carried) & set(declared) or set(hosts_named) - set(declared) or len(carried) != len(set(carried)):
        raise SystemExit(f"a rider must not be a unit of its own, ride once, and its hosts must be units: riders={riders} shared_riders={shared} declared={declared}")
    paths = [str(p.GetPath()) for p in stage.Traverse()]
    patterns = {c["name"]: c["pattern"] for c in contract["components"]}
    shown = lambda name: spec.get("labels", {}).get(name, name.replace("_", " "))  # noqa: E731

    def roots_of(name: str) -> list[str]:
        hits = [p for p in paths if patterns[name] in p]
        roots = [p for p in hits if not any(p != q and p.startswith(q + "/") for q in hits)]
        if not roots:
            raise SystemExit(f"component {name} matches no prim for pattern {patterns[name]!r}")
        return roots

    units = []
    for component in contract["components"]:
        name = component["name"]
        if name not in declared:
            continue
        roots = roots_of(name)
        groups = [[r] for r in roots] if name in spec.get("split_units", []) else [roots]
        for index, group in enumerate(groups):
            units.append({"component": name, "half": "top" if name in spec["top"] else "bottom", "roots": group, "own_roots": list(group), "riders": [], "label": shown(name) + (f" {index + 1}" if len(groups) > 1 else (f" ({len(group)})" if len(group) > 1 else ""))})
    # equipment mounted on a host moves rigidly with it and keeps its own label
    for host, names in riders.items():
        hosts = [u for u in units if u["component"] == host]
        if len(hosts) != 1:
            raise SystemExit(f"rider host {host} must be one unit, found {len(hosts)}")
        for name in names:
            roots = roots_of(name)
            hosts[0]["roots"] += roots
            hosts[0]["riders"].append({"component": name, "roots": roots, "label": shown(name)})
            print(f"[EXPLODE] {shown(name)} rides with {hosts[0]['label']} roots={len(roots)}", flush=True)
    # a component whose parts are mounted on several hosts is divided by part, each riding with the host whose own bounds lie nearest
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    for name, host_names in shared.items():
        hosts = [u for u in units if u["component"] in host_names]
        if len(hosts) != len(host_names):
            raise SystemExit(f"shared rider {name} hosts {host_names} must each be one unit, found {[u['label'] for u in hosts]}")
        boxes = [bounds(cache, stage, u["own_roots"]) for u in hosts]
        parts = {id(u): [] for u in hosts}
        for root in roots_of(name):
            for child in stage.GetPrimAtPath(root).GetChildren():
                box = cache.ComputeWorldBound(child).ComputeAlignedRange()
                if box.IsEmpty():
                    continue
                centre = (np.array(box.GetMin()) + np.array(box.GetMax())) / 2
                distance = [float(np.linalg.norm(np.maximum(0.0, np.maximum(lo - centre, centre - hi)))) for lo, hi in boxes]
                parts[id(hosts[int(np.argmin(distance))])].append(str(child.GetPath()))
        for u in hosts:
            if parts[id(u)]:
                u["roots"] += parts[id(u)]
                u["riders"].append({"component": name, "roots": parts[id(u)], "label": shown(name)})
            print(f"[EXPLODE] {shown(name)} parts={len(parts[id(u)])} ride with {u['label']}", flush=True)
    nested = []
    for u in units:
        for other in units:
            if other is not u and all(any(r.startswith(o + "/") for o in other["roots"]) for r in u["roots"]):
                nested.append(u)
                break
    for u in nested:
        print(f"[EXPLODE] {u['label']} lies inside another unit and moves with it", flush=True)
    return [u for u in units if u not in nested]


def corners(u: dict) -> np.ndarray:
    """The eight corners of a unit's world bounds."""
    return np.array([[x, y, z] for x in (u["min"][0], u["max"][0]) for y in (u["min"][1], u["max"][1]) for z in (u["min"][2], u["max"][2])])


def plane_axes(up: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit axes spanning the plane perpendicular to up."""
    seed = np.eye(3)[int(np.argmin(np.abs(up)))]
    first = unit(np.cross(up, seed))
    return first, np.cross(up, first)


def height_field(tris: np.ndarray, up: np.ndarray, cell: float, max_level: int) -> dict:
    """Per footprint cell of the plane perpendicular to up, the lowest and highest surface height of the triangles, sampled on the device on a barycentric grid no coarser than the cell."""
    import cupy as cp
    import cupyx

    first, second = plane_axes(up)
    frame = cp.asarray(np.stack([first, second, up], axis=1))
    verts = cp.asarray(tris) @ frame
    edges = cp.stack([verts[:, 1] - verts[:, 0], verts[:, 2] - verts[:, 1], verts[:, 0] - verts[:, 2]], axis=1)
    level = cp.clip(cp.ceil(cp.linalg.norm(edges[..., :2], axis=2).max(axis=1) / cell), 1, max_level).astype(cp.int64)
    keys, heights = [], []
    for k in cp.unique(level).get().tolist():
        grid = np.array([(i, j, k - i - j) for i in range(k + 1) for j in range(k + 1 - i)], dtype=float) / k
        batch = verts[level == k]
        samples = cp.einsum("mw,twc->tmc", cp.asarray(grid), batch).reshape(-1, 3)
        cells = cp.floor(samples[:, :2] / cell).astype(cp.int64)
        keys.append(cells[:, 0] * (1 << 32) + cells[:, 1])
        heights.append(samples[:, 2])
    keys, heights = cp.concatenate(keys), cp.concatenate(heights)
    unique, inverse = cp.unique(keys, return_inverse=True)
    low, high = cp.full(unique.shape, cp.inf), cp.full(unique.shape, -cp.inf)
    cupyx.scatter_min(low, inverse.ravel(), heights)
    cupyx.scatter_max(high, inverse.ravel(), heights)
    return {"keys": unique, "low": low, "high": high, "samples": int(keys.size), "triangles": int(len(tris))}


def clearance(upper: dict, upper_shift: float, lower: dict, lower_shift: float) -> float | None:
    """Smallest vertical gap between the upper surface's underside and the lower surface's top over their shared cells, or None when they share no cell."""
    import cupy as cp

    where = cp.searchsorted(upper["keys"], lower["keys"])
    where = cp.clip(where, 0, upper["keys"].size - 1)
    shared = upper["keys"][where] == lower["keys"]
    if not bool(shared.any()):
        return None
    return float(((upper["low"][where] + upper_shift) - (lower["high"] + lower_shift))[shared].min())


def offsets(units: list[dict], stage: Usd.Stage, up: np.ndarray, right: np.ndarray, gap_frac: float) -> tuple[dict, float]:
    """Fully exploded translation of every unit: the upper half spread along the image's right axis in contract order about its own centre, separated by bounds; the lower half stacked down the up axis in contract order, each unit lowered until its surface clears every unit above it by the gap over their shared footprint and its centre sits a gap below the previous unit's, all below the upper half."""
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    for u in units:
        u["min"], u["max"] = bounds(cache, stage, u["roots"])
        u["center"] = (u["min"] + u["max"]) / 2
    result, stack_gap = {}, 0.0
    top = [u for u in units if u["half"] == "top"]
    if top:
        extents = [(corners(u) @ right).min() for u in top], [(corners(u) @ right).max() for u in top]
        widths = np.asarray(extents[1]) - np.asarray(extents[0])
        gap = gap_frac * float(np.median(widths))
        total = float(widths.sum()) + gap * (len(top) - 1)
        centre = float(np.mean([u["center"] @ right for u in top]))
        cursor = centre - total / 2
        for u, lo, width in zip(top, extents[0], widths, strict=True):
            result[id(u)] = right * (cursor - lo)
            cursor += width + gap
    bottom = [u for u in units if u["half"] == "bottom"]
    if bottom:
        gap = stack_gap = gap_frac * float(np.median([np.ptp(corners(u) @ up) for u in bottom]))
        cell, max_level = knob("BRIEF_EXPLODE_CELL_M", 0.1), knob("BRIEF_EXPLODE_MAX_LEVEL", 256)
        ceiling = float(min((corners(u) @ up).min() for u in top)) - gap if top else np.inf
        placed = []
        for index, u in enumerate(bottom):
            started = time.time()
            u["field"] = height_field(triangles(stage, u["roots"]), up, cell, max_level)
            limits = [0.0, ceiling - float((corners(u) @ up).max())]
            if placed:
                previous = placed[-1]
                limits.append(float(previous["center"] @ up) + previous["shift"] - gap - float(u["center"] @ up))
            for above in placed:
                gap_now = clearance(above["field"], above["shift"], u["field"], 0.0)
                if gap_now is not None:
                    limits.append(gap_now - gap)
            u["shift"] = min(limits)
            result[id(u)] = up * u["shift"]
            placed.append(u)
            print(f"[EXPLODE stack] {index + 1}/{len(bottom)} {u['label']:<28} triangles={u['field']['triangles']} samples={u['field']['samples']} cells={int(u['field']['keys'].size)} shift={u['shift']:.3f} gap={gap:.3f} cell={cell} elapsed_s={time.time() - started:.1f}", flush=True)
    return result, stack_gap


def author_explosion(out: Path, scene: Path, root: str, units: list[dict], full: dict, fractions: list[float], stage: Usd.Stage, fps: float) -> Path:
    """An override layer over the published stage whose prepended translate on each unit carries one time sample per frame, its fraction of the full explosion; a frame is its time code, so moving between frames changes values and never recomposes the stage."""
    layer = Usd.Stage.CreateNew(str(out))
    layer.GetRootLayer().subLayerPaths = [str(scene)]
    UsdGeom.SetStageUpAxis(layer, UsdGeom.GetStageUpAxis(stage))
    UsdGeom.SetStageMetersPerUnit(layer, UsdGeom.GetStageMetersPerUnit(stage))
    layer.SetStartTimeCode(0)
    layer.SetEndTimeCode(len(fractions) - 1)
    layer.SetTimeCodesPerSecond(fps)
    layer.OverridePrim(root)
    for u in units:
        for path in u["roots"]:
            # the move is in world axes; a root's parent may carry its own transform, so the translation is taken into the parent's frame
            parent = UsdGeom.Xformable(stage.GetPrimAtPath(path).GetParent())
            to_parent = np.array(parent.ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse(), dtype=float) if parent else np.eye(4)
            order = [str(op.GetOpName()) for op in UsdGeom.Xformable(stage.GetPrimAtPath(path)).GetOrderedXformOps()]
            # a local opinion in this layer outranks the published layer's own op order
            prim = layer.OverridePrim(path)
            prim.CreateAttribute("xformOpOrder", Sdf.ValueTypeNames.TokenArray, custom=False).Set([f"xformOp:translate:{OP_NAME}", *order])
            attr = prim.CreateAttribute(f"xformOp:translate:{OP_NAME}", Sdf.ValueTypeNames.Double3, custom=False)
            attr.Set(Gf.Vec3d(0.0, 0.0, 0.0))
            for index, fraction in enumerate(fractions):
                attr.Set(Gf.Vec3d(*map(float, (np.asarray(full[id(u)]) * fraction) @ to_parent[:3, :3])), Usd.TimeCode(index))
    layer.SetDefaultPrim(layer.GetPrimAtPath(root))
    layer.GetRootLayer().Save()
    return out


def check_explosion(layer: Path, units: list[dict], full: dict, count: int, still: int, up: np.ndarray, gap: float) -> dict:
    """Recompose the authored layer at the assembled and fully exploded frames: every unit must sit where the plan put it, no pair involving the upper half may overlap in bounds, and every pair in the lower stack must keep at least the gap between its surfaces."""
    stage = Usd.Stage.Open(str(layer))
    if (stage.GetStartTimeCode(), stage.GetEndTimeCode()) != (0, count - 1):
        raise SystemExit(f"{layer} spans time codes {stage.GetStartTimeCode()}..{stage.GetEndTimeCode()}, expected 0..{count - 1}")
    tolerance = knob("BRIEF_EXPLODE_PLACE_TOL_M", 0.01)
    placed = {}
    for frame, fraction in ((0, 0.0), (still, 1.0)):
        cache = UsdGeom.BBoxCache(Usd.TimeCode(frame), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
        for u in units:
            lo, hi = bounds(cache, stage, u["roots"])
            moved = (lo + hi) / 2 - u["center"]
            error = float(np.linalg.norm(moved - full[id(u)] * fraction))
            if error > tolerance:
                raise SystemExit(f"{u['label']} at frame {frame} moved {np.round(moved, 3).tolist()}, planned {np.round(full[id(u)] * fraction, 3).tolist()}")
            if fraction == 1.0:
                placed[u["label"]] = (lo, hi)
    overlaps, clearances = [], []
    for i, a in enumerate(units):
        for b in units[i + 1 :]:
            if a["half"] == "bottom" and b["half"] == "bottom":
                continue
            (alo, ahi), (blo, bhi) = placed[a["label"]], placed[b["label"]]
            depth = np.minimum(ahi, bhi) - np.maximum(alo, blo)
            if (depth > knob("BRIEF_EXPLODE_OVERLAP_TOL_M", 0.02)).all():
                overlaps.append((a["label"], b["label"], np.round(depth, 3).tolist()))
    stack = [u for u in units if u["half"] == "bottom"]
    cell, max_level = knob("BRIEF_EXPLODE_CELL_M", 0.1), knob("BRIEF_EXPLODE_MAX_LEVEL", 256)
    fields = {u["label"]: height_field(triangles(stage, u["roots"], Usd.TimeCode(still)), up, cell, max_level) for u in stack}
    for i, a in enumerate(stack):
        for b in stack[i + 1 :]:
            value = clearance(fields[a["label"]], 0.0, fields[b["label"]], 0.0)
            if value is not None:
                clearances.append({"upper": a["label"], "lower": b["label"], "clearance_m": round(value, 4)})
                if value < gap - tolerance:
                    overlaps.append((a["label"], b["label"], f"surface clearance {value:.3f} m below gap {gap:.3f} m"))
    for u in units:
        lo, hi = placed[u["label"]]
        print(f"[EXPLODE check] {u['half']:<6} {u['label']:<28} exploded up-range={float(min(lo @ up, hi @ up)):.2f}..{float(max(lo @ up, hi @ up)):.2f}", flush=True)
    tightest = min(clearances, key=lambda row: row["clearance_m"]) if clearances else None
    print(f"[EXPLODE check] {layer.name} frames={count} placement ok overlaps={len(overlaps)} stack_pairs_sharing_footprint={len(clearances)} tightest={tightest} gap={gap:.3f}", flush=True)
    if overlaps:
        raise SystemExit(f"exploded units overlap: {overlaps}")
    return {"placement_tolerance_m": tolerance, "bound_overlaps": 0, "stack_gap_m": gap, "stack_clearances": clearances}


def finished_frames(renders: Path, exposure_time_s: float, width: int, height: int, total_spp: int, views: list[dict] | None = None, stage: Path | None = None) -> dict[int, Path]:
    """Sequence frames already rendered at this exposure, fidelity, camera and stage, by frame index, so a rerun resumes instead of recomputing them; a frame from another camera or another lighting stage is not reused."""
    done = {}
    for sidecar in sorted(renders.glob("chunk_*/*.sidecar.json")):
        record = json.loads(sidecar.read_text())
        image = sidecar.with_name(sidecar.name.replace(".sidecar.json", "__rgb.png"))
        index = int(record["view"][1:])
        same_camera = views is None or (index < len(views) and np.allclose(record["position"], views[index]["position"], atol=1e-6) and np.allclose(record["look_at"], views[index]["look_at"], atol=1e-6))
        same_stage = stage is None or record.get("stage") == str(stage)
        if image.is_file() and same_camera and same_stage and (record.get("width"), record.get("height"), record.get("total_spp")) == (width, height, total_spp) and math.isclose(float(record["exposure"]["exposure_time_s"]), exposure_time_s, rel_tol=1e-9):
            done[index] = sidecar.parent
    return done


def project(sidecar: dict, point: np.ndarray) -> tuple[float, float] | None:
    """Pixel of a world point in a captured view, from its sidecar camera (USD row-vector camera-to-world, camera looking down its -Z)."""
    m = np.asarray(sidecar["camera_to_world"], dtype=float)
    rel = np.asarray(point, dtype=float) - m[3, :3]
    x, y, z = rel @ m[0, :3], rel @ m[1, :3], rel @ m[2, :3]
    if z >= 0:
        return None
    k = sidecar["camera_intrinsics"]
    return k["cx"] + k["fx"] * x / -z, k["cy"] - k["fy"] * y / -z


def label_still(image: Path, sidecar: dict, units: list[dict], full: dict, out: Path) -> list[dict]:
    """The exploded still with a leader from every unit and rider to its name in a margin row clear of the telescope, the nearer margin first."""
    from PIL import Image, ImageDraw, ImageFont

    picture = Image.open(image).convert("RGB")
    draw = ImageDraw.Draw(picture)
    width, height = picture.size
    size = int(knob("BRIEF_EXPLODE_LABEL_FRAC", 0.036) * height)
    font_path = knob("BRIEF_EXPLODE_FONT", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    font = ImageFont.truetype(font_path, size)
    rgb = lambda value: tuple(int(value.lstrip("#")[i : i + 2], 16) for i in (0, 2, 4))  # noqa: E731
    accent, ink = rgb(knob("BRIEF_ACCENT", "#76b900")), rgb(knob("BRIEF_LABEL_RGB", "#f0f0f0"))
    placed, rows = {"left": [], "right": []}, []
    for u in units:
        for mark in u["marks"]:
            pixel = project(sidecar, mark["center"] + full[id(u)])
            if pixel is None:
                continue
            side = "left" if pixel[0] < width / 2 else "right"
            placed[side].append(({**mark, "half": u["half"]}, pixel))
    margin = knob("BRIEF_EXPLODE_MARGIN_FRAC", 0.03) * width
    # a name may only sit where its text box clears the rendered telescope by a pad
    subject = np.asarray(picture.convert("L"), dtype=np.uint8) > int(knob("BRIEF_EXPLODE_LABEL_SUBJECT_LEVEL", 6))
    pad = int(knob("BRIEF_EXPLODE_LABEL_PAD_FRAC", 0.4) * size)
    rows_y = np.arange(size, height - size, knob("BRIEF_EXPLODE_LABEL_ROW_STEP", 1.25) * size)
    def assign(side: str, items: list) -> tuple[list, list] | None:
        """Clear rows for one side's names in their vertical order, each as near its part's height as a clear row allows, or None when the side cannot hold them."""
        boxes = []
        for u, _ in items:
            tw = draw.textlength(u["label"], font=font)
            tx = margin if side == "left" else width - margin - tw
            x0, x1 = max(0, int(tx) - pad), min(width, int(tx + tw) + pad)
            boxes.append((tx, tw, [not subject[max(0, int(y - size / 2) - pad) : int(y + size / 2) + pad, x0:x1].any() for y in rows_y]))
        # names keep their vertical order so leaders never cross
        cost = np.full((len(items), len(rows_y)), np.inf)
        back = np.zeros((len(items), len(rows_y)), dtype=int)
        for i, (_, (_px, py)) in enumerate(items):
            best, arg = (0.0, -1) if i == 0 else (np.inf, -1)
            for j in range(len(rows_y)):
                if i and j and cost[i - 1, j - 1] < best:
                    best, arg = cost[i - 1, j - 1], j - 1
                if boxes[i][2][j] and best < np.inf:
                    cost[i, j], back[i, j] = best + abs(rows_y[j] - py), arg
        if not np.isfinite(cost[-1]).any():
            return None
        chosen, j = [], int(np.argmin(cost[-1]))
        for i in range(len(items) - 1, -1, -1):
            chosen.append(j)
            j = back[i, j]
        return boxes, chosen[::-1]

    def leaders(layout: dict) -> list[dict]:
        """Every name's text box and leader: a part inward of the side's elbow column, beyond its longest name, is reached along the name's own row and then straight; a part between the name and the elbow straight from the name's end; a part above or below the name from the name's near edge."""
        drawn = []
        for side, items in placed.items():
            if not items:
                continue
            boxes, chosen = layout[side]
            elbow = max(tx + tw for tx, tw, _ in boxes) + size * 0.6 if side == "left" else min(tx for tx, _, _ in boxes) - size * 0.6
            for item, (tx, tw, _), j in zip(items, boxes, chosen, strict=True):
                ty, (px, py) = float(rows_y[j]), item[1]
                inner, outer = (tx + tw, tx) if side == "left" else (tx, tx + tw)
                sign = 1.0 if side == "left" else -1.0
                anchor = (inner + sign * size * 0.3, ty)
                if sign * (px - elbow) >= 0:
                    path = [anchor, (elbow, ty), (px, py)]
                elif sign * (px - inner) >= size * 0.3:
                    path = [anchor, (px, py)]
                elif min(tx, tx + tw) <= px <= max(tx, tx + tw):
                    path = [(px, ty + (1 if py > ty else -1) * size * 0.75), (px, py)]
                else:
                    path = [(outer - sign * size * 0.3, ty), (px, py)]
                drawn.append({"side": side, "item": item, "tx": tx, "ty": ty, "box": (tx - pad / 2, ty - size / 2 - pad / 2, tx + tw + pad / 2, ty + size / 2 + pad / 2), "path": path})
        return drawn

    def crossing(drawn: list[dict]) -> tuple[dict, dict, str] | None:
        """The first leader that passes through a name's text box or crosses another leader, with the name it meets."""
        t = np.linspace(0.0, 1.0, int(knob("BRIEF_EXPLODE_LEADER_SAMPLES", 400)))
        segments = lambda d: list(zip(d["path"][:-1], d["path"][1:], strict=True))  # noqa: E731
        for a in drawn:
            for b in drawn:
                x0, y0, x1, y1 = b["box"]
                for (sx, sy), (ex, ey) in segments(a):
                    xs, ys = sx + (ex - sx) * t, sy + (ey - sy) * t
                    if ((xs >= x0) & (xs <= x1) & (ys >= y0) & (ys <= y1)).any():
                        return a, b, f"its leader crosses the name {b['item'][0]['label']}"
                if b is a:
                    continue
                for (p, q) in segments(a):
                    for (r, w) in segments(b):
                        d1, d2 = np.cross(np.subtract(q, p), np.subtract(r, p)), np.cross(np.subtract(q, p), np.subtract(w, p))
                        d3, d4 = np.cross(np.subtract(w, r), np.subtract(p, r)), np.cross(np.subtract(w, r), np.subtract(q, r))
                        if d1 * d2 < 0 and d3 * d4 < 0:
                            return a, b, f"its leader crosses the leader of {b['item'][0]['label']}"
        return None

    # names start in their parts' vertical order in the nearer margin; two names that collide in one margin swap their order, a name that collides across margins or after its swap moves to the other margin, and a full margin hands over its name nearest the frame's centre
    for items in placed.values():
        items.sort(key=lambda row: row[1][1])
    moves, limit, swapped = 0, 2 * sum(len(items) for items in placed.values()), set()
    while True:
        layout = {side: assign(side, items) if items else ([], []) for side, items in placed.items()}
        full_sides = [side for side, result in layout.items() if result is None]
        hit = None
        if full_sides:
            side = full_sides[0]
            item = min(placed[side], key=lambda row: abs(row[1][0] - width / 2))
            reason, action = f"the {side} margin has no clear row for every name", "move"
        else:
            drawn = leaders(layout)
            hit = crossing(drawn)
            if hit is None:
                break
            a, b, reason = hit
            side, item = a["side"], a["item"]
            pair = frozenset((a["item"][0]["label"], b["item"][0]["label"]))
            action = "swap" if b["side"] == side and b is not a and pair not in swapped else "move"
        moves += 1
        if moves > limit:
            raise SystemExit(f"labels still collide after {moves - 1} changes at label size {size}px ({reason}); widen the frame or move the camera")
        if action == "swap":
            items = placed[side]
            i, j = items.index(a["item"]), items.index(b["item"])
            items[i], items[j] = items[j], items[i]
            swapped.add(pair)
            print(f"[EXPLODE label] {a['item'][0]['label']} and {b['item'][0]['label']} swap rows in the {side} margin: {reason}", flush=True)
            continue
        other = "right" if side == "left" else "left"
        placed[side].remove(item)
        # a name entering a margin takes its place there by its part's height
        placed[other].append(item)
        placed[other].sort(key=lambda row: row[1][1])
        print(f"[EXPLODE label] {item[0]['label']} moves from the {side} to the {other} margin: {reason}", flush=True)
    for d in drawn:
        (u, (px, py)), tx, ty = d["item"], d["tx"], d["ty"]
        draw.line(d["path"], fill=accent, width=max(2, size // 10), joint="curve")
        draw.ellipse([px - size / 5, py - size / 5, px + size / 5, py + size / 5], fill=accent)
        draw.text((tx, ty - size / 2), u["label"], font=font, fill=ink)
        rows.append({"label": u["label"], "component": u["component"], "half": u["half"], "side": d["side"], "pixel": [round(px, 1), round(py, 1)], "label_xy": [round(tx, 1), round(ty, 1)], "leader": [[round(x, 1), round(y, 1)] for x, y in d["path"]]})
    picture.save(out)
    return rows


def encode(frames: list[Path], out: Path, fps: float) -> None:
    """The frame-locked sequence as H.264 High through NVENC, every frame kept, its bitrate capped for playback and its index at the front for streaming."""
    listing = out.with_suffix(".frames.txt")
    listing.write_text("".join(f"file '{p}'\nduration {1 / fps}\n" for p in frames))
    command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing), "-r", str(fps), "-c:v", knob("BRIEF_VIDEO_CODEC", "h264_nvenc"), "-preset", "p7", "-cq", str(knob("BRIEF_VIDEO_CQ", 18)), "-profile:v", "high", "-maxrate", knob("BRIEF_VIDEO_MAXRATE", "24M"), "-bufsize", knob("BRIEF_VIDEO_BUFSIZE", "48M"), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    print(f"[EXPLODE encode] {' '.join(command)}", flush=True)
    subprocess.run(command, check=True)


def lighting_of(spec_all: dict) -> dict:
    """The configuration's lighting, with its render overrides placed in the registry's environment layer so the capture knobs and their config hash carry them; a configuration without one keeps the clean room."""
    for name, value in spec_all.get("render_knobs", {}).items():
        current = os.environ.setdefault(f"DT_{name}", str(value))
        print(f"[BRIEF knob] DT_{name}={current} ({'configuration' if current == str(value) else 'environment'})", flush=True)
    return spec_all.get("lighting", {"kind": "cleanroom", "radiance": knob("BRIEF_CLEANROOM_RADIANCE", 1000.0)})


def reflection_lights(lighting: dict, spec: dict, units: list[dict], full: dict, camera: dict, stage: Usd.Stage) -> tuple[dict, list[dict]]:
    """The lights for one target, the shared set and the target's own; a light that names a component to reflect off is turned so that component's area-weighted surface, at its fully exploded pose, mirrors it into the camera."""
    lights, records = [], []
    for light in list(lighting.get("lights", [])) + list(spec.get("lights_extra", [])):
        name = light.get("reflect_off")
        if not name:
            lights.append(light)
            continue
        owners = [(u, u["own_roots"]) for u in units if u["component"] == name] + [(u, r["roots"]) for u in units for r in u["riders"] if r["component"] == name]
        if len(owners) != 1:
            raise SystemExit(f"reflect_off {name} must name one unit or rider, found {len(owners)}")
        owner, roots = owners[0]
        tris = triangles(stage, roots) + full[id(owner)]
        eye = np.asarray(camera["position"], dtype=float)
        normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        centroids = tris.mean(axis=1)
        # each face is turned toward the camera; the cross product's length is twice its area, so the sum is area weighted
        normals *= np.sign(np.einsum("ij,ij->i", normals, eye - centroids))[:, None]
        area = np.linalg.norm(normals, axis=1)
        normal = unit(normals.sum(axis=0))
        toward = unit(eye - (centroids * area[:, None]).sum(axis=0) / area.sum())
        direction = 2.0 * float(normal @ toward) * normal - toward
        authored = {k: v for k, v in light.items() if k not in ("reflect_off", "angle_cover")} | {"from_dir": direction.tolist()}
        record = {"component": name, "triangles": int(len(tris)), "normal": normal.tolist(), "toward_camera": toward.tolist(), "from_dir": direction.tolist(), "incidence_deg": round(math.degrees(math.acos(max(-1.0, min(1.0, float(normal @ toward))))), 2)}
        if "angle_cover" in light:
            # a curved mirror turns its reflections by twice its normals' spread, so the light's diameter covers that spread on both sides for the named share of the surface
            deviation = np.degrees(np.arccos(np.clip((normals / area[:, None]) @ normal, -1.0, 1.0)))
            order = np.argsort(deviation)
            spread = float(deviation[order][min(len(order) - 1, int(np.searchsorted(np.cumsum(area[order]) / area.sum(), float(light["angle_cover"]))))])
            authored["angle_deg"] = 4.0 * spread
            record |= {"angle_cover": light["angle_cover"], "normal_spread_deg": round(spread, 3), "angle_deg": round(4.0 * spread, 3)}
        lights.append(authored)
        records.append(record)
    return {**lighting, "lights": lights}, records


def lit_views(lighting: dict, views: list[dict], variant_of) -> list[dict]:
    """Views that select their camera-light variant; the clean room needs no selection."""
    if lighting["kind"] != "camera":
        return views
    return [{**view, "auxiliary_variants": [{"prim": LIGHTS_PRIM, "set": LIGHTS_VARIANT_SET, "selection": variant_of(view)}]} for view in views]


def render_knobs(target: str) -> tuple[dict, dict, str]:
    """The capture knobs for one target through the same registry layers as the release comparison renders."""
    layers = [PACKAGE / "config/common/pipeline.yaml", PACKAGE / "config/experiments/appearance_audit_v1.yaml", PACKAGE / f"config/targets/{target}/target.yaml", PACKAGE / "config/experiments/lookdev_review_v1.yaml"]
    K = config.Registry("lookdev_review_v1", layers)
    knobs = {name: K(name, default, cast) if cast else K(name, default) for name, default, cast in (
        ("KIT_EXPERIENCE", "/isaac-sim/apps/isaacsim.exp.base.kit", None), ("RENDER_DENOISER", True, config.as_bool), ("KIT_WARMUP_STEPS", 2, int),
        ("EXPOSURE_LADDER", "2.0,2e-9,1", None), ("EXPOSURE_LADDER_SPP", 32, int), ("EXPOSURE_BAND_LOW", 0.05, float), ("EXPOSURE_BAND_HIGH", 0.90, float),
        ("EXPOSURE_TARGET_MEDIAN", 0.2121, float), ("EXPOSURE_CLIPPED_MAX", 0.25, float), ("EXPOSURE_SUBJECT_MIN_FRACTION", 0.02, float),
        ("EXPOSURE_DEPTH_BACKGROUND_FACTOR", 3.0, float), ("EXPOSURE_PROBE_STOPS", 2.0, float), ("EXPOSURE_SETTLE_STEPS", 1, int), ("EXPOSURE_TONEMAP_OP", 1, int),
        ("EXPOSURE_FILM_ISO", 100.0, float), ("EXPOSURE_F_NUMBER", 5.0, float), ("EXPOSURE_RESPONSIVITY", 1.0, float), ("EXPOSURE_SRGB_TO_GAMMA", True, config.as_bool))}
    gates = {"timeout_s": K("LOOKDEV_RENDER_TIMEOUT_S", 3600.0, float), "require_semantic_classes": K("REQUIRE_SEMANTIC_CLASSES", 2, int), "max_unlabelled_fraction": K("MAX_UNLABELLED_FRACTION", 0.01, float)}
    K.freeze()
    return knobs, gates, K.config_hash


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--targets", default="jwst,roman")
    parser.add_argument("--config", type=Path, default=PACKAGE / "config/brief/explode_v1.json")
    parser.add_argument("--out-dir", type=Path, required=True, help="the allocated attempt's outputs directory")
    parser.add_argument("--plan-only", action="store_true", help="author the layers and check the explosion without rendering")
    parser.add_argument("--probe", type=int, default=0, help="render only this many evenly spaced sequence frames per target, split across the workers, and write the throughput record for the worker ladder")
    args = parser.parse_args()
    started = time.time()
    spec_all = json.loads(args.config.read_text())
    width, height = knob("BRIEF_STILL_WIDTH", 3840), knob("BRIEF_STILL_HEIGHT", 2160)
    total_spp = knob("BRIEF_EXPLODE_TOTAL_SPP", 64)
    frames = knob("BRIEF_EXPLODE_FRAMES", 120)
    hold = knob("BRIEF_EXPLODE_HOLD_FRAMES", 48)
    fps = knob("BRIEF_VIDEO_FPS", 30.0)
    gap_frac = knob("BRIEF_EXPLODE_GAP_FRAC", 0.3)
    focal_mm, aperture_mm, fill = knob("BRIEF_FOCAL_MM", 35.0), knob("BRIEF_APERTURE_MM", 20.955), knob("BRIEF_EXPLODE_FILL", 0.92)
    lighting = lighting_of(spec_all)
    print(f"[EXPLODE] lighting kind={lighting['kind']} lights={len(lighting.get('lights', []))} stars={bool(lighting.get('stars'))}", flush=True)
    print(f"[EXPLODE] start targets={args.targets} {width}x{height} spp={total_spp} frames={frames}+hold {hold} fps={fps} gap_frac={gap_frac} focal_mm={focal_mm} fill={fill} job={os.environ.get('SLURM_JOB_ID', 'absent')}", flush=True)
    # the fraction eases in and out so the motion starts and stops at rest; hold and assemble reuse these poses in the video
    fractions = [0.5 - 0.5 * math.cos(math.pi * i / (frames - 1)) for i in range(frames)]
    sequence = list(range(frames)) + [frames - 1] * hold + list(range(frames - 1, -1, -1))
    plans = {}
    for target in args.targets.split(","):
        spec = spec_all["targets"][target]
        out = args.out_dir / target
        (out / "usd").mkdir(parents=True, exist_ok=True)
        scene, root = Path(spec["scene"]), spec["root"]
        knobs, gates, config_hash = render_knobs(target)
        stage = Usd.Stage.Open(str(scene))
        contract = yaml.safe_load(Path(spec["contract"]).read_text())
        up, view_dir = unit(spec["up"]), unit(spec["view"])
        right = unit(np.cross(-view_dir, up))
        units = component_units(stage, contract, spec)
        full, stack_gap = offsets(units, stage, up, right, gap_frac)
        # a unit's leader points at its own parts, and each rider's leader at the rider
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
        for u in units:
            u["marks"] = [{"label": item["label"], "component": item["component"], "center": sum(bounds(cache, stage, roots)) / 2} for item, roots in [(u, u["own_roots"])] + [(r, r["roots"]) for r in u["riders"]]]
        for u in units:
            along_up, along_right = corners(u) @ up, corners(u) @ right
            print(f"[EXPLODE unit] {target} {u['half']:<6} {u['label']:<28} roots={len(u['roots'])} centre={np.round(u['center'], 2).tolist()} up_extent={np.ptp(along_up):.2f} right_extent={np.ptp(along_right):.2f} offset={np.round(full[id(u)], 2).tolist()}", flush=True)
        # the frame holds every unit at rest and fully separated, each less the set share of its own area at each end of every axis, so no unit leaves the frame and a thin boom does not set the distance
        unit_bounds = []
        for u in units:
            tris = triangles(stage, u["roots"])
            unit_bounds += [surface_bounds(tris), surface_bounds(tris + full[id(u)])]
        lo, hi = np.min([b[0] for b in unit_bounds], axis=0), np.max([b[1] for b in unit_bounds], axis=0)
        box_lo = np.min([np.minimum(u["min"], u["min"] + full[id(u)]) for u in units], axis=0)
        box_hi = np.max([np.maximum(u["max"], u["max"] + full[id(u)]) for u in units], axis=0)
        print(f"[EXPLODE frame] {target} surface_extent={np.round(hi - lo, 2).tolist()} box_extent={np.round(box_hi - box_lo, 2).tolist()} percentile={knob('BRIEF_FRAME_PERCENTILE', 0.5)}", flush=True)
        exploded = author_explosion(out / "usd" / f"{target}_explode.usda", scene, root, units, full, fractions, stage, fps)
        # a target whose exploded layout is not the default frame shape names its own frame in pixels
        tw, th = (int(v) for v in spec.get("frame_px", [width, height]))
        camera = fitted_view("explode", view_dir.tolist(), lo, hi, focal_mm=focal_mm, aperture_mm=aperture_mm, aspect=tw / th, fill=fill, up=up)
        target_lighting, reflections = reflection_lights(lighting, spec, units, full, camera, stage)
        # the lit stage is named by what it renders, so frames cached against other lights or another layout are never reused
        digest = hashlib.sha256(json.dumps({"lighting": target_lighting, "offsets": {u["label"]: np.round(full[id(u)], 4).tolist() for u in units}}, sort_keys=True, default=float).encode()).hexdigest()[:10]
        # every frame shares one camera, so one camera-light variant serves the whole sequence
        lit, lights_off = author_scene(out / "usd" / f"{target}_explode_{lighting['kind']}_{digest}.usda", exploded, root, target_lighting, [{"name": "explode", "position": camera["position"], "look_at": camera["look_at"]}], up)
        print(f"[EXPLODE lighting] {target} stage={Path(lit).name} lights={len(target_lighting.get('lights', []))} reflections={reflections}", flush=True)
        views = []
        for index in range(len(fractions)):
            item = {k: v for k, v in camera.items() if k != "distance_m"}
            item["name"] = f"f{index:04d}"
            item["time_code"] = float(index)
            views.append(item)
        views = lit_views(lighting, views, lambda _view: "explode")
        base = {"stage_path": lit, "width": tw, "height": th, "total_spp": total_spp, "knobs": knobs, "annotators": "rgb,semantic_segmentation", "cache": None, **gates}
        plans[target] = {"spec": spec, "units": units, "full": full, "camera": camera, "lights_off": lights_off, "lighting": target_lighting, "reflections": reflections, "still": frames - 1, "exploded_layer": str(exploded), "out": out, "config_hash": config_hash, "stack_gap": stack_gap, "views": views, "base": base, "ladder_max_s": float(str(knobs["EXPOSURE_LADDER"]).split(",")[0])}
    for plan in plans.values():
        plan["check"] = check_explosion(Path(plan["exploded_layer"]), plan["units"], plan["full"], len(fractions), frames - 1, unit(plan["spec"]["up"]), plan["stack_gap"])
    if args.plan_only:
        print(f"[EXPLODE] plan only, no render; elapsed_s={time.time() - started:.1f}", flush=True)
        return 0
    # the fully exploded still fits the exposure once per target; every sequence frame then renders at that exposure so the animation cannot flicker
    calibration, reused = {}, {}
    for target, plan in plans.items():
        still = plan["views"][plan["still"]]
        report_path = plan["out"] / "renders" / "still" / "capture_report.json"
        if report_path.is_file():
            report = json.loads(report_path.read_text())
            rendered = json.loads((report_path.parent / "views.json").read_text()) if (report_path.parent / "views.json").is_file() else []
            same_camera = len(rendered) == 1 and np.allclose(rendered[0]["position"], still["position"], atol=1e-6) and np.allclose(rendered[0]["look_at"], still["look_at"], atol=1e-6)
            same = same_camera and report.get("status") == "MEASURED" and report.get("stage") == str(plan["base"]["stage_path"]) and (report.get("width"), report.get("height"), report.get("total_spp")) == (plan["base"]["width"], plan["base"]["height"], total_spp) and report["exposure"]["mode"] == "ladder"
            age_s = time.time() - report_path.stat().st_mtime
            if same:
                print(f"[EXPLODE cache hit] {target} still {report_path} age_s={age_s:.0f} saved_s={report['elapsed_s']:.1f}", flush=True)
                reused[target] = report_path.parent
                continue
            print(f"[EXPLODE cache miss] {target} still {report_path} differs (status={report.get('status')} stage={report.get('stage')} size={report.get('width')}x{report.get('height')} spp={report.get('total_spp')}); re-rendering", flush=True)
        calibration[target] = {**plan["base"], "annotators": "rgb,distance_to_camera,semantic_segmentation", "cache_family": f"explode_{target}", "name": f"explode_{target}_still", "views": [still], "out_dir": plan["out"] / "renders" / "still", "log_path": plan["out"] / "capture_still.log",
                               "exposure_mode": "ladder", "exposure_time_s": plan["ladder_max_s"], "exposure_scope": "set", "calibration_view": still["name"]}
    print(f"[EXPLODE calibrate] {len(calibration)} still captures with the exposure ladder, {len(reused)} reused", flush=True)
    results = renderstage.capture_many(calibration, workers=len(calibration)) if calibration else {}
    failed = {n: r.reason for n, r in results.items() if not r.ok}
    if failed:
        raise SystemExit(f"explode still captures failed: {failed}")
    still_dirs = {**reused, **{n: r.out_dir for n, r in results.items()}}
    for target, plan in plans.items():
        report = json.loads((still_dirs[target] / "capture_report.json").read_text())
        if report.get("status") != "MEASURED":
            raise SystemExit(f"{target} still capture report status {report.get('status')}")
        plan["exposure_time_s"] = float(report["exposure"]["base"]["exposure_time_s"])
        plan["frame_dir"] = {plan["still"]: still_dirs[target]}
        print(f"[EXPLODE calibrate] {target} exposure_time_s={plan['exposure_time_s']} elapsed_s={report['elapsed_s']:.1f} peak_process_mib={report['memory_peak'].get('peak_process_mib')}", flush=True)
    per_target = knob("BRIEF_EXPLODE_WORKERS_PER_TARGET", 1)
    sequence_requests, stamp = {}, datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    for target, plan in plans.items():
        done = {} if args.probe else finished_frames(plan["out"] / "renders", plan["exposure_time_s"], plan["base"]["width"], plan["base"]["height"], total_spp, plan["views"], plan["base"]["stage_path"])
        plan["frame_dir"].update(done)
        indices = [i for i in range(len(fractions)) if i != plan["still"] and i not in done]
        print(f"[EXPLODE resume] {target} finished={len(done)} remaining={len(indices)} of {len(fractions) - 1} sequence frames", flush=True)
        if not indices:
            continue
        if args.probe:
            # every ladder point renders the same evenly spaced frames, split across its workers, so points differ only in worker count
            indices = [indices[int(i)] for i in np.linspace(0, len(indices) - 1, args.probe).round().astype(int)]
        for chunk, part in enumerate(np.array_split(np.asarray(indices), min(per_target, len(indices)))):
            part = part.tolist()
            folder = (plan["out"] / f"probe_w{per_target}" if args.probe else plan["out"] / "renders") / f"chunk_{stamp}_{chunk:02d}"
            sequence_requests[f"{target}__{chunk:02d}"] = {**plan["base"], "name": f"explode_{target}_{chunk:02d}", "views": [plan["views"][i] for i in part], "out_dir": folder, "log_path": folder.with_suffix(".log"),
                                                         "exposure_mode": "fixed", "exposure_time_s": plan["exposure_time_s"], "exposure_scope": "set", "calibration_view": None, "frames": part, "target": target,
                                                         # the still's capture ran the exposure probe at this exposure on this stage; each sequence process reuses that verdict
                                                         "extra_flags": ["--no-exposure-probe"], "cache_family": f"explode_{target}"}
    print(f"[EXPLODE sequence] processes={len(sequence_requests)} workers_per_target={per_target} frames={sum(len(r['frames']) for r in sequence_requests.values())} probe={args.probe}", flush=True)
    phase_started = time.time()
    results = {} if not sequence_requests else renderstage.capture_many({n: {k: v for k, v in r.items() if k not in ("frames", "target")} for n, r in sequence_requests.items()}, workers=len(sequence_requests))
    phase_s = time.time() - phase_started
    failed = {n: r.reason for n, r in results.items() if not r.ok}
    if failed:
        raise SystemExit(f"explode sequence captures failed: {failed}")
    rows = []
    for name, request in sequence_requests.items():
        report = json.loads((results[name].out_dir / "capture_report.json").read_text())
        times = [json.loads((results[name].out_dir / f"f{i:04d}.sidecar.json").read_text())["timing"]["view_total_s"] for i in request["frames"]]
        steady = times[1:] or times
        rows.append({"process": name, "target": request["target"], "frame_px": [plans[request["target"]]["base"]["width"], plans[request["target"]]["base"]["height"]], "frames": len(times), "elapsed_s": report["elapsed_s"], "first_frame_s": times[0], "steady_s_per_frame": float(np.mean(steady)), "steady_frames": len(times) - 1, "steady_s_total": float(np.sum(times[1:])), "peak_process_mib": report["memory_peak"].get("peak_process_mib"), "peak_device_used_mib": report["memory_peak"].get("peak_device_used_mib")})
        for i in request["frames"]:
            plans[request["target"]]["frame_dir"][i] = results[name].out_dir
        print(f"[EXPLODE sequence] {name} frames={len(times)} elapsed_s={report['elapsed_s']:.1f} first_frame_s={times[0]:.1f} steady_s_per_frame={rows[-1]['steady_s_per_frame']:.2f} peak_process_mib={rows[-1]['peak_process_mib']}", flush=True)
    # frames resumed from an earlier run keep that run's measurement, read from the chunks that rendered them
    fresh = {results[name].out_dir for name in sequence_requests}
    for folder in sorted({d for plan in plans.values() for i, d in plan["frame_dir"].items() if i != plan["still"]} - fresh):
        times = [json.loads(p.read_text())["timing"]["view_total_s"] for p in sorted(folder.glob("f*.sidecar.json"))]
        # a chunk whose run was cancelled after its frames were written has no report; its frames' own timings stand for its elapsed time
        report = json.loads((folder / "capture_report.json").read_text()) if (folder / "capture_report.json").is_file() else {"elapsed_s": float(np.sum(times)), "report": "absent: the run was cancelled before its report"}
        steady = times[1:] or times
        target_of = next(t for t, plan in plans.items() if folder.is_relative_to(plan["out"]))
        rows.append({"process": folder.name, "target": target_of, "frame_px": [plans[target_of]["base"]["width"], plans[target_of]["base"]["height"]], "frames": len(times), "elapsed_s": report["elapsed_s"], "first_frame_s": times[0], "steady_s_per_frame": float(np.mean(steady)), "steady_frames": len(times) - 1, "steady_s_total": float(np.sum(times[1:])), "peak_process_mib": report.get("memory_peak", {}).get("peak_process_mib"), "peak_device_used_mib": report.get("memory_peak", {}).get("peak_device_used_mib"), "resumed_from": str(folder), "report": report.get("report", "present")})
        phase_s = max(phase_s, float(report["elapsed_s"]))
        print(f"[EXPLODE sequence] resumed {folder} frames={len(times)} elapsed_s={report['elapsed_s']:.1f} steady_s_per_frame={rows[-1]['steady_s_per_frame']:.2f}", flush=True)
    # steady frames over the slowest process's steady time: the makespan that sets the phase's wall clock, each process's first frame excluded as warm-up
    throughput = sum(row["steady_frames"] for row in rows) / max(row["steady_s_total"] for row in rows) if rows and max(row["steady_s_total"] for row in rows) > 0 else 0.0
    measurement = {"workers_per_target": per_target, "processes": len(rows), "resumed_processes": sum("resumed_from" in row for row in rows), "phase_wall_s": round(phase_s, 1), "steady_frames_per_s": round(throughput, 4), "frame_px": {t: [plan["base"]["width"], plan["base"]["height"]] for t, plan in plans.items()}, "total_spp": total_spp, "rows": rows, "slurm_job": os.environ.get("SLURM_JOB_ID", "absent")}
    print(f"[EXPLODE sequence] workers_per_target={per_target} processes={len(rows)} steady_frames_per_s={throughput:.4f} phase_wall_s={phase_s:.1f}", flush=True)
    if args.probe:
        target_file = args.out_dir / f"probe_w{per_target}.json"
        target_file.write_text(json.dumps(measurement, indent=1) + "\n")
        print(f"[EXPLODE probe] wrote {target_file}", flush=True)
        return 0
    for target, plan in plans.items():
        still_dir = plan["frame_dir"][plan["still"]]
        still_name = f"f{plan['still']:04d}"
        still_sidecar = json.loads((still_dir / f"{still_name}.sidecar.json").read_text())
        labelled = plan["out"] / f"{target}_exploded_labelled.png"
        labels = label_still(still_dir / f"{still_name}__rgb.png", still_sidecar, plan["units"], plan["full"], labelled)
        frames_png = [plan["frame_dir"][i] / f"f{i:04d}__rgb.png" for i in sequence]
        video = plan["out"] / f"{target}_explode_assemble.mp4"
        encode(frames_png, video, fps)
        sidecar = {
            "schema": "brief-explode-still-v1", "target": target, "built_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), "slurm_job": os.environ.get("SLURM_JOB_ID", "absent"),
            "scene": plan["spec"]["scene"], "contract": plan["spec"]["contract"], "exploded_layer": plan["exploded_layer"], "lighting": {**plan["lighting"], "scene_lights_off": plan["lights_off"]}, "reflection_lights": plan["reflections"],
            "up": plan["spec"]["up"], "view": plan["spec"]["view"], "camera": dict(plan["camera"]), "renderer": still_sidecar.get("renderer"), "total_spp": still_sidecar.get("total_spp"),
            "denoiser": still_sidecar.get("denoiser"), "exposure": still_sidecar.get("exposure"), "sequence_exposure_time_s": plan["exposure_time_s"], "sequence_exposure_probe": "reused from the still's capture report", "width": plan["base"]["width"], "height": plan["base"]["height"], "gap_frac": gap_frac, "config_hash": plan["config_hash"],
            "units": [{"order": i, "component": u["component"], "half": u["half"], "label": u["label"], "roots": u["roots"], "riders": [r["component"] for r in u["riders"]], "offset_m": np.round(plan["full"][id(u)], 4).tolist()} for i, u in enumerate(plan["units"])],
            "check": plan["check"], "labels": labels, "still": {"render": str(still_dir / f"{still_name}__rgb.png"), "labelled": str(labelled), "sha256": hashlib.sha256(labelled.read_bytes()).hexdigest()},
            "animation": {"rendered_frames": len(fractions), "video_frames": len(sequence), "explode_frames": frames, "hold_frames": hold, "fps": fps, "video": str(video), "sha256": hashlib.sha256(video.read_bytes()).hexdigest()},
            "throughput": measurement,
        }
        (plan["out"] / f"{target}_exploded.sidecar.json").write_text(json.dumps(sidecar, indent=1, default=float) + "\n")
        print(f"[EXPLODE done] {target} still={labelled} video={video} rendered={len(fractions)} video_frames={len(sequence)} units={len(plan['units'])}", flush=True)
    print(f"[EXPLODE] finished elapsed_s={time.time() - started:.1f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
