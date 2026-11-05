"""Measure published reference dimensions on the composed stage and score every entry for the scale gate."""
from __future__ import annotations

import numpy as np  # box arithmetic, ranking and medians
from pxr import Usd, UsdGeom  # stage traversal and world-space bounds

SCHEMA = 2
MEASURES = ("extent_rank", "axis_extent", "bracket")
AXES = {"X": 0, "Y": 1, "Z": 2}
REQUIRED_FIELDS = ("value", "units", "component", "measure", "frame", "published_state", "model_state", "source_url", "source_quote", "retrieved_at_utc")


def component_members(stage: Usd.Stage, component: str, roots: dict[str, str], *, exclude_names: tuple[str, ...] = ()) -> list[Usd.Prim]:
    """Return the active child prims a named component claims on the composed stage."""
    path = roots.get(component, "")
    root = stage.GetPrimAtPath(path) if path else None
    if root is None or not root.IsValid():
        return []
    return [child for child in root.GetChildren() if child.IsActive() and child.GetName() not in exclude_names]


def union_box(members: list[Usd.Prim], bbox_cache: UsdGeom.BBoxCache) -> tuple[np.ndarray, np.ndarray] | None:
    """Return the world axis-aligned (low, high) union over the members, or None when every bound is empty."""
    lows, highs = [], []
    for member in members:
        box = bbox_cache.ComputeWorldBound(member).ComputeAlignedRange()
        if box.IsEmpty():
            continue
        lows.append(np.array([box.GetMin()[i] for i in range(3)], dtype=np.float64))
        highs.append(np.array([box.GetMax()[i] for i in range(3)], dtype=np.float64))
    if not lows:
        return None
    return np.min(lows, axis=0), np.max(highs, axis=0)


def ranked_axis(low: np.ndarray, high: np.ndarray, rank: int) -> tuple[float, int]:
    """Return (extent_m, world_axis_index) of the rank-th longest side of a box, rank 0 the longest."""
    sizes = high - low
    order = np.argsort(sizes)[::-1]
    axis = int(order[int(rank)])
    return float(sizes[axis]), axis


def axis_segment(low: np.ndarray, high: np.ndarray, axis: int) -> list[list[float]]:
    """Return the endpoint pair spanning a box along one world axis through the box centre."""
    centre = (low + high) / 2.0
    a, b = centre.copy(), centre.copy()
    a[axis], b[axis] = low[axis], high[axis]
    return [a.tolist(), b.tolist()]


def measure_reference(stage: Usd.Stage, name: str, spec: dict, *, roots: dict[str, str], bbox_cache: UsdGeom.BBoxCache, tolerance: float, exclude_names: tuple[str, ...] = ()) -> tuple[dict, list[dict]]:
    """Measure one v2 reference entry, returning the scored row and the endpoint segments behind the number."""
    missing = [field for field in REQUIRED_FIELDS if not spec.get(field)]
    if missing:
        raise ValueError(f"reference {name} is missing the v2 fields {missing}")
    measure = str(spec["measure"])
    if measure not in MEASURES:
        raise ValueError(f"reference {name} declares measure {measure!r}, not one of {MEASURES}")
    members = component_members(stage, str(spec["component"]), roots, exclude_names=exclude_names)
    published = float(spec["value"])
    deviation = dict(spec.get("model_deviation") or {})
    if deviation and not (deviation.get("expected_m") and deviation.get("explanation")):
        raise ValueError(f"reference {name} declares a model_deviation without expected_m and explanation")
    expected = float(deviation.get("expected_m", published))
    row = {
        "reference": name, "measure": measure, "published_m": published, "expected_m": expected, "deviation_explained": bool(deviation),
        "frame": str(spec["frame"]), "published_state": str(spec["published_state"]), "model_state": str(spec["model_state"]), "members": len(members),
        "measured_m": float("nan"), "measured_low_m": float("nan"), "measured_high_m": float("nan"), "ratio_published": float("nan"), "ratio_expected": float("nan"), "within_tolerance": False, "axis": "",
    }
    bounds = union_box(members, bbox_cache) if members else None
    if bounds is None:
        return row, []
    low, high = bounds
    axis_names = {index: axis for axis, index in AXES.items()}
    segments: list[dict] = []
    if measure == "bracket":
        low_m, low_axis = ranked_axis(low, high, int(spec["bracket"]["lower_rank"]))
        high_m, high_axis = ranked_axis(low, high, int(spec["bracket"]["upper_rank"]))
        row.update(measured_low_m=low_m, measured_high_m=high_m, axis=f"{axis_names[low_axis]}..{axis_names[high_axis]}")
        row["within_tolerance"] = bool(low_m * (1.0 - tolerance) <= expected <= high_m * (1.0 + tolerance))
        segments = [
            {"role": "bracket_low", "measured_m": low_m, "points": axis_segment(low, high, low_axis)},
            {"role": "bracket_high", "measured_m": high_m, "points": axis_segment(low, high, high_axis)},
        ]
        return row, segments
    if measure == "axis_extent":
        axis = AXES[str(spec["axis"]).upper()]
        measured = float((high - low)[axis])
    elif str(spec.get("statistic", "whole")) == "median_member":
        per_member = []
        for member in members:
            member_bounds = union_box([member], bbox_cache)
            if member_bounds is None:
                continue
            extent_m, member_axis = ranked_axis(*member_bounds, int(spec["axis_rank"]))
            per_member.append((extent_m, member_axis, member_bounds))
        if not per_member:
            return row, []
        values = np.array([entry[0] for entry in per_member])
        measured = float(np.median(values))
        extent_m, axis, member_bounds = per_member[int(np.argmin(np.abs(values - measured)))]
        low, high = member_bounds
    else:
        measured, axis = ranked_axis(low, high, int(spec["axis_rank"]))
    row.update(measured_m=measured, measured_low_m=measured, measured_high_m=measured, axis=axis_names[axis], ratio_published=measured / published, ratio_expected=measured / expected)
    row["within_tolerance"] = bool(abs(row["ratio_expected"] - 1.0) <= tolerance)
    segments = [{"role": "extent", "measured_m": measured, "points": axis_segment(low, high, axis)}]
    return row, segments


def measure_all(stage: Usd.Stage, references: dict[str, dict], *, roots: dict[str, str], tolerance: float, exclude_names: tuple[str, ...] = (), purposes: tuple[str, ...] = (UsdGeom.Tokens.default_,)) -> tuple[list[dict], dict[str, list[dict]]]:
    """Measure every v2 reference on the stage, returning the scored rows and the endpoint segments per reference."""
    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), list(purposes))
    rows, segments = [], {}
    for name, spec in references.items():
        row, reference_segments = measure_reference(stage, name, spec, roots=roots, bbox_cache=bbox_cache, tolerance=tolerance, exclude_names=exclude_names)
        rows.append(row)
        segments[name] = reference_segments
    return rows, segments


def best_fit_scale(rows: list[dict]) -> float:
    """Return the geometric-mean measured/published ratio over undeviated extent measurements, the uniform scale the asset sits at."""
    ratios = [row["ratio_published"] for row in rows if row["measure"] != "bracket" and not row["deviation_explained"] and np.isfinite(row["ratio_published"]) and row["ratio_published"] > 0]
    return float(np.exp(np.mean(np.log(ratios)))) if ratios else float("nan")
