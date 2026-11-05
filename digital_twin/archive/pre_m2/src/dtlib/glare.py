"""Glare consistency from the release renders' real masks: per-class highlight statistics, the gold-to-aluminium reflectance ratio check, and the review record.

Display values are read from the eight-bit rgb as Rec. 709 luma. A linear-light mean is only meaningful when the
render was tonemapped with the Linear operator, because then the inverse sRGB transfer recovers a value proportional
to scene radiance; under any other operator `mean_linear` is None and the ratio check reports `within_tol` None
rather than comparing curve-shaped numbers against a reflectance ratio.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from programs.imagestats import CLIP_LEVEL, LUMA_WEIGHTS, flatten_alpha

RECORD_SCHEMA = "glare_review_record_v1"
LINEARISE_MODES = ("srgb", "none")
CLASS_STAT_KEYS = ("class", "pixels", "mean_display", "mean_linear", "p99", "clipped_fraction", "highlight_fraction")


def srgb_to_linear(display: np.ndarray) -> np.ndarray:
    """Inverse sRGB transfer (IEC 61966-2-1) on display values in [0, 1]."""
    values = np.asarray(display, dtype=np.float64)
    return np.where(values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4)


def _label_of(entry: Any) -> str:
    if isinstance(entry, dict):
        if "class" not in entry:
            raise KeyError(f"idToLabels entry {entry!r} carries no 'class'")
        return str(entry["class"])
    return str(entry)


def class_highlight_stats(
    rgb_u8: np.ndarray,
    semantic_ids: np.ndarray,
    id_to_labels: dict[Any, Any],
    *,
    highlight_level: float = 0.9,
    clip_level: float = CLIP_LEVEL,
    linearise: str = "srgb",
    linear_valid: bool,
) -> list[dict[str, Any]]:
    """Per-class display luma statistics over the semantic mask; `mean_linear` is filled only when the caller asserts the render is linear."""
    if linearise not in LINEARISE_MODES:
        raise ValueError(f"linearise must be one of {LINEARISE_MODES}, got {linearise!r}")
    if not (0.0 < highlight_level <= 1.0) or not (0.0 < clip_level <= 1.0):
        raise ValueError(f"highlight_level and clip_level must be in (0, 1], got {highlight_level} and {clip_level}")
    rgb = flatten_alpha(np.asarray(rgb_u8)).astype(np.float64) / 255.0
    ids = np.asarray(semantic_ids)
    if ids.ndim == 3:
        ids = ids[..., 0]
    if ids.shape != rgb.shape[:2]:
        raise ValueError(f"semantic ids {ids.shape} and rgb {rgb.shape[:2]} disagree in size")
    display_luma = rgb[..., 0] * LUMA_WEIGHTS[0] + rgb[..., 1] * LUMA_WEIGHTS[1] + rgb[..., 2] * LUMA_WEIGHTS[2]
    linear_rgb = srgb_to_linear(rgb) if linearise == "srgb" else rgb
    linear_luma = linear_rgb[..., 0] * LUMA_WEIGHTS[0] + linear_rgb[..., 1] * LUMA_WEIGHTS[1] + linear_rgb[..., 2] * LUMA_WEIGHTS[2]
    any_clipped = (rgb >= clip_level).any(axis=2)
    lookup = {int(key): _label_of(value) for key, value in id_to_labels.items()}
    present = [int(i) for i in np.unique(ids).tolist()]
    unknown = [i for i in present if i not in lookup]
    if unknown:
        raise ValueError(f"semantic ids {unknown} are present in the mask but absent from id_to_labels ({sorted(lookup)})")
    by_class: dict[str, np.ndarray] = {}
    for ident in present:
        label = lookup[ident]
        mask = ids == ident
        by_class[label] = (by_class[label] | mask) if label in by_class else mask
    stats: list[dict[str, Any]] = []
    for label in sorted(by_class):
        mask = by_class[label]
        pixels = int(mask.sum())
        display_values = display_luma[mask]
        stats.append(
            {
                "class": label,
                "pixels": pixels,
                "mean_display": float(display_values.mean()),
                "mean_linear": float(linear_luma[mask].mean()) if linear_valid else None,
                "p99": float(np.percentile(display_values, 99)),
                "clipped_fraction": float(any_clipped[mask].mean()),
                "highlight_fraction": float((display_values >= highlight_level).mean()),
            }
        )
    return stats


def reflectance_ratio_check(
    stats: list[dict[str, Any]],
    groups: dict[str, list[str]],
    expected_ratio: float,
    *,
    tolerance_stops: float,
) -> dict[str, Any]:
    """Pixel-weighted mean_linear ratio of the first group over the second, compared with the expected ratio within tolerance_stops; None when a mean is unavailable."""
    if len(groups) != 2:
        raise ValueError(f"groups must name exactly a numerator and a denominator group, got {list(groups)}")
    if expected_ratio <= 0.0 or tolerance_stops <= 0.0:
        raise ValueError(f"expected_ratio and tolerance_stops must be positive, got {expected_ratio} and {tolerance_stops}")
    numerator_name, denominator_name = list(groups)
    group_pixels: dict[str, int] = {}
    group_sum: dict[str, float | None] = {}
    for name, classes in groups.items():
        members = [row for row in stats if row["class"] in classes]
        pixels = sum(int(row["pixels"]) for row in members)
        group_pixels[name] = pixels
        if pixels == 0 or any(row["mean_linear"] is None for row in members):
            group_sum[name] = None
        else:
            group_sum[name] = float(sum(float(row["mean_linear"]) * int(row["pixels"]) for row in members))
    reason = None
    measured = None
    for name in (numerator_name, denominator_name):
        if group_pixels[name] == 0:
            reason = f"group {name!r} has no pixels in classes {groups[name]}"
        elif group_sum[name] is None:
            reason = f"group {name!r} has no linear mean (render not tonemapped linearly)"
    if reason is None:
        numerator = group_sum[numerator_name] / group_pixels[numerator_name]
        denominator = group_sum[denominator_name] / group_pixels[denominator_name]
        if denominator <= 0.0:
            reason = f"group {denominator_name!r} linear mean is {denominator}, ratio undefined"
        else:
            measured = numerator / denominator
    log2_error = None if measured is None or measured <= 0.0 else math.log2(measured / expected_ratio)
    within = None if log2_error is None else bool(abs(log2_error) <= tolerance_stops)
    return {
        "numerator": numerator_name,
        "denominator": denominator_name,
        "measured": measured,
        "expected": float(expected_ratio),
        "log2_error": log2_error,
        "tolerance_stops": float(tolerance_stops),
        "within_tol": within,
        "group_pixels": group_pixels,
        "reason": reason,
    }


def record_glare_review(
    path: Path,
    *,
    renders: list[dict[str, Any]],
    per_class: list[dict[str, Any]],
    ratio: dict[str, Any],
    reviewers: list[str],
    executed_by: str,
    scene_sha256: str,
    tonemap_op: Any,
    linear_valid: bool,
) -> dict[str, Any]:
    """Write the glare review record atomically and return it."""
    if not reviewers:
        raise ValueError("a glare review record needs at least one named reviewer")
    for row in per_class:
        missing = [key for key in CLASS_STAT_KEYS if key not in row]
        if missing:
            raise KeyError(f"per_class row {row.get('class')!r} is missing {missing}")
    record = {
        "schema": RECORD_SCHEMA,
        "executed_by": executed_by,
        "executed_at_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "reviewers": list(reviewers),
        "scene_sha256": scene_sha256,
        "tonemap_op": tonemap_op,
        "linear_valid": bool(linear_valid),
        "renders": list(renders),
        "per_class": list(per_class),
        "ratio": dict(ratio),
        "consistent": ratio.get("within_tol"),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    print(f"[GLARE done] status={'MEASURED' if record['consistent'] is not None else 'BLOCKED'} record={path} renders={len(renders)} classes={len(per_class)} consistent={record['consistent']} reviewers={len(reviewers)}", flush=True)
    return record
