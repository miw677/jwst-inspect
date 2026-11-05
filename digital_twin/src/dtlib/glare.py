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


def class_means(
    rgb_u8: Any,
    semantic_ids: Any,
    id_to_labels: dict[Any, Any],
    *,
    linear_valid: bool,
    clip_level: float = CLIP_LEVEL,
    xp: Any = np,
) -> list[dict[str, Any]]:
    """Per-class pixels, display and linear luma means and clipped fraction by bincount, on whichever array module holds the buffers."""
    rgb = xp.asarray(rgb_u8)[..., :3].astype(xp.float64) / 255.0
    ids = xp.asarray(semantic_ids)
    if ids.ndim == 3:
        ids = ids[..., 0]
    if ids.shape != rgb.shape[:2]:
        raise ValueError(f"semantic ids {ids.shape} and rgb {rgb.shape[:2]} disagree in size")
    weights = xp.asarray(LUMA_WEIGHTS, dtype=xp.float64)
    display = rgb @ weights
    linear_rgb = xp.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    linear = linear_rgb @ weights
    clipped = (rgb >= clip_level).any(axis=2)
    lookup = {int(key): _label_of(value) for key, value in id_to_labels.items()}
    flat = ids.ravel().astype(xp.int64)
    present = [int(v) for v in (xp.unique(flat).get() if hasattr(flat, "get") else np.unique(flat))]
    unknown = [i for i in present if i not in lookup]
    if unknown:
        raise ValueError(f"semantic ids {unknown} are present in the mask but absent from id_to_labels ({sorted(lookup)})")
    length = max(present) + 1
    counts = xp.bincount(flat, minlength=length)
    sums_display = xp.bincount(flat, weights=display.ravel(), minlength=length)
    sums_linear = xp.bincount(flat, weights=linear.ravel(), minlength=length)
    sums_clipped = xp.bincount(flat, weights=clipped.ravel().astype(xp.float64), minlength=length)
    to_host = (lambda a: a.get()) if hasattr(counts, "get") else (lambda a: np.asarray(a))
    counts, sums_display, sums_linear, sums_clipped = (to_host(a) for a in (counts, sums_display, sums_linear, sums_clipped))
    by_class: dict[str, list[int]] = {}
    for ident in present:
        by_class.setdefault(lookup[ident], []).append(ident)
    rows = []
    for label in sorted(by_class):
        members = by_class[label]
        pixels = int(sum(counts[i] for i in members))
        rows.append({
            "class": label,
            "pixels": pixels,
            "mean_display": float(sum(sums_display[i] for i in members) / pixels),
            "mean_linear": float(sum(sums_linear[i] for i in members) / pixels) if linear_valid else None,
            "clipped_fraction": float(sum(sums_clipped[i] for i in members) / pixels),
        })
    return rows


def per_render_ratios(stats: list[dict[str, Any]], groups: dict[str, list[str]]) -> list[dict[str, Any]]:
    """Pixel-weighted linear ratio of the first group over the second within each render, where exposure cancels exactly."""
    if len(groups) != 2:
        raise ValueError(f"groups must name exactly a numerator and a denominator group, got {list(groups)}")
    numerator_name, denominator_name = list(groups)
    by_render: dict[str, list[dict[str, Any]]] = {}
    for row in stats:
        by_render.setdefault(str(row.get("render", "")), []).append(row)
    ratios = []
    for render, rows in sorted(by_render.items()):
        means = {}
        for name, classes in groups.items():
            members = [r for r in rows if r["class"] in classes and r["mean_linear"] is not None and int(r["pixels"]) > 0]
            pixels = sum(int(r["pixels"]) for r in members)
            means[name] = (sum(float(r["mean_linear"]) * int(r["pixels"]) for r in members) / pixels) if pixels else None
        numerator, denominator = means[numerator_name], means[denominator_name]
        if numerator is None or denominator is None or denominator <= 0.0:
            continue
        ratios.append({"render": render, "ratio": numerator / denominator})
    return ratios


def baseline_ratio_check(
    stats: list[dict[str, Any]],
    groups: dict[str, list[str]],
    baseline_stats: list[dict[str, Any]],
    *,
    tolerance_stops: float,
) -> dict[str, Any]:
    """Median per-render ratio against the same estimator on the certified baseline record, within tolerance_stops."""
    if tolerance_stops <= 0.0:
        raise ValueError(f"tolerance_stops must be positive, got {tolerance_stops}")
    measured_rows = per_render_ratios(stats, groups)
    baseline_rows = per_render_ratios(baseline_stats, groups)
    measured = float(np.median([r["ratio"] for r in measured_rows])) if measured_rows else None
    expected = float(np.median([r["ratio"] for r in baseline_rows])) if baseline_rows else None
    reason = None
    if measured is None:
        reason = "no render carries both groups with a valid linear mean"
    elif expected is None or expected <= 0.0:
        reason = "the baseline record yields no per-render ratios"
    log2_error = None if reason is not None or measured <= 0.0 else math.log2(measured / expected)
    within = None if log2_error is None else bool(abs(log2_error) <= tolerance_stops)
    return {
        "estimator": "median_per_render_ratio",
        "numerator": list(groups)[0],
        "denominator": list(groups)[1],
        "measured": measured,
        "expected": expected,
        "log2_error": log2_error,
        "tolerance_stops": float(tolerance_stops),
        "within_tol": within,
        "renders_measured": len(measured_rows),
        "renders_baseline": len(baseline_rows),
        "per_render": measured_rows,
        "reason": reason,
    }


def linear_quantum(bits: int = 8) -> float:
    """The smallest nonzero linear value an sRGB-encoded buffer of the given depth can carry."""
    return float(srgb_to_linear(np.array([1.0 / (2**bits - 1)]))[0])


def stratum_of(render: str) -> str:
    """The lighting preset a render belongs to, read from its `preset/view` name."""
    text = str(render)
    return text.split("/", 1)[0] if "/" in text else ""


def lit_group_means(
    stats: list[dict[str, Any]],
    groups: dict[str, list[str]],
    *,
    unlit_floor: float,
    min_group_pixels: int,
) -> dict[str, dict[str, Any]]:
    """Per render, each group's pixel-weighted linear mean and pixels, the ratio, and whether both groups are resolved by the buffer."""
    if len(groups) != 2:
        raise ValueError(f"groups must name exactly a numerator and a denominator group, got {list(groups)}")
    if unlit_floor <= 0.0 or min_group_pixels < 1:
        raise ValueError(f"unlit_floor must be positive and min_group_pixels at least 1, got {unlit_floor} and {min_group_pixels}")
    numerator_name, denominator_name = list(groups)
    by_render: dict[str, list[dict[str, Any]]] = {}
    for row in stats:
        by_render.setdefault(str(row.get("render", "")), []).append(row)
    out: dict[str, dict[str, Any]] = {}
    for render, rows in sorted(by_render.items()):
        entry: dict[str, Any] = {"render": render, "stratum": stratum_of(render)}
        for name, classes in groups.items():
            members = [r for r in rows if r["class"] in classes and r["mean_linear"] is not None and int(r["pixels"]) > 0]
            pixels = sum(int(r["pixels"]) for r in members)
            entry[f"{name}_pixels"] = pixels
            entry[f"{name}_mean"] = (sum(float(r["mean_linear"]) * int(r["pixels"]) for r in members) / pixels) if pixels else None
        reasons = []
        for name in (numerator_name, denominator_name):
            mean, pixels = entry[f"{name}_mean"], entry[f"{name}_pixels"]
            if pixels < min_group_pixels:
                reasons.append(f"{name} covers {pixels} px < {min_group_pixels}")
            elif mean is None or mean < unlit_floor:
                reasons.append(f"{name} linear mean {mean} < unresolved floor {unlit_floor:.3g}")
        entry["lit"] = not reasons
        entry["unlit_reason"] = "; ".join(reasons)
        entry["ratio"] = (entry[f"{numerator_name}_mean"] / entry[f"{denominator_name}_mean"]) if entry["lit"] else None
        out[render] = entry
    return out


def stratified_ratio_check(
    stats: list[dict[str, Any]],
    groups: dict[str, list[str]],
    baseline_stats: list[dict[str, Any]],
    *,
    tolerance_stops: float,
    unlit_floor: float,
    min_group_pixels: int,
    min_pairs_per_stratum: int,
) -> dict[str, Any]:
    """Per lighting stratum, the median log2 ratio of each render against the same render in the baseline, over renders lit in both."""
    if tolerance_stops <= 0.0:
        raise ValueError(f"tolerance_stops must be positive, got {tolerance_stops}")
    if min_pairs_per_stratum < 1:
        raise ValueError(f"min_pairs_per_stratum must be at least 1, got {min_pairs_per_stratum}")
    candidate = lit_group_means(stats, groups, unlit_floor=unlit_floor, min_group_pixels=min_group_pixels)
    baseline = lit_group_means(baseline_stats, groups, unlit_floor=unlit_floor, min_group_pixels=min_group_pixels)
    pairs: list[dict[str, Any]] = []
    for render in sorted(set(candidate) | set(baseline)):
        cand, base = candidate.get(render), baseline.get(render)
        row = {"render": render, "stratum": stratum_of(render), "candidate_ratio": cand["ratio"] if cand else None, "baseline_ratio": base["ratio"] if base else None}
        if cand is None or base is None:
            row.update(paired=False, log2_diff=None, reason="absent from " + ("the candidate" if cand is None else "the baseline"))
        elif not cand["lit"] or not base["lit"]:
            row.update(paired=False, log2_diff=None, reason="; ".join(filter(None, [f"candidate: {cand['unlit_reason']}" if not cand["lit"] else "", f"baseline: {base['unlit_reason']}" if not base["lit"] else ""])))
        else:
            row.update(paired=True, log2_diff=math.log2(cand["ratio"] / base["ratio"]), reason="")
        pairs.append(row)
    strata = []
    for name in sorted({row["stratum"] for row in pairs}):
        members = [row for row in pairs if row["stratum"] == name]
        diffs = [row["log2_diff"] for row in members if row["paired"]]
        measurable = len(diffs) >= min_pairs_per_stratum
        median = float(np.median(diffs)) if diffs else None
        strata.append({
            "stratum": name,
            "renders": len(members),
            "pairs": len(diffs),
            "measurable": measurable,
            "median_log2_diff": median,
            "within_tol": (abs(median) <= tolerance_stops) if measurable else None,
            "reason": "" if measurable else f"{len(diffs)} lit pairs < {min_pairs_per_stratum}",
        })
    measured = [s for s in strata if s["measurable"]]
    worst = max(measured, key=lambda s: abs(s["median_log2_diff"])) if measured else None
    reason = None if measured else "no stratum carries enough lit render pairs"
    return {
        "estimator": "stratified_paired_log2",
        "numerator": list(groups)[0],
        "denominator": list(groups)[1],
        "measured": worst["median_log2_diff"] if worst else None,
        "expected": 0.0,
        "log2_error": worst["median_log2_diff"] if worst else None,
        "worst_stratum": worst["stratum"] if worst else None,
        "tolerance_stops": float(tolerance_stops),
        "within_tol": (all(s["within_tol"] for s in measured) if measured else None),
        "strata": strata,
        "strata_measurable": len(measured),
        "pairs": pairs,
        "unlit_floor": float(unlit_floor),
        "min_group_pixels": int(min_group_pixels),
        "min_pairs_per_stratum": int(min_pairs_per_stratum),
        "reason": reason,
    }


def median_standard_error(values: list[float], *, draws: int, seed: int, xp: Any = np) -> float:
    """Bootstrap standard error of the median of the values, resampled with replacement under a fixed seed."""
    if draws < 2:
        raise ValueError(f"draws must be at least 2, got {draws}")
    data = xp.asarray(values, dtype=xp.float64)
    if data.size < 2:
        raise ValueError(f"a standard error needs at least two values, got {data.size}")
    # indices come from a host generator so the draw is identical on either array module
    indices = xp.asarray(np.random.default_rng(seed).integers(0, data.size, size=(draws, data.size)))
    medians = xp.median(data[indices], axis=1)
    return float(medians.std(ddof=1))


def stratum_floors(result: dict[str, Any], *, draws: int, seed: int, xp: Any = np) -> dict[str, dict[str, float]]:
    """Per measurable stratum of an estimator result: the absolute median paired difference, its bootstrap standard error, and the floor as the larger of the two."""
    floors: dict[str, dict[str, float]] = {}
    for stratum in result["strata"]:
        if not stratum.get("measurable"):
            continue
        diffs = [p["log2_diff"] for p in result["pairs"] if p["paired"] and p["stratum"] == stratum["stratum"]]
        standard_error = median_standard_error(diffs, draws=draws, seed=seed, xp=xp)
        abs_median = abs(float(stratum["median_log2_diff"]))
        floors[stratum["stratum"]] = {"abs_median": abs_median, "bootstrap_se": standard_error, "floor": max(abs_median, standard_error), "pairs": float(len(diffs))}
    return floors


def frame_equivalence(candidate_root: Path, baseline_root: Path, repeat_root: Path, *, xp: Any = np) -> dict[str, Any]:
    """Whether every shipped frame equals the certified baseline's frame within the baseline's own repeat, per render and pixel; equal frames carry equal glare ratios under any grouping or estimator."""
    rows: list[dict[str, Any]] = []
    missing: list[str] = []
    for sidecar in sorted(Path(candidate_root).rglob("*.sidecar.json")):
        rel = sidecar.relative_to(candidate_root)
        name = f"{rel.parent.as_posix()}/{sidecar.name.removesuffix('.sidecar.json')}"
        arms = {}
        for arm, root in (("candidate", Path(candidate_root)), ("baseline", Path(baseline_root)), ("repeat", Path(repeat_root))):
            path = root / rel
            if not path.is_file():
                missing.append(f"{arm}:{name}")
                break
            buffer = json.loads(path.read_text(encoding="utf-8")).get("buffers", {}).get("rgb", {}).get("path")
            if not buffer or not (path.parent / buffer).is_file():
                missing.append(f"{arm}:{name}")
                break
            arms[arm] = xp.asarray(np.load(path.parent / buffer, allow_pickle=False)).astype(xp.float64)
        if len(arms) < 3:
            continue
        if arms["candidate"].shape != arms["baseline"].shape or arms["repeat"].shape != arms["baseline"].shape:
            rows.append({"render": name, "candidate_max_abs": None, "repeat_max_abs": None, "within": False, "reason": "shape differs"})
            continue
        candidate = float(xp.abs(arms["candidate"] - arms["baseline"]).max())
        repeat = float(xp.abs(arms["repeat"] - arms["baseline"]).max())
        rows.append({"render": name, "candidate_max_abs": candidate, "repeat_max_abs": repeat, "within": candidate <= repeat, "reason": ""})
    within = bool(rows) and not missing and all(row["within"] for row in rows)
    finite = [row for row in rows if row["candidate_max_abs"] is not None]
    return {
        "frames": len(rows),
        "missing": missing,
        "identical": sum(1 for row in finite if row["candidate_max_abs"] == 0.0),
        "candidate_max_abs": max((row["candidate_max_abs"] for row in finite), default=None),
        "repeat_max_abs": max((row["repeat_max_abs"] for row in finite), default=None),
        "within": within,
        "per_render": rows,
    }


def expected_change(declared: dict[str, Any], *, release: str, baseline_package: Path | None, groups: list[str], ratio: dict[str, Any], foreign_frames: int) -> dict[str, Any]:
    """Whether a declared appearance change accounts for a measured glare shift: the record names this release and baseline, cites a decision, touches the ratio's classes, and the baseline's own repeat holds."""
    changed = set(declared.get("changed_classes") or [])
    in_ratio = changed & set(groups)
    repeat = ratio.get("repeat_noise") or {}
    problems = [message for failed, message in (
        (declared.get("schema") != "glare-expected-change-v1", f"schema {declared.get('schema')} is not glare-expected-change-v1"),
        (declared.get("release") != release, f"the record names release {declared.get('release')}, not {release}"),
        (baseline_package is None or Path(str(declared.get("baseline_package", ""))) != Path(baseline_package), f"the record names baseline {declared.get('baseline_package')}, not {baseline_package}"),
        (not str(declared.get("decision", "")).startswith("D-"), "the record cites no decision"),
        (not in_ratio, f"none of the declared classes {sorted(changed)} is in the ratio's groups"),
        (ratio.get("within_tol") is None, "the ratio is unmeasured, so no shift can be attributed"),
        (not repeat.get("within_tol"), "the baseline's own repeat is outside tolerance, so the instrument cannot attribute a shift"),
        (foreign_frames > 0, f"{foreign_frames} shipped frames were rendered from another root"),
    ) if failed]
    return {"decision": declared.get("decision"), "reason": declared.get("reason"), "changed_classes": sorted(changed), "classes_in_ratio": sorted(in_ratio),
            "measured_log2_shift": ratio.get("log2_error"), "worst_stratum": ratio.get("worst_stratum"), "repeat_log2": repeat.get("log2_error"), "problems": problems, "accepted": not problems}


def gate_verdict(*, full_mode: bool, measurable: bool, consistent: bool, baseline_declared: bool, per_class_recorded: bool) -> bool:
    """Whether the release gate's glare check passes: in full mode a declared baseline makes the ratio verdict required, so an unmeasurable ratio fails rather than passing on the per-class rows."""
    if full_mode and (measurable or baseline_declared):
        return bool(measurable and consistent)
    return bool(per_class_recorded)


def tolerance_from_floors(floors: dict[str, float], multiplier: float) -> dict[str, Any]:
    """The preregistered tolerance: the multiplier times the largest per-stratum noise floor."""
    if multiplier <= 0.0:
        raise ValueError(f"multiplier must be positive, got {multiplier}")
    finite = {name: float(value) for name, value in floors.items() if value is not None and math.isfinite(value)}
    if not finite:
        raise ValueError("no finite stratum floor to derive a tolerance from")
    worst = max(finite, key=finite.get)
    tolerance = multiplier * finite[worst]
    if tolerance <= 0.0:
        raise ValueError(f"every stratum floor is zero ({finite}); a zero floor cannot set a tolerance")
    return {"tolerance_stops": tolerance, "multiplier": float(multiplier), "worst_stratum": worst, "floors": finite}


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
