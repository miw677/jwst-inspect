"""Host-side image comparison for the level-of-detail sweep: distances, noise floor, detection, resolution rung, the curve and the decision."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from programs.imagestats import luminance, subject_mask

Metric = Callable[..., float]
REFERENCE_LEVEL = "reference"
DECISION_SCHEMA = "lod_decision_v1"


def luma(frame: np.ndarray) -> np.ndarray:
    """Rec. 709 luma in [0, 1] from a uint8 rgb(a) frame, or a float luma frame passed through."""
    array = np.asarray(frame)
    if array.ndim == 2:
        return array.astype(np.float64)
    return luminance(array)


def _masked(values: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    if mask is None:
        return values.ravel()
    if mask.shape != values.shape:
        raise ValueError(f"mask {mask.shape} does not match image {values.shape}")
    selected = values[mask]
    if selected.size == 0:
        raise ValueError("mask selects no pixels")
    return selected


def mad(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Mean absolute luma difference, optionally inside a mask."""
    la, lb = luma(a), luma(b)
    if la.shape != lb.shape:
        raise ValueError(f"frames differ in shape: {la.shape} against {lb.shape}")
    return float(np.abs(_masked(la, mask) - _masked(lb, mask)).mean())


def mse(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    la, lb = luma(a), luma(b)
    if la.shape != lb.shape:
        raise ValueError(f"frames differ in shape: {la.shape} against {lb.shape}")
    diff = _masked(la, mask) - _masked(lb, mask)
    return float((diff * diff).mean())


def psnr(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None, cap_db: float = 99.0, data_range: float = 1.0) -> float:
    """Peak signal-to-noise ratio in dB on luma; identical frames return the cap rather than infinity."""
    error = mse(a, b, mask)
    if error <= 0.0:
        return float(cap_db)
    return float(min(cap_db, 10.0 * np.log10(data_range**2 / error)))


def ssim(
    a: np.ndarray,
    b: np.ndarray,
    sigma: float = 1.5,
    truncate: float = 3.5,
    k1: float = 0.01,
    k2: float = 0.03,
    data_range: float = 1.0,
    mask: np.ndarray | None = None,
) -> float:
    """Mean structural similarity on luma with a gaussian window, averaged over the mask when given."""
    la, lb = luma(a), luma(b)
    if la.shape != lb.shape:
        raise ValueError(f"frames differ in shape: {la.shape} against {lb.shape}")
    c1 = (k1 * data_range) ** 2
    c2 = (k2 * data_range) ** 2

    def blur(x: np.ndarray) -> np.ndarray:
        return gaussian_filter(x, sigma=sigma, truncate=truncate, mode="reflect")

    mu_a = blur(la)
    mu_b = blur(lb)
    var_a = blur(la * la) - mu_a * mu_a
    var_b = blur(lb * lb) - mu_b * mu_b
    cov = blur(la * lb) - mu_a * mu_b
    numerator = (2.0 * mu_a * mu_b + c1) * (2.0 * cov + c2)
    denominator = (mu_a * mu_a + mu_b * mu_b + c1) * (var_a + var_b + c2)
    ssim_map = numerator / denominator
    return float(_masked(ssim_map, mask).mean())


def mean_image(frames: Iterable[np.ndarray]) -> np.ndarray:
    """Pixel-wise mean of luma frames."""
    stack = [luma(frame) for frame in frames]
    if not stack:
        raise ValueError("no frames to average")
    return np.mean(np.stack(stack, axis=0), axis=0)


def pairwise_spread(frames: list[np.ndarray], metric: Metric = mad, mask: np.ndarray | None = None) -> dict[str, Any]:
    """Distance between every pair of repeats; identical repeats mean the renderer reused its sample sequence."""
    if len(frames) < 2:
        return {"mean": None, "max": None, "n_pairs": 0, "identical": None}
    distances = []
    for i in range(len(frames)):
        for j in range(i + 1, len(frames)):
            distances.append(float(metric(frames[i], frames[j], mask=mask)))
    return {"mean": float(np.mean(distances)), "max": float(np.max(distances)), "n_pairs": len(distances), "identical": bool(max(distances) == 0.0)}


def arm_delta(ref_frames: list[np.ndarray], cand_frames: list[np.ndarray], mask: np.ndarray | None = None) -> dict[str, Any]:
    """Distance from the candidate to the reference: mean images for the delta, repeat 0 for ssim and psnr."""
    if not ref_frames or not cand_frames:
        raise ValueError("arm_delta needs at least one frame on each side")
    ref_mean = mean_image(ref_frames)
    cand_mean = mean_image(cand_frames)
    return {
        "image_delta": mad(ref_mean, cand_mean, mask=mask),
        "image_delta_frame": mad(ref_mean, cand_mean, mask=None),
        "ssim": ssim(ref_frames[0], cand_frames[0], mask=mask),
        "psnr": psnr(ref_frames[0], cand_frames[0], mask=mask),
    }


def convergence_residual(frames_at_rung: list[np.ndarray], frames_at_top: list[np.ndarray], mask: np.ndarray | None = None) -> float:
    """Distance between the reference at a rung and the reference at the convergence target (the anchor rung when rendered, else the top rung): the floor when repeats are identical."""
    return mad(mean_image(frames_at_rung), mean_image(frames_at_top), mask=mask)


def noise_floor(repeat_spread: dict[str, Any], residual: float | None) -> tuple[float | None, str]:
    """The noise floor and its estimator: repeat spread unless the repeats are identical, then the convergence residual."""
    if repeat_spread.get("n_pairs", 0) and not repeat_spread.get("identical"):
        return float(repeat_spread["mean"]), "repeat_spread"
    if residual is None:
        return None, "unavailable"
    return float(residual), "convergence_residual"


def detect(delta: float, floor: float | None, ratio_floor: float) -> tuple[float | None, bool, bool]:
    """Detection ratio delta/floor; detected when it reaches ratio_floor; floor_zero flags an unusable floor."""
    if floor is None or floor <= 0.0:
        return None, bool(delta > 0.0), True
    ratio = float(delta) / float(floor)
    return ratio, bool(ratio >= ratio_floor), False


def resolution_rung(per_rung_floors: dict[int, float | None], threshold: float, ratio: float) -> int | None:
    """Smallest rung whose worst-camera floor times the detect ratio fits under the threshold."""
    resolving = [spp for spp, floor in per_rung_floors.items() if floor is not None and floor > 0.0 and floor * ratio <= threshold]
    return min(resolving) if resolving else None


def _load_frames(sweep_dir: Path, entries: list[dict[str, Any]]) -> list[np.ndarray]:
    frames = []
    for entry in sorted(entries, key=lambda e: int(e["repeat"])):
        path = sweep_dir / entry["rgb"]
        if not path.is_file():
            raise FileNotFoundError(f"sweep frame absent: {path}")
        frames.append(np.load(path))
    return frames


def _load_depth(sweep_dir: Path, entries: list[dict[str, Any]]) -> np.ndarray | None:
    for entry in entries:
        if entry.get("depth"):
            path = sweep_dir / entry["depth"]
            if not path.is_file():
                raise FileNotFoundError(f"sweep depth absent: {path}")
            return np.load(path)
    return None


def _region_mask(region: str, ref_depth: np.ndarray | None, cand_depth: np.ndarray | None, cut_m: float | None) -> np.ndarray | None:
    if region == "frame":
        return None
    if region != "subject":
        raise ValueError(f"region must be subject or frame, got {region!r}")
    if ref_depth is None:
        raise ValueError("subject region needs the reference depth buffer (repeat 0) in the sweep")
    cut = float(cut_m) if cut_m is not None else float("inf")
    mask = subject_mask(ref_depth, cut)
    if cand_depth is not None:
        mask = mask | subject_mask(cand_depth, cut)
    if not mask.any():
        raise ValueError("subject mask is empty: no finite depth under the background cut")
    return mask


def build_lod_curve(
    sweep_report: dict[str, Any],
    sweep_dir: Path,
    lod_candidates: dict[str, Any],
    *,
    threshold: float,
    detect_ratio: float,
    region: str = "subject",
    depth_background_cut_m: float | None = None,
) -> pd.DataFrame:
    """Assemble the level-of-detail curve: one row per (level, rung) with fidelity, noise floor, detection, timing and memory."""
    if sweep_report.get("schema") != "lod_sweep_v1":
        raise ValueError(f"expected a lod_sweep_v1 report, got schema {sweep_report.get('schema')!r}")
    reference = sweep_report["reference"]
    frames = sweep_report["frames"]
    arms = [arm["name"] for arm in sweep_report["arms"]]
    cameras = [camera["name"] for camera in sweep_report["cameras"]]
    # The anchor rung is the reference rendered past the ladder for the convergence residual; it is the residual
    # target, never a curve row, because the deterministic accumulator makes repeats at a rung identical.
    anchor_spp = sweep_report.get("floor_anchor_spp")
    rungs = sorted({int(f["spp"]) for f in frames} - ({int(anchor_spp)} if anchor_spp is not None else set()))
    if not rungs:
        raise ValueError("the sweep report lists no frames")
    top = rungs[-1]
    residual_target = int(anchor_spp) if anchor_spp is not None else top
    ref_geometry = lod_candidates.get(reference, {})

    def entries(arm: str, camera: str, spp: int) -> list[dict[str, Any]]:
        return [f for f in frames if f["arm"] == arm and f["camera"] == camera and int(f["spp"]) == spp]

    # Cache the loaded reference frames per (camera, rung): the floors and every candidate delta read them.
    ref_cache: dict[tuple[str, int], list[np.ndarray]] = {}
    ref_depth_cache: dict[tuple[str, int], np.ndarray | None] = {}

    def ref_frames(camera: str, spp: int) -> list[np.ndarray]:
        key = (camera, spp)
        if key not in ref_cache:
            selected = entries(reference, camera, spp)
            if not selected:
                raise ValueError(f"reference arm has no frames at camera={camera} spp={spp}")
            ref_cache[key] = _load_frames(sweep_dir, selected)
            ref_depth_cache[key] = _load_depth(sweep_dir, selected)
        return ref_cache[key]

    per_rung_floor: dict[int, float | None] = {}
    rows: list[dict[str, Any]] = []
    for arm in arms:
        geometry = lod_candidates.get(arm, {})
        for spp in rungs:
            arm_entries = [f for f in frames if f["arm"] == arm and int(f["spp"]) == spp]
            if not arm_entries:
                continue
            deltas, deltas_frame, ssims, psnrs, spreads, residuals, floors = [], [], [], [], [], [], []
            identical_flags = []
            estimators = []
            cameras_seen = 0
            for camera in cameras:
                selected = entries(arm, camera, spp)
                if not selected:
                    continue
                cameras_seen += 1
                reference_frames = ref_frames(camera, spp)
                ref_depth = ref_depth_cache[(camera, spp)]
                cand_frames = reference_frames if arm == reference else _load_frames(sweep_dir, selected)
                cand_depth = ref_depth if arm == reference else _load_depth(sweep_dir, selected)
                cut = depth_background_cut_m
                if cut is None:
                    stats = next((f.get("rgb_stats") for f in selected if f.get("rgb_stats")), None)
                    cut = stats.get("background_cut_m") if stats else None
                mask = _region_mask(region, ref_depth, cand_depth, cut)
                spread = pairwise_spread(reference_frames, mask=mask)
                residual = convergence_residual(reference_frames, ref_frames(camera, residual_target), mask=mask) if spp != residual_target else None
                floor, estimator = noise_floor(spread, residual)
                spreads.append(spread["mean"])
                identical_flags.append(spread["identical"])
                residuals.append(residual)
                floors.append(floor)
                estimators.append(estimator)
                if arm == reference:
                    deltas.append(0.0)
                    deltas_frame.append(0.0)
                    ssims.append(1.0)
                    psnrs.append(psnr(reference_frames[0], reference_frames[0], mask=mask))
                else:
                    delta = arm_delta(reference_frames, cand_frames, mask=mask)
                    deltas.append(delta["image_delta"])
                    deltas_frame.append(delta["image_delta_frame"])
                    ssims.append(delta["ssim"])
                    psnrs.append(delta["psnr"])
            if cameras_seen == 0:
                continue
            measured_floors = [f for f in floors if f is not None]
            worst_floor = max(measured_floors) if measured_floors else None
            if arm == reference:
                per_rung_floor[spp] = worst_floor
            image_delta = float(np.mean(deltas))
            ratio, detected, floor_zero = detect(image_delta, worst_floor, detect_ratio)
            # Repeats after the accumulator converges return the frozen frame, so only the first repeat's wall clock measures rendering.
            render_times = [float(f["render_s"]) for f in arm_entries if int(f["repeat"]) == 0]
            memory_values = [f.get("device_memory", {}).get("device_used_mib") for f in arm_entries]
            measured_memory = [float(v) for v in memory_values if v is not None]
            faces_after = geometry.get("faces_after")
            ref_faces = ref_geometry.get("faces_after")
            points_after = geometry.get("points_after")
            ref_points = ref_geometry.get("points_after")
            rows.append(
                {
                    "level": arm,
                    "target_ratio": geometry.get("target_ratio"),
                    "spp": spp,
                    "cameras": cameras_seen,
                    "repeats": len(arm_entries) // cameras_seen,
                    "image_delta": image_delta,
                    "image_delta_frame": float(np.mean(deltas_frame)),
                    "ssim": float(np.mean(ssims)),
                    "psnr": float(np.mean(psnrs)),
                    "repeat_spread": float(np.mean([s for s in spreads if s is not None])) if any(s is not None for s in spreads) else None,
                    "repeats_identical": bool(all(flag for flag in identical_flags if flag is not None)) if any(flag is not None for flag in identical_flags) else None,
                    "convergence_residual": float(np.mean([r for r in residuals if r is not None])) if any(r is not None for r in residuals) else None,
                    "noise_floor": worst_floor,
                    "noise_floor_estimator": ",".join(sorted(set(estimators))),
                    "detect_ratio": ratio,
                    "detected": bool(detected) if arm != reference else False,
                    "resolvable": (not floor_zero) and worst_floor is not None and worst_floor * detect_ratio <= threshold,
                    "s_per_frame": float(np.mean(render_times)),
                    "s_per_frame_median": float(np.median(render_times)),
                    "peak_mib": max(measured_memory) if measured_memory else None,
                    "memory_measured": bool(measured_memory),
                    "faces_after": faces_after,
                    "points_after": points_after,
                    "bytes": geometry.get("bytes"),
                    "face_ratio": (faces_after / ref_faces) if faces_after is not None and ref_faces else None,
                    "point_ratio": (points_after / ref_points) if points_after is not None and ref_points else None,
                }
            )
    curve = pd.DataFrame(rows)
    curve.attrs["resolution_rung"] = resolution_rung(per_rung_floor, threshold, detect_ratio)
    curve.attrs["per_rung_floor"] = per_rung_floor
    curve.attrs["reference"] = reference
    curve.attrs["threshold"] = threshold
    curve.attrs["detect_ratio"] = detect_ratio
    return curve


def decide_working_lod(curve: pd.DataFrame, *, threshold: float, detect_ratio: float) -> dict[str, Any]:
    """DP-G1-A: at the resolution rung, the coarsest candidate that is neither detected nor over the threshold; otherwise the reference."""
    if curve.empty:
        return {"schema": DECISION_SCHEMA, "state": "decided", "working_lod": REFERENCE_LEVEL, "rung_spp": None, "resolvable": False, "threshold": threshold, "detect_ratio": detect_ratio, "admissible": [], "reason": "the curve is empty: no sweep frames, the reference stays the working level"}
    reference = curve.attrs.get("reference", REFERENCE_LEVEL)
    reference_rows = curve[curve["level"] == reference]
    floors = {int(row.spp): (None if pd.isna(row.noise_floor) else float(row.noise_floor)) for row in reference_rows.itertuples()}
    rung = resolution_rung(floors, threshold, detect_ratio)
    if rung is None:
        return {
            "schema": DECISION_SCHEMA,
            "state": "decided",
            "working_lod": REFERENCE_LEVEL,
            "rung_spp": None,
            "resolvable": False,
            "threshold": threshold,
            "detect_ratio": detect_ratio,
            "admissible": [],
            "per_rung_floor": floors,
            "reason": f"no rung resolves the threshold {threshold} at detect ratio {detect_ratio}: per-rung floors {floors}; the reference stays the working level",
        }
    at_rung = curve[(curve["spp"] == rung) & (curve["level"] != reference)]
    admissible_rows = at_rung[(~at_rung["detected"].astype(bool)) & (at_rung["image_delta"] <= threshold)]
    admissible = []
    for row in admissible_rows.itertuples():
        admissible.append({"level": row.level, "image_delta": float(row.image_delta), "detect_ratio": None if pd.isna(row.detect_ratio) else float(row.detect_ratio), "faces_after": None if pd.isna(row.faces_after) else int(row.faces_after)})
    if not admissible:
        rejected = [f"{row.level}: delta={float(row.image_delta):.4g} ratio={'n/a' if pd.isna(row.detect_ratio) else f'{float(row.detect_ratio):.3g}'} detected={bool(row.detected)}" for row in at_rung.itertuples()]
        return {
            "schema": DECISION_SCHEMA,
            "state": "decided",
            "working_lod": REFERENCE_LEVEL,
            "rung_spp": int(rung),
            "resolvable": True,
            "threshold": threshold,
            "detect_ratio": detect_ratio,
            "admissible": [],
            "per_rung_floor": floors,
            "reason": f"at spp={rung} no candidate is indistinguishable from the reference ({'; '.join(rejected) or 'no candidates'}); the reference is the working level",
        }
    with_faces = [a for a in admissible if a["faces_after"] is not None]
    chosen = min(with_faces, key=lambda a: a["faces_after"]) if with_faces else min(admissible, key=lambda a: a["image_delta"])
    return {
        "schema": DECISION_SCHEMA,
        "state": "decided",
        "working_lod": chosen["level"],
        "rung_spp": int(rung),
        "resolvable": True,
        "threshold": threshold,
        "detect_ratio": detect_ratio,
        "admissible": admissible,
        "per_rung_floor": floors,
        "reason": f"at spp={rung} {len(admissible)} candidate(s) are admissible (delta <= {threshold}, not detected at ratio {detect_ratio}); {chosen['level']} is the coarsest with faces_after={chosen['faces_after']} and delta={chosen['image_delta']:.4g}",
    }


def write_decision(path: Path, decision: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(decision, indent=2, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)
    return path
