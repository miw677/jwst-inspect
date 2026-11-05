"""Rip-stop strip width from a photograph of the deployed sunshield. Long straight strips of one grid direction are found by a Hessian ridge filter and a Hough transform restricted to that direction; each strip's profile across it, taken as the median along its straight run, is fitted with the raised-cosine trough the seam generator draws; and the fitted width is scaled by the local spacing to the adjacent strip of the same direction, which stands for the published rip-stop period, so the perspective foreshortening of an oblique view cancels. Runs on CuPy when a device is granted, NumPy otherwise."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import curve_fit

from dtlib.thinfilm import array_module


def _ndimage(xp: Any) -> Any:
    if xp is np:
        from scipy import ndimage
        return ndimage
    from cupyx.scipy import ndimage
    return ndimage


def _host(array: Any) -> np.ndarray:
    return array.get() if hasattr(array, "get") else np.asarray(array)


def ridge(gray: Any, sigma_px: float, xp: Any) -> tuple[Any, Any]:
    """Line-likeness of every pixel at one scale and its polarity: the strong Hessian eigenvalue magnitude less the weak one, positive where the line is brighter than its surroundings."""
    nd = _ndimage(xp)
    ixx = nd.gaussian_filter(gray, sigma_px, order=(0, 2))
    iyy = nd.gaussian_filter(gray, sigma_px, order=(2, 0))
    ixy = nd.gaussian_filter(gray, sigma_px, order=(1, 1))
    half_trace = 0.5 * (ixx + iyy)
    root = xp.sqrt(0.25 * (ixx - iyy) ** 2 + ixy ** 2)
    l1, l2 = half_trace + root, half_trace - root
    first = xp.abs(l1) >= xp.abs(l2)
    strong, weak = xp.where(first, l1, l2), xp.where(first, l2, l1)
    # a bright line has a strongly negative second derivative across it
    return (xp.abs(strong) - xp.abs(weak)) * sigma_px ** 2, -xp.sign(strong)


def hough(points_yx: Any, shape: tuple[int, int], thetas: np.ndarray, rho_step_px: float, xp: Any) -> tuple[Any, np.ndarray]:
    """Unit-vote Hough accumulator over line normal angle and signed distance from the region centre, so a line's score is its length in ridge pixels."""
    diag = math.hypot(*shape)
    rhos = np.arange(-diag / 2, diag / 2 + rho_step_px, rho_step_px)
    cy, cx = (shape[0] - 1) / 2.0, (shape[1] - 1) / 2.0
    y = points_yx[:, 0].astype(xp.float32) - cy
    x = points_yx[:, 1].astype(xp.float32) - cx
    acc = xp.zeros((len(thetas), len(rhos)), dtype=xp.float32)
    for i, theta in enumerate(thetas):
        r = xp.rint((x * math.cos(theta) + y * math.sin(theta) + diag / 2) / rho_step_px).astype(xp.int64)
        acc[i] = xp.bincount(r, minlength=len(rhos))[: len(rhos)].astype(xp.float32)
    return acc, rhos


def hough_peaks(acc: Any, thetas: np.ndarray, rhos: np.ndarray, *, max_lines: int, nms_theta: int, nms_rho: int, min_votes: float, xp: Any) -> list[tuple[float, float, float]]:
    """Accumulator cells that are the maximum of their neighbourhood and carry at least the minimum votes, strongest first."""
    nd = _ndimage(xp)
    local_max = nd.maximum_filter(acc, size=(2 * nms_theta + 1, 2 * nms_rho + 1), mode="nearest")
    cand = xp.argwhere((acc == local_max) & (acc >= min_votes))
    votes = acc[cand[:, 0], cand[:, 1]]
    order = xp.argsort(-votes)[:max_lines]
    cand, votes = _host(cand[order]), _host(votes[order])
    return [(float(thetas[t]), float(rhos[r]), float(v)) for (t, r), v in zip(cand, votes, strict=True)]


def line_run(points_yx: np.ndarray, theta: float, rho: float, shape: tuple[int, int], band_px: float, gap_px: float) -> dict[str, Any] | None:
    """The longest stretch along one line whose ridge pixels lie within the band, broken where consecutive pixels are further apart than the gap."""
    cy, cx = (shape[0] - 1) / 2.0, (shape[1] - 1) / 2.0
    y, x = points_yx[:, 0] - cy, points_yx[:, 1] - cx
    near = np.abs(x * math.cos(theta) + y * math.sin(theta) - rho) <= band_px
    if near.sum() < 2:
        return None
    # position along the line direction, which is (-sin, cos) in (x, y)
    along = np.sort(-x[near] * math.sin(theta) + y[near] * math.cos(theta))
    breaks = np.flatnonzero(np.diff(along) > gap_px)
    starts, ends = np.concatenate([[0], breaks + 1]), np.concatenate([breaks, [len(along) - 1]])
    best = int(np.argmax(along[ends] - along[starts]))
    return {"start": float(along[starts[best]]), "end": float(along[ends[best]]), "length_px": float(along[ends[best]] - along[starts[best]]), "pixels": int(ends[best] - starts[best] + 1)}


def profile(gray: Any, theta: float, rho: float, run: dict[str, Any], shape: tuple[int, int], *, half_width_px: float, step_px: float, samples: int, xp: Any) -> tuple[np.ndarray, np.ndarray]:
    """Intensity across the line at sub-pixel steps, the median over positions along its straight run."""
    nd = _ndimage(xp)
    cy, cx = (shape[0] - 1) / 2.0, (shape[1] - 1) / 2.0
    normal = np.array([math.sin(theta), math.cos(theta)])
    direction = np.array([math.cos(theta), -math.sin(theta)])
    base = np.array([cy, cx]) + rho * normal
    along = np.linspace(run["start"], run["end"], samples)
    offsets = np.arange(-half_width_px, half_width_px + step_px / 2, step_px)
    yy = base[0] + along[:, None] * direction[0] + offsets[None, :] * normal[0]
    xx = base[1] + along[:, None] * direction[1] + offsets[None, :] * normal[1]
    values = nd.map_coordinates(gray, xp.asarray(np.stack([yy.ravel(), xx.ravel()])), order=1, mode="nearest").reshape(len(along), len(offsets))
    return np.median(_host(values), axis=0), offsets


def raised_cosine(d: np.ndarray, baseline: float, amplitude: float, centre: float, width: float) -> np.ndarray:
    """The seam generator's trough: a raised cosine of the given full width, zero outside it."""
    u = d - centre
    w = max(abs(width), 1e-6)
    return baseline + amplitude * np.where(np.abs(u) < w / 2.0, 0.5 * (1.0 + np.cos(2.0 * np.pi * u / w)), 0.0)


def fit_strip(values: np.ndarray, offsets: np.ndarray, *, flank_fraction: float, initial_width_px: float) -> dict[str, Any]:
    """Least-squares raised-cosine fit to one strip profile, with the half-maximum width of the data beside it."""
    n = len(values)
    edge = max(2, int(n * flank_fraction))
    baseline = 0.5 * (np.median(values[:edge]) + np.median(values[-edge:]))
    noise = float(np.std(np.concatenate([values[:edge], values[-edge:]])))
    centre_window = slice(n // 2 - edge, n // 2 + edge + 1)
    dev = values - baseline
    peak_index = int(np.argmax(np.abs(dev[centre_window]))) + centre_window.start
    amplitude = float(dev[peak_index])
    try:
        params, _ = curve_fit(raised_cosine, offsets, values, p0=[baseline, amplitude, float(offsets[peak_index]), initial_width_px], maxfev=20000)
    except RuntimeError as exc:
        return {"fit_ok": False, "reason": f"fit did not converge: {exc}"}
    model = raised_cosine(offsets, *params)
    residual = values - model
    ss_tot = float(((values - values.mean()) ** 2).sum())
    signal = np.sign(params[1]) * dev
    half = abs(params[1]) / 2.0
    above = np.flatnonzero(signal > half)
    fwhm_px = float(offsets[above[-1]] - offsets[above[0]]) if len(above) else float("nan")
    return {"fit_ok": True, "baseline": float(params[0]), "amplitude": float(params[1]), "centre_px": float(params[2]), "width_px": float(abs(params[3])),
            "rms": float(np.sqrt((residual ** 2).mean())), "r2": 1.0 - float((residual ** 2).sum()) / ss_tot if ss_tot > 0 else float("nan"),
            "flank_noise": noise, "snr": abs(float(params[1])) / noise if noise > 0 else float("inf"), "fwhm_px": fwhm_px, "polarity": "bright" if params[1] > 0 else "dark"}


def measure_region(gray: Any, period_m: float, knobs: dict[str, Any], xp: Any) -> dict[str, Any]:
    """Strips, fits and adjacent-strip pairs in one region of the photograph."""
    shape = gray.shape
    strength, polarity = ridge(gray, knobs["ridge_sigma_px"], xp)
    wanted = {"bright": 1.0, "dark": -1.0}.get(knobs["polarity"])
    signed = strength if wanted is None else xp.where(polarity == wanted, strength, 0.0)
    threshold = float(xp.percentile(signed, knobs["ridge_percentile"]))
    points = xp.argwhere(signed >= threshold)
    lo, hi = knobs.get("region_theta_band_deg") or knobs["theta_band_deg"]
    thetas = np.deg2rad(np.arange(lo, hi + knobs["theta_step_deg"] / 2, knobs["theta_step_deg"]))
    acc, rhos = hough(points, shape, thetas, knobs["rho_step_px"], xp)
    peaks = hough_peaks(acc, thetas, rhos, max_lines=knobs["max_lines"], nms_theta=knobs["nms_theta_bins"], nms_rho=knobs["nms_rho_bins"], min_votes=knobs["min_votes"], xp=xp)
    host_points = _host(points).astype(np.float64)
    lines = []
    for theta, rho, votes in peaks:
        run = line_run(host_points, theta, rho, shape, knobs["band_px"], knobs["gap_px"])
        if run is None or run["length_px"] < knobs["min_run_px"]:
            continue
        values, offsets = profile(gray, theta, rho, run, shape, half_width_px=knobs["profile_half_width_px"], step_px=knobs["profile_step_px"], samples=knobs["profile_samples"], xp=xp)
        fit = fit_strip(values, offsets, flank_fraction=knobs["flank_fraction"], initial_width_px=knobs["initial_width_px"])
        candidate = bool(fit.get("fit_ok") and (wanted is None or fit["polarity"] == knobs["polarity"]) and fit["snr"] >= knobs["min_snr"] and fit["r2"] >= knobs["min_r2"]
                         and fit["width_px"] <= knobs["max_width_px"])
        duplicate_of = next((k for k, kept in enumerate(lines) if kept["candidate"] and _separation(kept, theta, rho, run, shape) <= knobs["merge_px"]), None)
        lines.append({"theta_deg": math.degrees(theta), "rho_px": rho, "votes": votes, **{f"run_{k}": v for k, v in run.items()}, **fit,
                      "candidate": candidate and duplicate_of is None, "duplicate_of": duplicate_of, "profile": [float(v) for v in values], "offsets_px": [float(o) for o in offsets]})
    # a rip-stop is a strip as bright as the region's strongest, within a declared fraction; fold creases and second edges are fainter
    strongest = max((abs(line["amplitude"]) for line in lines if line["candidate"]), default=0.0)
    for line in lines:
        line["relative_amplitude"] = abs(line["amplitude"]) / strongest if line.get("fit_ok") and strongest > 0 else float("nan")
        line["accepted"] = bool(line["candidate"] and line["relative_amplitude"] >= knobs["min_relative_amplitude"])
    return {"ridge_threshold": threshold, "ridge_pixels": int(points.shape[0]), "theta_band_deg": [lo, hi], "lines": lines, "pairs": pairs(lines, shape, period_m, knobs)}


def _separation(line: dict[str, Any], theta: float, rho: float, run: dict[str, Any], shape: tuple[int, int]) -> float:
    """Distance from a kept line to a new line at the middle of their shared stretch; inf when the runs do not overlap."""
    lo, hi = max(line["run_start"], run["start"]), min(line["run_end"], run["end"])
    if hi <= lo:
        return float("inf")
    cy, cx = (shape[0] - 1) / 2.0, (shape[1] - 1) / 2.0
    tk, s = math.radians(line["theta_deg"]), 0.5 * (lo + hi)
    py, px = cy + rho * math.sin(theta) + s * math.cos(theta), cx + rho * math.cos(theta) - s * math.sin(theta)
    return abs((px - cx) * math.cos(tk) + (py - cy) * math.sin(tk) - line["rho_px"])


def pairs(lines: list[dict[str, Any]], shape: tuple[int, int], period_m: float, knobs: dict[str, Any]) -> list[dict[str, Any]]:
    """Each accepted strip with its nearest accepted neighbour across it whose run overlaps, their local spacing, and each width scaled by that spacing."""
    accepted = sorted((i for i, line in enumerate(lines) if line["accepted"]), key=lambda k: lines[k]["rho_px"])
    cy, cx = (shape[0] - 1) / 2.0, (shape[1] - 1) / 2.0
    rows = []
    for a, b in zip(accepted, accepted[1:], strict=False):
        la, lb = lines[a], lines[b]
        lo, hi = max(la["run_start"], lb["run_start"]), min(la["run_end"], lb["run_end"])
        if hi - lo < knobs["min_overlap_px"]:
            continue
        ta, tb = math.radians(la["theta_deg"]), math.radians(lb["theta_deg"])
        mid = 0.5 * (lo + hi)
        py = cy + la["rho_px"] * math.sin(ta) + mid * math.cos(ta)
        px = cx + la["rho_px"] * math.cos(ta) - mid * math.sin(ta)
        spacing = abs((px - cx) * math.cos(tb) + (py - cy) * math.sin(tb) - lb["rho_px"])
        rows.append({"line_a": a, "line_b": b, "spacing_px": spacing, "overlap_px": hi - lo, "angle_between_deg": abs(la["theta_deg"] - lb["theta_deg"]),
                     "width_a_px": la["width_px"], "width_b_px": lb["width_px"], "metres_per_px": period_m / spacing,
                     "width_m": 0.5 * (la["width_px"] + lb["width_px"]) * period_m / spacing})
    # a spacing well short of the region's typical strip spacing marks a crease or second edge between two strips
    typical = float(np.median([r["spacing_px"] for r in rows])) if rows else float("nan")
    for r in rows:
        r["spacing_ratio"] = r["spacing_px"] / typical
        r["kept"] = bool(knobs["spacing_ratio_min"] <= r["spacing_ratio"] <= knobs["spacing_ratio_max"] and r["angle_between_deg"] <= knobs["max_angle_between_deg"])
        r["resolution_limited"] = bool(min(r["width_a_px"], r["width_b_px"]) < knobs["resolved_width_px"])
    return rows


def measure(image_rgb: np.ndarray, period_m: float, knobs: dict[str, Any], *, device: bool) -> dict[str, Any]:
    """Strip widths over every declared region of the photograph, pooled into one estimate with its spread."""
    xp = array_module(device)
    h, w = image_rgb.shape[:2]
    luma = xp.asarray(image_rgb[..., :3]).astype(xp.float32) @ xp.asarray(np.array(knobs["luma_weights"], dtype=np.float32))
    regions = []
    for index, region in enumerate(knobs["regions"]):
        roi = region["roi"]
        y0, y1, x0, x1 = int(round(roi[0] * h)), int(round(roi[1] * h)), int(round(roi[2] * w)), int(round(roi[3] * w))
        result = measure_region(xp.ascontiguousarray(luma[y0:y1, x0:x1]), period_m, {**knobs, "region_theta_band_deg": region.get("theta_band_deg")}, xp)
        regions.append({"region": index, "roi_px": [y0, y1, x0, x1], **result})
    kept = [p for r in regions for p in r["pairs"] if p["kept"]]
    widths = np.array([p["width_m"] for p in kept])
    summary = {"pairs_kept": len(kept), "regions": len(regions), "lines_accepted": sum(line["accepted"] for r in regions for line in r["lines"]),
               "resolution_limited_pairs": sum(p["resolution_limited"] for p in kept)}
    if len(widths):
        summary.update(width_m_median=float(np.median(widths)), width_m_p25=float(np.percentile(widths, 25)), width_m_p75=float(np.percentile(widths, 75)),
                       width_m_min=float(widths.min()), width_m_max=float(widths.max()),
                       metres_per_px_median=float(np.median([p["metres_per_px"] for p in kept])))
    return {"image_shape": [h, w], "period_m": period_m, "regions": regions, "summary": summary}
