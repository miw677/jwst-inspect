"""Rim-ripple diagnosis of an SPH crater map: does a concentric ripple follow the particle shells the target was built from, or the surface-map cells?"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from dtlib import damage_layer as dl
from dtlib import sph_crater as sc


def knob_float(name: str, default: float) -> float:
    """A float knob from the environment with a documented default."""
    return float(os.environ.get(name, str(default)))


def shell_radii(scenario: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Shell boundaries and the volume-centroid radius of each shell, as sph_crater builds the target."""
    b = sc.graded_boundaries(float(scenario["dx"]), float(scenario["r_fine"]), float(scenario["radius"]))
    b_in, b_out = b[:-1], b[1:]
    rc = 0.75 * (b_out**4 - b_in**4) / (b_out**3 - b_in**3)
    return b, rc


def radial_residual(height, cell: float, extent: float, bin_m: float, trend_sigma_m: float, xp=None) -> dict[str, np.ndarray]:
    """Azimuthal mean of a map in fine radial bins, on the GPU unless numpy is passed, and its residual after a Gaussian trend in radius."""
    if xp is np:
        from scipy.ndimage import gaussian_filter1d
        host = np.asarray
    else:
        import cupy as xp
        from cupyx.scipy.ndimage import gaussian_filter1d
        host = xp.asnumpy

    h = xp.asarray(height, dtype=xp.float64)
    nb = h.shape[0]
    c = (xp.arange(nb) - nb // 2) * cell
    gx, gy = xp.meshgrid(c, c, indexing="ij")
    r = xp.sqrt(gx**2 + gy**2).ravel()
    flat = h.ravel()
    bins = int(np.floor(extent / bin_m))
    idx = xp.floor(r / bin_m).astype(xp.int64)
    good = xp.isfinite(flat) & (idx < bins)
    count = xp.bincount(idx[good], minlength=bins).astype(xp.float64)
    total = xp.bincount(idx[good], weights=flat[good], minlength=bins)
    centres = (np.arange(bins) + 0.5) * bin_m
    filled = count > 0
    mean = xp.where(filled, total / xp.maximum(count, 1.0), xp.nan)
    # empty fine bins near the centre are interpolated only for the trend, never scored
    m = host(mean)
    ok = host(filled)
    interp = np.interp(centres, centres[ok], m[ok])
    trend = host(gaussian_filter1d(xp.asarray(interp), trend_sigma_m / bin_m, mode="nearest"))
    residual = np.where(ok, m - trend, np.nan)
    return {"r_m": centres, "mean_m": m, "trend_m": trend, "residual_m": residual, "count": host(count)}


def dominant_wavelength(r: np.ndarray, residual: np.ndarray, band_m: tuple[float, float]) -> dict[str, float]:
    """The wavelength of the strongest residual component inside a band, from the periodogram of the scored bins."""
    ok = np.isfinite(residual)
    x, y = r[ok], residual[ok] - np.nanmean(residual[ok])
    lam = np.geomspace(band_m[0], band_m[1], 2048)
    k = 2.0 * np.pi / lam
    phase = np.exp(-1j * np.outer(k, x))
    amp = 2.0 * np.abs(phase @ y) / y.size
    i = int(np.argmax(amp))
    return {"wavelength_m": float(lam[i]), "amplitude_m": float(amp[i]), "rms_m": float(np.sqrt(np.mean(y**2)))}


def shell_harmonic(r: np.ndarray, residual: np.ndarray, boundaries: np.ndarray, window: tuple[float, float]) -> dict[str, float]:
    """First harmonic of the residual folded on the shell phase (0 at a shell's inner boundary), inside a radius window."""
    ok = np.isfinite(residual) & (r >= window[0]) & (r <= window[1])
    i = np.clip(np.searchsorted(boundaries, r[ok], side="right") - 1, 0, len(boundaries) - 2)
    phase = (r[ok] - boundaries[i]) / (boundaries[i + 1] - boundaries[i])
    y = residual[ok] - residual[ok].mean()
    z = np.mean(y * np.exp(-2j * np.pi * phase))
    rms = float(np.sqrt(np.mean(y**2)))
    return {"amplitude_m": float(2.0 * np.abs(z)), "phase_cycles": float(np.angle(z) / (2.0 * np.pi)), "rms_m": rms,
            "coherence": float(2.0 * np.abs(z) / (np.sqrt(2.0) * rms)) if rms > 0 else 0.0, "bins": int(ok.sum())}


def mesh_profile(layer_paths: list[str], patch_prim: str, frame: list, meters_per_unit: float, bin_m: float, trend_sigma_m: float, rmax_m: float, ring_spacing_m: float) -> dict[str, Any]:
    """Radial residual of a written micro-mesh read back through composition: vertex height along the site normal and the corner-normal tilt toward the radius, with their dominant wavelengths."""
    from pxr import Sdf, Usd, UsdGeom

    root = Sdf.Layer.CreateAnonymous("mesh_profile")
    root.subLayerPaths = [str(p) for p in layer_paths]
    stage = Usd.Stage.Open(root)
    prim = stage.GetPrimAtPath(patch_prim)
    mesh = UsdGeom.Mesh(prim)
    xf = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim), dtype=np.float64)
    points = (np.c_[np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64), np.ones(len(mesh.GetPointsAttr().Get()))] @ xf)[:, :3]
    corners = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
    normals = np.asarray(mesh.GetNormalsAttr().Get(), dtype=np.float64) @ xf[:3, :3]
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    center, tangent, bitangent, normal = (np.asarray(v, dtype=np.float64) for v in frame)
    offset = points - center
    u, v = offset @ tangent, offset @ bitangent
    radius = np.hypot(u, v) * meters_per_unit
    height = (offset @ normal) * meters_per_unit
    radial = np.stack((u, v), axis=1) / np.maximum(np.hypot(u, v), 1e-30)[:, None]
    tilt = (normals @ tangent) * radial[corners, 0] + (normals @ bitangent) * radial[corners, 1]
    from scipy.ndimage import gaussian_filter1d

    bins = int(np.floor(rmax_m / bin_m))
    centres = (np.arange(bins) + 0.5) * bin_m
    out = {"vertices": int(len(points)), "corners": int(len(corners)), "bin_m": bin_m}
    for name, r, value in (("height", radius, height), ("normal_tilt", radius[corners], tilt)):
        keep = r < rmax_m
        idx = np.floor(r[keep] / bin_m).astype(np.int64)
        count = np.bincount(idx, minlength=bins)[:bins].astype(np.float64)
        total = np.bincount(idx, weights=value[keep], minlength=bins)[:bins]
        ok = count > 0
        mean = np.where(ok, total / np.maximum(count, 1.0), np.nan)
        trend = gaussian_filter1d(np.interp(centres, centres[ok], mean[ok]), trend_sigma_m / bin_m, mode="nearest")
        residual = np.where(ok, mean - trend, np.nan)
        # rings sit at fixed radii, so only wavelengths above twice the ring spacing are free of their aliases
        out[name] = {"dominant": dominant_wavelength(centres, residual, (max(2.0 * bin_m, 2.0 * ring_spacing_m), trend_sigma_m)), "filled_bins": int(ok.sum())}
    return out


def render_profile(root: Path, name: str, truth: dict[str, Any], bin_m: float, trend_sigma_m: float, rmax_m: float, boundaries: np.ndarray, rim_window_m: tuple[float, float]) -> dict[str, Any]:
    """Luminance of one capture's patch pixels against their radius on the surface, from the distance buffer and the truth's tangent frame, with its residual wavelength and shell harmonic."""
    import json

    import cupy as cp

    root = Path(root)
    sidecar = json.loads((root / f"{name}.sidecar.json").read_text(encoding="utf-8"))
    labels = json.loads((root / sidecar["labels_json"]).read_text(encoding="utf-8"))["annotators"]["instance_id_segmentation"]["idToLabels"]
    # the display buffer every capture carries, so renders with and without HdrColor compare in the same units
    key = "rgb"
    image = cp.asarray(np.load(root / sidecar["buffers"][key]["path"]))[..., :3].astype(cp.float64)
    distance = cp.asarray(np.load(root / sidecar["buffers"]["distance_to_camera"]["path"])).astype(cp.float64)
    ids = cp.asarray(np.load(root / sidecar["buffers"]["instance_id_segmentation"]["path"]))
    wanted = [int(k) for k, v in labels.items() if str(v) == truth["anomaly_prim"]]
    k = sidecar["camera_intrinsics"]
    units = float(sidecar["camera_params"]["metersPerSceneUnit"])
    height, width = distance.shape
    yy, xx = cp.mgrid[:height, :width]
    # the same pinhole ray convention programs.anomaly_visibility.measure_pair uses
    ray = cp.stack(cp.broadcast_arrays((xx + 0.5 - k["cx"]) / k["fx"], -(yy + 0.5 - k["cy"]) / k["fy"], cp.full((height, width), -1.0)), axis=-1)
    ray /= cp.linalg.norm(ray, axis=-1, keepdims=True)
    transform = cp.asarray(sidecar["camera_to_world"], dtype=cp.float64)
    world = (ray @ transform[:3, :3]) * distance[..., None] * units + transform[3, :3] * units
    delta = world - cp.asarray(truth["centroid_world_m"])
    radius = cp.hypot(delta @ cp.asarray(truth["surface_tangent_world"]), delta @ cp.asarray(truth["surface_bitangent_world"]))
    luminance = image @ cp.asarray([0.2126, 0.7152, 0.0722])
    keep = cp.isin(ids, cp.asarray(wanted)) & cp.isfinite(distance) & (radius < rmax_m)
    bins = int(np.floor(rmax_m / bin_m))
    idx = cp.floor(radius[keep] / bin_m).astype(cp.int64)
    count = cp.asnumpy(cp.bincount(idx, minlength=bins)[:bins]).astype(np.float64)
    total = cp.asnumpy(cp.bincount(idx, weights=luminance[keep], minlength=bins)[:bins])
    centres = (np.arange(bins) + 0.5) * bin_m
    ok = count > 0
    mean = np.where(ok, total / np.maximum(count, 1.0), np.nan)
    from scipy.ndimage import gaussian_filter1d

    trend = gaussian_filter1d(np.interp(centres, centres[ok], mean[ok]), trend_sigma_m / bin_m, mode="nearest")
    residual = np.where(ok, mean - trend, np.nan)
    pixel_m = float(np.median(cp.asnumpy(distance[keep]))) * units / float(k["fx"]) if bool(keep.any()) else float("nan")
    return {"view": name, "buffer": key, "residual_units": "8-bit display luminance (amplitude fields carry these units, not metres)", "pixels": int(keep.sum()), "pixel_footprint_m": pixel_m, "bin_m": bin_m,
            "dominant": dominant_wavelength(centres, residual, (max(2.0 * bin_m, 2.0 * pixel_m), trend_sigma_m)),
            "rim_shell_harmonic": shell_harmonic(centres, residual, boundaries, rim_window_m), "r_m": centres.tolist(), "residual": residual.tolist()}


def diagnose(run_dir: Path, converter: Path, scenario: dict[str, Any], metrics_row: dict[str, Any], materials: list[str], substrate: str, coating: list[str],
             factors: list[float], rim_radius_m: float) -> dict[str, Any]:
    """Rebuild the displacement map at several map cells from the same dumps and test whether the ripple's wavelength and phase follow the shells or the cells."""
    import cupy as cp

    dumps = sorted(Path(run_dir).glob("impact.0*.h5"))
    d0 = sc.read_h5(dumps[0], converter, fields=dl.FIRST_DUMP_FIELDS)
    d1 = sc.read_h5(dumps[-1], converter, fields=dl.LAST_DUMP_FIELDS)
    ids = {name: index for index, name in enumerate(materials)}
    target_ids = [ids[substrate], *[ids[name] for name in coating]]
    extent, cell = float(metrics_row["extent"]), float(metrics_row["cell"])
    dx = float(scenario["dx"])
    h_m = float(scenario["sml_factor"]) * dx
    bin_m = dx / knob_float("DT_RIPPLE_BINS_PER_DX", 8.0)
    trend_sigma_m = knob_float("DT_RIPPLE_TREND_SIGMA_H", 2.0) * h_m
    rim_half_m = knob_float("DT_RIPPLE_RIM_HALF_WIDTH_H", 4.0) * h_m
    # wavelengths up to the trend width pass the Gaussian high-pass almost whole, while the crater's own shape sits above it
    band = (2.0 * bin_m, trend_sigma_m)
    boundaries, centroids = shell_radii(scenario)
    x0, x1 = cp.asarray(d0["x"]), cp.asarray(d1["x"])
    mask0 = cp.isin(cp.asarray(d0["material_type"]), cp.asarray(target_ids))
    mask1 = cp.asarray(sc.surface_mask(d1["x"], d1["v"], d1["material_type"], target_ids, 0.0, dl.EJECTA_SPEED_FRAC * float(scenario["speed"])))
    rows, profiles = [], {}
    for f in factors:
        c = f * cell
        hmap0 = sc.surface_map(x0[:, 0], x0[:, 1], x0[:, 2], mask0, extent, c, xp=cp)
        final = sc.surface_map(x1[:, 0], x1[:, 1], x1[:, 2], mask1, extent, c, xp=cp)
        for name, field in (("displacement", final - hmap0), ("initial_surface", hmap0)):
            res = radial_residual(field, c, extent, bin_m, trend_sigma_m)
            whole = dominant_wavelength(res["r_m"], res["residual_m"], band)
            rim = shell_harmonic(res["r_m"], res["residual_m"], boundaries, (rim_radius_m - rim_half_m, rim_radius_m + rim_half_m))
            inner = shell_harmonic(res["r_m"], res["residual_m"], boundaries, (0.0, extent))
            rows.append({"cell_factor": f, "cell_m": c, "field": name, "empty_cells": int(cp.count_nonzero(~cp.isfinite(field))), "dominant_wavelength_m": whole["wavelength_m"],
                         "dominant_amplitude_m": whole["amplitude_m"], "residual_rms_m": whole["rms_m"], "shell_amplitude_rim_m": rim["amplitude_m"], "shell_coherence_rim": rim["coherence"],
                         "shell_phase_rim_cycles": rim["phase_cycles"], "shell_amplitude_map_m": inner["amplitude_m"], "shell_coherence_map": inner["coherence"]})
            profiles[(f, name)] = res
    disp = [row for row in rows if row["field"] == "displacement"]
    lam = np.array([row["dominant_wavelength_m"] for row in disp])
    fac = np.array([row["cell_factor"] for row in disp])
    alpha = float(np.mean(lam / fac))
    beta = float(np.mean(lam))
    misfit_cells = float(np.sqrt(np.mean(((lam - alpha * fac) / lam) ** 2)))
    misfit_fixed = float(np.sqrt(np.mean(((lam - beta) / lam) ** 2)))
    unit = profiles[(1.0, "displacement")] if (1.0, "displacement") in profiles else profiles[(factors[0], "displacement")]
    init = profiles[(1.0, "initial_surface")] if (1.0, "initial_surface") in profiles else profiles[(factors[0], "initial_surface")]
    both = np.isfinite(unit["residual_m"]) & np.isfinite(init["residual_m"]) & (np.abs(unit["r_m"] - rim_radius_m) <= rim_half_m)
    corr = float(np.corrcoef(unit["residual_m"][both], init["residual_m"][both])[0, 1]) if both.sum() > 2 else float("nan")
    verdict = "follows_map_cells" if misfit_cells < misfit_fixed else "fixed_in_metres"
    return {"dx_m": dx, "h_m": h_m, "cell_m": cell, "extent_m": extent, "r_fine_m": float(scenario["r_fine"]), "rim_radius_m": rim_radius_m, "rim_half_width_m": rim_half_m,
            "bin_m": bin_m, "trend_sigma_m": trend_sigma_m, "band_m": list(band), "shells_inside_map": int(np.count_nonzero(boundaries <= extent)) - 1,
            "map_inside_uniform_region": bool(extent <= float(scenario["r_fine"]) + 0.5 * cell), "shell_centroid_spacing_m": float(np.median(np.diff(centroids[centroids <= extent]))),
            "rows": rows, "wavelength_over_cell_fit": alpha, "wavelength_fixed_fit_m": beta, "misfit_follows_cells": misfit_cells, "misfit_fixed_in_metres": misfit_fixed,
            "rim_corr_with_initial_lattice": corr, "verdict": verdict, "profiles": {f"{k[1]}@{k[0]:g}": {kk: vv.tolist() for kk, vv in v.items()} for k, v in profiles.items()}}


def spectrum_peaks(r: np.ndarray, residual: np.ndarray, band_m: tuple[float, float], window_m: tuple[float, float], top: int = 3, points: int = 4096) -> dict[str, Any]:
    """Interior periodogram maxima of a residual inside a radius window, strongest first, with how far the strongest stands above the next."""
    ok = np.isfinite(residual) & (r >= window_m[0]) & (r <= window_m[1])
    x, y = r[ok], residual[ok] - np.mean(residual[ok])
    lam = np.geomspace(band_m[0], band_m[1], points)
    amp = 2.0 * np.abs(np.exp(-1j * np.outer(2.0 * np.pi / lam, x)) @ y) / y.size
    interior = [i for i in range(1, len(amp) - 1) if amp[i] >= amp[i - 1] and amp[i] >= amp[i + 1]]
    order = sorted(interior, key=lambda i: -amp[i])[:top]
    peaks = [{"wavelength_m": float(lam[i]), "amplitude_m": float(amp[i])} for i in order]
    prominence = peaks[0]["amplitude_m"] / peaks[1]["amplitude_m"] if len(peaks) > 1 else float("nan")
    return {"band_m": [float(band_m[0]), float(band_m[1])], "window_m": [float(window_m[0]), float(window_m[1])], "bins": int(ok.sum()), "rms_m": float(np.sqrt(np.mean(y**2))),
            "edge_max": bool(int(np.argmax(amp)) in (0, len(amp) - 1)), "peaks": peaks, "prominence": float(prominence), "lambda_m": lam, "amplitude_m": amp}


def scaling_fit(wavelength_m, dx_m) -> dict[str, Any]:
    """Relative misfit of wavelengths to a fixed multiple of dx against a fixed length, the same test diagnose applies to map cells."""
    lam, dx = np.asarray(wavelength_m, dtype=float), np.asarray(dx_m, dtype=float)
    alpha, beta = float(np.mean(lam / dx)), float(np.mean(lam))
    misfit_dx = float(np.sqrt(np.mean(((lam - alpha * dx) / lam) ** 2)))
    misfit_fixed = float(np.sqrt(np.mean(((lam - beta) / lam) ** 2)))
    return {"lambda_over_dx_fit": alpha, "lambda_fixed_fit_m": beta, "misfit_scales_with_dx": misfit_dx, "misfit_fixed_in_metres": misfit_fixed,
            "verdict": "scales_with_dx" if misfit_dx < misfit_fixed else "fixed_in_metres"}


def convergence_case(run_dir: Path, converter: Path, scenario: dict[str, Any], metrics_row: dict[str, Any], materials: list[str], substrate: str, coating: list[str],
                     frames: dict[str, dict[str, float]], top: int = 3, xp=np) -> dict[str, Any]:
    """Relief spectrum of one resolution of a crater in each named frame (bin, trend width and band upper edge), with the smoothing length its dumps carry."""
    host = np.asarray if xp is np else xp.asnumpy
    dumps = sorted(Path(run_dir).glob("impact.0*.h5"))
    d0 = sc.read_h5(dumps[0], converter, fields=dl.FIRST_DUMP_FIELDS)
    d1 = sc.read_h5(dumps[-1], converter, fields=dl.LAST_DUMP_FIELDS)
    ids = {name: index for index, name in enumerate(materials)}
    target_ids = [ids[substrate], *[ids[name] for name in coating]]
    extent, cell, dx = float(metrics_row["extent"]), float(metrics_row["cell"]), float(scenario["dx"])
    mask0 = np.isin(d0["material_type"], target_ids)
    mask1 = sc.surface_mask(d1["x"], d1["v"], d1["material_type"], target_ids, 0.0, dl.EJECTA_SPEED_FRAC * float(scenario["speed"]))
    x0, x1 = xp.asarray(d0["x"]), xp.asarray(d1["x"])
    field = sc.surface_map(x1[:, 0], x1[:, 1], x1[:, 2], xp.asarray(mask1), extent, cell, xp=xp) - sc.surface_map(x0[:, 0], x0[:, 1], x0[:, 2], xp.asarray(mask0), extent, cell, xp=xp)
    inside = mask1 & (np.hypot(d1["x"][:, 0], d1["x"][:, 1]) <= extent)
    out = {"case": scenario["name"], "dx_m": dx, "cell_m": cell, "extent_m": extent, "sml_factor": float(scenario["sml_factor"]), "h_nominal_m": float(scenario["sml_factor"]) * dx,
           "h_initial_median_m": float(np.median(d0["sml"][mask0])), "h_final_median_m": float(np.median(d1["sml"][inside])), "h_final_p05_m": float(np.percentile(d1["sml"][inside], 5)),
           "h_final_p95_m": float(np.percentile(d1["sml"][inside], 95)), "rim_radius_m": 0.5 * float(metrics_row["rim_diameter"]), "depth_m": float(metrics_row["depth"]), "rim_height_m": float(metrics_row["rim_height"]),
           "empty_cells": int(np.count_nonzero(~np.isfinite(host(field)))), "frames": {}}
    for name, frame in frames.items():
        res = radial_residual(field, cell, extent, frame["bin_m"], frame["trend_sigma_m"], xp=xp)
        # the map holds nothing shorter than two cells, so the band starts at its Nyquist length
        band = (max(2.0 * frame["bin_m"], 2.0 * cell), frame["band_upper_m"])
        spec = spectrum_peaks(res["r_m"], res["residual_m"], band, (0.0, extent), top)
        out["frames"][name] = {**frame, **spec, "r_m": res["r_m"], "residual_m": res["residual_m"]}
    return out


def convergence(cases: list[dict[str, Any]], converter: Path, trend_multiples: list[float], top: int = 3, xp=np) -> dict[str, Any]:
    """Relief spectra of one crater at several resolutions in a frame scaled with each case's dx and h and a frame fixed in metres, and whether the top peak follows dx or a length."""
    bins_per_dx = knob_float("DT_RIPPLE_BINS_PER_DX", 8.0)
    finest = min(float(c["scenario"]["dx"]) for c in cases)
    widest_h = max(float(c["scenario"]["sml_factor"]) * float(c["scenario"]["dx"]) for c in cases)
    results, rows = [], []
    for c in cases:
        s = c["scenario"]
        h = float(s["sml_factor"]) * float(s["dx"])
        frames = {}
        for t in trend_multiples:
            frames[f"scaled_t{t:g}"] = {"trend_h": t, "bin_m": float(s["dx"]) / bins_per_dx, "trend_sigma_m": t * h, "band_upper_m": t * h}
            # the fixed frame uses the finest bin and the widest kernel of the set, so every case is read through the same band in metres
            frames[f"physical_t{t:g}"] = {"trend_h": t, "bin_m": finest / bins_per_dx, "trend_sigma_m": t * widest_h, "band_upper_m": t * widest_h}
        res = convergence_case(c["run_dir"], converter, s, c["metrics_row"], c["materials"], c["substrate"], c["coating"], frames, top, xp)
        results.append(res)
        for name, f in res["frames"].items():
            for rank, p in enumerate(f["peaks"], start=1):
                rows.append({"case": res["case"], "dx_m": res["dx_m"], "h_nominal_m": res["h_nominal_m"], "h_final_median_m": res["h_final_median_m"], "frame": name, "rank": rank,
                             "wavelength_m": p["wavelength_m"], "lambda_over_dx": p["wavelength_m"] / res["dx_m"], "lambda_over_h": p["wavelength_m"] / res["h_nominal_m"],
                             "amplitude_m": p["amplitude_m"], "prominence_top_over_next": f["prominence"], "edge_max": f["edge_max"], "band_lo_m": f["band_m"][0], "band_hi_m": f["band_m"][1]})
    fits = {}
    for name in results[0]["frames"]:
        top_rows = [r for r in rows if r["frame"] == name and r["rank"] == 1]
        dx = np.array([r["dx_m"] for r in top_rows])
        amp = np.array([r["amplitude_m"] for r in top_rows])
        fit = scaling_fit([r["wavelength_m"] for r in top_rows], dx)
        fit["amplitude_log_slope_vs_dx"] = float(np.polyfit(np.log(dx), np.log(amp), 1)[0]) if len(dx) > 1 else float("nan")
        if name.startswith("physical"):
            fit["collapse"] = spectral_collapse([(c["dx_m"], c["frames"][name]["lambda_m"], c["frames"][name]["amplitude_m"]) for c in results])
        fits[name] = fit
    return {"cases": results, "rows": rows, "fits": fits}


def band_convergence(coarse: dict[str, Any], fine: dict[str, Any], tolerance: float, bands: int) -> dict[str, Any]:
    """Residual rms of two resolutions in log-spaced bands of their common band in metres, and the shortest wavelength above which every band agrees within a relative tolerance."""
    lo = max(float(coarse["lambda_m"].min()), float(fine["lambda_m"].min()))
    hi = min(float(coarse["lambda_m"].max()), float(fine["lambda_m"].max()))
    edges = np.geomspace(lo, hi, bands + 1)
    rows = []
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        rms = []
        for spec in (coarse, fine):
            k = (spec["lambda_m"] >= a) & (spec["lambda_m"] < b)
            rms.append(float(np.sqrt(np.mean(spec["amplitude_m"][k] ** 2))))
        ratio = rms[1] / rms[0]
        rows.append({"band_lo_m": float(a), "band_hi_m": float(b), "rms_coarse_m": rms[0], "rms_fine_m": rms[1], "ratio_fine_over_coarse": ratio, "agrees": bool(abs(ratio - 1.0) <= tolerance)})
    # a band counts only when every longer band agrees too, so one lucky band under noise cannot set the edge
    agree = [r["agrees"] for r in rows]
    first = next((i for i in range(len(rows)) if all(agree[i:])), None)
    return {"tolerance": float(tolerance), "bands": rows, "converged_above_m": float(rows[first]["band_lo_m"]) if first is not None else float("nan")}


def spectral_collapse(spectra: list[tuple[float, np.ndarray, np.ndarray]], points: int = 512) -> dict[str, Any]:
    """Mean pairwise correlation of log amplitude spectra read on a common axis in metres and on a common axis in units of dx; numerical content collapses on the second."""
    def mean_corr(axes: list[np.ndarray]) -> tuple[float, list[float]]:
        lo, hi = max(a.min() for a in axes), min(a.max() for a in axes)
        grid = np.geomspace(lo, hi, points)
        logs = [np.interp(np.log(grid), np.log(a), np.log(amp)) for a, (_, _, amp) in zip(axes, spectra, strict=True)]
        pairs = [float(np.corrcoef(logs[i], logs[j])[0, 1]) for i in range(len(logs)) for j in range(i + 1, len(logs))]
        return float(np.mean(pairs)), [float(lo), float(hi)]

    metres, metres_range = mean_corr([lam for _, lam, _ in spectra])
    units, units_range = mean_corr([lam / dx for dx, lam, _ in spectra])
    return {"corr_axis_metres": metres, "range_metres": metres_range, "corr_axis_dx": units, "range_dx": units_range,
            "collapses_on": "dx" if units > metres else "metres"}
