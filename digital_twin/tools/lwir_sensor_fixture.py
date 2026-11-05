#!/usr/bin/env python3
"""Blackbody-plate fixture of the Warp LWIR sensor model: band radiance against two independent Planck integrations, emissivity and optics scaling, the Nyquist MTF, the time-constant step response, and the NEDT noise in temperature units against the configured NEDT, on the full array inside a GPU allocation."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy import integrate

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "src"))

import warp as wp  # noqa: E402

from dtlib import lwir_sensor as ls  # noqa: E402


def knob(name: str, default: str) -> str:
    """Read one environment knob with a documented default."""
    return os.environ.get(name, default)


MODE = knob("DT_RUN_MODE", "full")  # full is the run of record; test shortens the noise stack only
SPEC = PACKAGE / knob("DT_INSPECTOR_SPEC", "interface/v2/inspector_spec_v1_1.yaml")  # specification the sensor is configured from
TEMPS_K = [float(v) for v in knob("DT_LWIR_FIXTURE_TEMPS_K", "50,100,200,300,400,500").split(",")]  # plate temperatures of the band check, plus the NEDT reference
EMISSIVITY = float(knob("DT_LWIR_FIXTURE_EMISSIVITY", "0.5"))  # grey plate emissivity of the linearity check
FRAMES = int(knob("DT_LWIR_FIXTURE_FRAMES", "64" if MODE == "full" else "8"))  # noise stack depth per grade
STEP_K = float(knob("DT_LWIR_FIXTURE_STEP_K", "10"))  # plate temperature step of the lag check, added to the reference
STEP_FRAMES = int(knob("DT_LWIR_FIXTURE_STEP_FRAMES", "6"))  # frames recorded after the step
MTF_DELTA_K = float(knob("DT_LWIR_FIXTURE_MTF_DELTA_K", "1"))  # column and row pattern contrast above the reference
GRADES = knob("DT_LWIR_FIXTURE_GRADES", "industrial,professional,consumer").split(",")  # NEDT grades whose noise is measured
QUAD_EPSREL = float(knob("DT_LWIR_FIXTURE_QUAD_EPSREL", "1e-13"))  # adaptive quadrature tolerance of the reference integral
SERIES_TERMS = int(knob("DT_LWIR_FIXTURE_SERIES_TERMS", "400"))  # terms of the Widger-Woodall series reference
GATE_BAND_RTOL = float(knob("DT_LWIR_GATE_BAND_RTOL", "1e-9"))
GATE_SCALE_RTOL = float(knob("DT_LWIR_GATE_SCALE_RTOL", "1e-12"))
GATE_INVERT_ABS_K = float(knob("DT_LWIR_GATE_INVERT_ABS_K", "1e-9"))
GATE_MTF_ABS = float(knob("DT_LWIR_GATE_MTF_ABS", "1e-9"))
GATE_LAG_ABS = float(knob("DT_LWIR_GATE_LAG_ABS", "1e-9"))
GATE_NETD_RTOL = float(knob("DT_LWIR_GATE_NETD_RTOL", "0.01"))
DEFOCUS_RANGES_M = [float(v) for v in knob("DT_LWIR_FIXTURE_DEFOCUS_RANGES_M", "5,8,25,inf").split(",")]  # target ranges of the defocus check; inf is the far limit
GATE_DEFOCUS_FORMULA_RTOL = float(knob("DT_LWIR_GATE_DEFOCUS_FORMULA_RTOL", "1e-12"))
GATE_DEFOCUS_DIAM_TOL_PX = knob("DT_LWIR_GATE_DEFOCUS_DIAM_TOL_PX", "")  # empty means one supersample, 1 / DT_LWIR_DEFOCUS_SUBSAMPLE
GATE_DEFOCUS_SUM_ABS = float(knob("DT_LWIR_GATE_DEFOCUS_SUM_ABS", "1e-12"))
GATE_DEFOCUS_MTF_ABS = float(knob("DT_LWIR_GATE_DEFOCUS_MTF_ABS", "1e-9"))


def say(msg: str) -> None:
    print(msg, flush=True)


def planck_numpy(lam: float, t: float) -> float:
    """Spectral radiance in W m^-3 sr^-1, written independently of the Warp kernel."""
    return ls.C1 / lam**5 / math.expm1(ls.C2 / (lam * t))


def band_quad(t: float, band: tuple[float, float]) -> float:
    """Reference band radiance by adaptive quadrature."""
    value, _ = integrate.quad(planck_numpy, band[0], band[1], args=(t,), epsabs=0.0, epsrel=QUAD_EPSREL, limit=400)
    return value


def band_series(t: float, band: tuple[float, float]) -> float:
    """Reference band radiance by the Widger-Woodall series for the upper Planck integral."""
    def upper(x: float) -> float:
        n = np.arange(1, SERIES_TERMS + 1, dtype=float)
        return float(np.sum(np.exp(-n * x) * (x**3 / n + 3 * x**2 / n**2 + 6 * x / n**3 + 6 / n**4)))
    x_short, x_long = ls.C2 / (band[0] * t), ls.C2 / (band[1] * t)
    return 2.0 * ls.BOLTZMANN_K**4 * t**4 / (ls.PLANCK_H**3 * ls.LIGHT_C**2) * (upper(x_long) - upper(x_short))


def noise_split(resid: np.ndarray) -> dict[str, float]:
    """Unbiased per-pixel, column and row noise std of a (frames, rows, columns) residual stack by the two-way decomposition of each frame."""
    _, h, w = resid.shape
    x = resid - resid.mean(axis=(1, 2), keepdims=True)
    col, row = x.mean(axis=1, keepdims=True), x.mean(axis=2, keepdims=True)
    e = x - col - row
    var_e = float(e.var(axis=(1, 2)).mean()) / ((1 - 1 / h) * (1 - 1 / w))
    var_c = float(col.var(axis=(1, 2)).mean()) * w / (w - 1) - var_e / h
    var_r = float(row.var(axis=(1, 2)).mean()) * h / (h - 1) - var_e / w
    return {"temporal": math.sqrt(var_e), "column": math.sqrt(max(var_c, 0.0)), "row": math.sqrt(max(var_r, 0.0))}


def json_safe(value):
    """Map non-finite floats to strings so the JSON stays standard."""
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)
    say(f"[LWIR fixture write] {path} rows={len(rows)} sha256={hashlib.sha256(path.read_bytes()).hexdigest()[:16]}")


def main() -> int:
    attempt = Path(os.environ.get("DT_ATTEMPT_ROOT", ""))
    if not (attempt / "attempt.json").is_file():
        raise SystemExit(f"refused: DT_ATTEMPT_ROOT={attempt} carries no attempt.json")
    out = attempt / "outputs"
    started = time.time()
    wp.init()
    if not wp.is_cuda_available():
        raise SystemExit("refused: no CUDA device in this process; run inside a GPU allocation")
    device = wp.get_cuda_device()
    say(f"[LWIR fixture start] mode={MODE} spec={SPEC} device={device} name={device.name} job={os.environ.get('SLURM_JOB_ID', 'absent')} visible={os.environ.get('CUDA_VISIBLE_DEVICES', 'absent')}")
    config = ls.LwirConfig.from_spec(SPEC)
    sensor = ls.LwirSensor(config, device=str(device))
    say(f"[LWIR fixture config] {json.dumps(sensor.describe())}")
    temps = sorted(set(TEMPS_K + [config.reference_temperature_k]))
    gates = []

    # band radiance against two independent integrations
    say(f"[LWIR fixture band] before: {len(temps)} plate temperatures on the full {config.width}x{config.height} array, references scipy quad epsrel={QUAD_EPSREL} and the {SERIES_TERMS}-term series")
    band_rows = []
    for t in temps:
        plate = sensor.scene_radiance(t, 1.0).numpy()
        q, s = band_quad(t, config.band_m), band_series(t, config.band_m)
        row = {"temperature_k": t, "warp_w_m2_sr": float(plate.mean()), "pixel_spread_w_m2_sr": float(plate.max() - plate.min()), "quad_w_m2_sr": q, "series_w_m2_sr": s,
               "rel_err_vs_quad": abs(plate.mean() - q) / q, "rel_err_vs_series": abs(plate.mean() - s) / s, "rel_quad_vs_series": abs(q - s) / s}
        band_rows.append(row)
        say(f"[LWIR fixture band] T={t:.2f} K warp={row['warp_w_m2_sr']:.12e} quad={q:.12e} series={s:.12e} rel_quad={row['rel_err_vs_quad']:.3e} rel_series={row['rel_err_vs_series']:.3e}")
    worst = max(max(r["rel_err_vs_quad"], r["rel_err_vs_series"]) for r in band_rows)
    gates.append({"gate": "band_radiance", "detected": worst, "configured": GATE_BAND_RTOL, "rule": "max relative error against quad and series", "passed": worst <= GATE_BAND_RTOL})
    write_csv(out / "tables/band_radiance.csv", band_rows)

    # emissivity and optics scaling, and the noise-free inversion
    t_ref = config.reference_temperature_k
    full = sensor.scene_radiance(t_ref, 1.0).numpy().mean()
    grey = sensor.scene_radiance(t_ref, EMISSIVITY).numpy().mean()
    gates.append({"gate": "emissivity_scaling", "detected": abs(grey / full - EMISSIVITY) / EMISSIVITY, "configured": GATE_SCALE_RTOL, "rule": "grey plate over blackbody plate equals the emissivity", "passed": abs(grey / full - EMISSIVITY) / EMISSIVITY <= GATE_SCALE_RTOL})
    sensor.reset()
    frame = sensor.step(t_ref, 1.0, noise=False)
    gain = frame["focal_radiance"].mean() / full
    inv_err = float(np.abs(frame["apparent_k"] - t_ref).max())
    gates.append({"gate": "optics_gain", "detected": abs(gain - config.optics_gain) / config.optics_gain, "configured": GATE_SCALE_RTOL, "rule": "focal-plane over scene radiance equals transmission over f-number squared", "passed": abs(gain - config.optics_gain) / config.optics_gain <= GATE_SCALE_RTOL})
    gates.append({"gate": "noise_free_inversion", "detected": inv_err, "configured": GATE_INVERT_ABS_K, "rule": "noise-free apparent temperature of a blackbody plate equals the plate", "passed": inv_err <= GATE_INVERT_ABS_K})
    say(f"[LWIR fixture scaling] emissivity ratio={grey / full:.15f} expected={EMISSIVITY} optics gain={gain:.15f} expected={config.optics_gain:.15f} inversion max err={inv_err:.3e} K")

    # MTF at Nyquist along both axes
    h, w = config.height, config.width
    yy, xx = np.mgrid[0:h, 0:w]
    mtf_rows = []
    r = sensor.settings["psf_radius_px"]
    for axis, parity in (("columns", xx % 2), ("rows", yy % 2)):
        temp = t_ref + MTF_DELTA_K * parity
        focal = sensor.scene_radiance(temp, 1.0, gain=config.optics_gain)
        blurred = sensor.blur(focal).numpy().reshape(h, w)[r:-r, r:-r]
        raw = focal.numpy().reshape(h, w)[r:-r, r:-r]
        measured = float((blurred.max() - blurred.min()) / (raw.max() - raw.min()))
        mtf_rows.append({"axis": axis, "measured_mtf_nyquist": measured, "configured_mtf_nyquist": config.mtf_nyquist, "psf_sigma_px": sensor.psf_sigma_px, "abs_err": abs(measured - config.mtf_nyquist)})
        say(f"[LWIR fixture mtf] {axis} pattern measured={measured:.12f} configured={config.mtf_nyquist} sigma_px={sensor.psf_sigma_px:.6f}")
    worst_mtf = max(row["abs_err"] for row in mtf_rows)
    gates.append({"gate": "mtf_nyquist", "detected": worst_mtf, "configured": GATE_MTF_ABS, "rule": "modulation of a Nyquist pattern after the blur equals the sourced MTF", "passed": worst_mtf <= GATE_MTF_ABS})
    write_csv(out / "tables/mtf.csv", mtf_rows)

    # per-range defocus blur against the thin-lens formula, combined with the lens MTF
    sub = sensor.settings["defocus_subsample"]
    diam_tol = float(GATE_DEFOCUS_DIAM_TOL_PX) if GATE_DEFOCUS_DIAM_TOL_PX else 1.0 / sub
    f, n, s_f, p = config.focal_length_m, config.f_number, config.focus_distance_m, config.pixel_pitch_m
    say(f"[LWIR fixture defocus] before: ranges={DEFOCUS_RANGES_M} m focus={s_f} m f={f} m N={n} pitch={p} m subsample={sub} diameter tol={diam_tol:.6f} px")
    defocus_rows = []
    for s in DEFOCUS_RANGES_M:
        formula_m = f**2 / (n * (s_f - f)) if math.isinf(s) else f**2 * abs(s - s_f) / (n * s * (s_f - f))
        model_m = config.defocus_blur_m(s)
        kernel, area = sensor.defocus_kernel(s)
        kh, kw = kernel.shape
        equiv_px = math.sqrt(4.0 * area / math.pi) if area > 0 else 0.0
        disc_nyq = {"columns": abs(float(np.sum(kernel * ((-1.0) ** np.arange(kw))[None, :]))), "rows": abs(float(np.sum(kernel * ((-1.0) ** np.arange(kh))[:, None])))}
        crop = r + kh // 2
        combined = {}
        for axis, parity in (("columns", xx % 2), ("rows", yy % 2)):
            focal = sensor.scene_radiance(t_ref + MTF_DELTA_K * parity, 1.0, gain=config.optics_gain)
            blurred = sensor.blur(focal, range_m=s).numpy().reshape(h, w)[crop:-crop, crop:-crop]
            raw = focal.numpy().reshape(h, w)[crop:-crop, crop:-crop]
            combined[axis] = float((blurred.max() - blurred.min()) / (raw.max() - raw.min()))
        row = {"range_m": s, "formula_blur_m": formula_m, "model_blur_m": model_m, "formula_blur_px": formula_m / p, "kernel_equiv_diameter_px": equiv_px,
               "diameter_abs_err_px": abs(equiv_px - formula_m / p), "kernel_shape": f"{kh}x{kw}", "kernel_sum": float(kernel.sum()),
               "formula_rel_err": abs(model_m - formula_m) / formula_m if formula_m > 0 else abs(model_m),
               "disc_nyquist_columns": disc_nyq["columns"], "disc_nyquist_rows": disc_nyq["rows"],
               "combined_mtf_columns": combined["columns"], "combined_mtf_rows": combined["rows"],
               "expected_mtf_columns": config.mtf_nyquist * disc_nyq["columns"], "expected_mtf_rows": config.mtf_nyquist * disc_nyq["rows"]}
        row["combined_mtf_abs_err"] = max(abs(row["combined_mtf_columns"] - row["expected_mtf_columns"]), abs(row["combined_mtf_rows"] - row["expected_mtf_rows"]))
        defocus_rows.append(row)
        say(f"[LWIR fixture defocus] s={s} m formula={formula_m:.9e} m ({formula_m / p:.9f} px) model={model_m:.9e} m kernel={kh}x{kw} equiv diameter={equiv_px:.9f} px sum={row['kernel_sum']:.15f} "
            f"combined mtf cols={combined['columns']:.9f} rows={combined['rows']:.9f} expected cols={row['expected_mtf_columns']:.9f} rows={row['expected_mtf_rows']:.9f}")
    at_focus = [row for row in defocus_rows if row["range_m"] == s_f]
    gates.append({"gate": "defocus_formula", "detected": max(row["formula_rel_err"] for row in defocus_rows), "configured": GATE_DEFOCUS_FORMULA_RTOL, "rule": "model blur equals f^2 |s - s_f| / (N s (s_f - f)) at every range", "passed": max(row["formula_rel_err"] for row in defocus_rows) <= GATE_DEFOCUS_FORMULA_RTOL})
    gates.append({"gate": "defocus_diameter", "detected": max(row["diameter_abs_err_px"] for row in defocus_rows), "configured": diam_tol, "rule": "area-equivalent diameter of the rasterised disc equals the formula blur in pixels", "passed": max(row["diameter_abs_err_px"] for row in defocus_rows) <= diam_tol})
    gates.append({"gate": "defocus_kernel_sum", "detected": max(abs(row["kernel_sum"] - 1.0) for row in defocus_rows), "configured": GATE_DEFOCUS_SUM_ABS, "rule": "defocus kernel conserves flux", "passed": max(abs(row["kernel_sum"] - 1.0) for row in defocus_rows) <= GATE_DEFOCUS_SUM_ABS})
    gates.append({"gate": "defocus_identity_at_focus", "detected": len(at_focus), "configured": 1, "rule": "a target at the focus distance gets a 1x1 kernel", "passed": len(at_focus) == 1 and at_focus[0]["kernel_shape"] == "1x1"})
    gates.append({"gate": "defocus_combined_mtf", "detected": max(row["combined_mtf_abs_err"] for row in defocus_rows), "configured": GATE_DEFOCUS_MTF_ABS, "rule": "Nyquist modulation after MTF and defocus equals mtf_nyquist times the disc Nyquist response", "passed": max(row["combined_mtf_abs_err"] for row in defocus_rows) <= GATE_DEFOCUS_MTF_ABS})
    write_csv(out / "tables/defocus.csv", defocus_rows)

    # time-constant step response
    sensor.reset()
    l1 = sensor.step(t_ref, 1.0, noise=False)["lagged_radiance"].mean()
    l2 = sensor.scene_radiance(t_ref + STEP_K, 1.0, gain=config.optics_gain).numpy().mean()
    lag_rows = []
    for k in range(1, STEP_FRAMES + 1):
        got = sensor.step(t_ref + STEP_K, 1.0, noise=False)["lagged_radiance"].mean()
        frac = (got - l1) / (l2 - l1)
        expect = 1.0 - math.exp(-(k / config.frame_rate_hz) / config.time_constant_s)
        lag_rows.append({"frame_after_step": k, "t_s": k / config.frame_rate_hz, "measured_fraction": frac, "first_order_fraction": expect, "abs_err": abs(frac - expect)})
        say(f"[LWIR fixture lag] frame {k} t={k / config.frame_rate_hz:.6f} s response={frac:.12f} first-order={expect:.12f}")
    worst_lag = max(row["abs_err"] for row in lag_rows)
    gates.append({"gate": "time_constant_lag", "detected": worst_lag, "configured": GATE_LAG_ABS, "rule": "step response equals 1 - exp(-t/tau) at frame times", "passed": worst_lag <= GATE_LAG_ABS})
    write_csv(out / "tables/lag.csv", lag_rows)

    # NEDT noise in temperature units, per grade
    noise_rows = []
    sample = None
    for grade in GRADES:
        cfg = ls.LwirConfig.from_spec(SPEC, grade=grade)
        sen = ls.LwirSensor(cfg, device=str(device))
        say(f"[LWIR fixture noise] before: grade={grade} netd_f1={cfg.netd_f1_k} K expected lens-referred={cfg.netd_lens_k:.9f} K frames={FRAMES} pixels={cfg.width * cfg.height} seed={sen.settings['seed']}")
        stack = np.empty((FRAMES, cfg.height, cfg.width))
        clamped = 0
        t0 = time.time()
        for f in range(FRAMES):
            res = sen.step(t_ref, 1.0, noise=True)
            stack[f] = res["apparent_k"]
            clamped += res["clamped_low"] + res["clamped_high"]
            if f % max(1, FRAMES // 4) == 0 or f == FRAMES - 1:
                say(f"[LWIR fixture noise] grade={grade} frame {f + 1}/{FRAMES} elapsed={time.time() - t0:.2f} s frame_std={stack[f].std(ddof=1):.6f} K")
        wp.synchronize()
        split = noise_split(stack - t_ref)
        spatial = float(np.mean([stack[f].std(ddof=1) for f in range(FRAMES)]))
        mean_bias = float(stack.mean() - t_ref)
        row = {"grade": grade, "netd_f1_k": cfg.netd_f1_k, "configured_netd_lens_k": cfg.netd_lens_k, "temporal_std_k": split["temporal"], "spatial_std_k": spatial, "mean_bias_k": mean_bias,
               "rel_err_temporal": abs(split["temporal"] - cfg.netd_lens_k) / cfg.netd_lens_k, "frames": FRAMES, "pixels": cfg.width * cfg.height, "clamped": clamped,
               "seconds_per_frame": (time.time() - t0) / FRAMES}
        for term in ("column", "row"):
            configured = sen.noise[term]
            row[f"configured_{term}_lens_k"] = None if configured is None else configured["netd_lens_k"]
            row[f"{term}_std_k"] = split[term]
            row[f"rel_err_{term}"] = None if configured is None else abs(split[term] - configured["netd_lens_k"]) / configured["netd_lens_k"]
        noise_rows.append(row)
        say(f"[LWIR fixture noise] after: grade={grade} temporal std={split['temporal']:.9f} K column std={split['column']:.9f} K row std={split['row']:.9f} K configured temporal={cfg.netd_lens_k:.9f} K column={row['configured_column_lens_k']} row={row['configured_row_lens_k']} rel err temporal={row['rel_err_temporal']:.3e} bias={mean_bias:.3e} K clamped={clamped}")
        gates.append({"gate": f"netd_{grade}", "detected": row["rel_err_temporal"], "configured": GATE_NETD_RTOL, "rule": "per-pixel temporal noise std in K, after the column and row split, equals netd_f1 (f/#)^2 / tau", "passed": row["rel_err_temporal"] <= GATE_NETD_RTOL and clamped == 0})
        for term in ("column", "row"):
            if row[f"rel_err_{term}"] is not None:
                gates.append({"gate": f"{term}_{grade}", "detected": row[f"rel_err_{term}"], "configured": GATE_NETD_RTOL, "rule": f"{term} noise std in K equals its f/1 limit times (f/#)^2 / tau", "passed": row[f"rel_err_{term}"] <= GATE_NETD_RTOL and clamped == 0})
            else:
                say(f"[LWIR fixture noise] grade={grade} publishes no {term} limit (gap G-LWIR-16); measured {term} std {split[term]:.3e} K, expected zero")
                gates.append({"gate": f"{term}_{grade}_absent", "detected": split[term], "configured": GATE_NETD_RTOL * cfg.netd_lens_k, "rule": f"a grade without a {term} limit carries no {term} term", "passed": split[term] <= GATE_NETD_RTOL * cfg.netd_lens_k})
        if sample is None:
            sample = stack[0] - t_ref
    write_csv(out / "tables/noise.csv", noise_rows)
    write_csv(out / "tables/gates.csv", gates)

    # figure with sidecar
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    tt = [row["temperature_k"] for row in band_rows]
    axes[0].semilogy(tt, [row["warp_w_m2_sr"] for row in band_rows], "o-", color="#76b900", label="Warp quadrature")
    axes[0].semilogy(tt, [row["quad_w_m2_sr"] for row in band_rows], "x", color="k", label="scipy quad")
    axes[0].set(xlabel="plate temperature (K)", ylabel="8 to 14 um band radiance (W m^-2 sr^-1)", title="Band radiance")
    axes[0].legend()
    axes[1].hist(sample.ravel() * 1e3, bins=120, color="#76b900")
    axes[1].axvline(-noise_rows[0]["configured_netd_lens_k"] * 1e3, color="k", ls="--")
    axes[1].axvline(noise_rows[0]["configured_netd_lens_k"] * 1e3, color="k", ls="--", label="configured NEDT")
    axes[1].set(xlabel="apparent minus plate temperature (mK)", ylabel="pixels", title=f"One frame, grade {noise_rows[0]['grade']}")
    axes[1].legend()
    axes[2].plot([row["t_s"] * 1e3 for row in lag_rows], [row["measured_fraction"] for row in lag_rows], "o", color="#76b900", label="model")
    ts = np.linspace(0, lag_rows[-1]["t_s"], 200)
    axes[2].plot(ts * 1e3, 1 - np.exp(-ts / config.time_constant_s), "k-", label="1 - exp(-t/tau)")
    axes[2].set(xlabel="time after step (ms)", ylabel="response fraction", title="Time-constant lag")
    axes[2].legend()
    fig.tight_layout()
    fig_path = out / "figures/lwir_fixture.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=120)
    sidecar = {"figure": str(fig_path), "band_radiance": band_rows, "noise": noise_rows, "lag": lag_rows, "mtf": mtf_rows, "defocus": defocus_rows, "spec": str(SPEC)}
    fig_path.with_suffix(".sidecar.json").write_text(json.dumps(json_safe(sidecar), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    say(f"[LWIR fixture figure] {fig_path}")

    commit = subprocess.run(["git", "-C", str(PACKAGE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", str(PACKAGE), "status", "--porcelain", "--", "src", "tools", "interface"], capture_output=True, text=True).stdout.strip())
    for g in gates:
        g["passed"] = bool(g["passed"])
    summary = {"schema": "lwir_sensor_fixture_v1", "mode": MODE, "job": os.environ.get("SLURM_JOB_ID"), "commit": commit, "dirty": dirty, "spec": str(SPEC),
               "spec_sha256": hashlib.sha256(SPEC.read_bytes()).hexdigest(), "device": {"name": device.name, "ordinal": device.ordinal, "visible": os.environ.get("CUDA_VISIBLE_DEVICES")},
               "config": sensor.describe(), "gates": gates, "passed": all(g["passed"] for g in gates), "elapsed_s": time.time() - started, "warp": wp.__version__}
    (out / "run_summary.json").write_text(json.dumps(json_safe(summary), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for g in gates:
        g["passed"] = bool(g["passed"])
        say(f"[LWIR fixture gate] {g['gate']} detected={g['detected']:.3e} configured={g['configured']:.3e} {'PASS' if g['passed'] else 'FAIL'}")
    say(f"[LWIR fixture done] passed={summary['passed']} gates={sum(g['passed'] for g in gates)}/{len(gates)} elapsed={summary['elapsed_s']:.1f} s summary={out / 'run_summary.json'}")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
