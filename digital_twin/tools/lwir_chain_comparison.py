#!/usr/bin/env python3
"""Term-by-term comparison of the two LWIR camera chains on one radiance image from dtlib.lwir.render: session A's lwir.sensor_frame against lwir_sensor.camera_frame configured from the inspector specification v1.1 with matched lens and noise limits, reporting the MTF, defocus, lag, NEDT scaling and the temporal, column and row noise split (D-apmc5-370)."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "src"))
sys.path.insert(0, str(PACKAGE / "tools"))

import cupy as cp  # noqa: E402
import warp as wp  # noqa: E402
from lwir_sensor_fixture import json_safe, noise_split  # noqa: E402

from dtlib import lwir  # noqa: E402
from dtlib import lwir_sensor as ls  # noqa: E402


def knob(name: str, default: str) -> str:
    """Read one environment knob with a documented default."""
    return os.environ.get(name, default)


MODE = knob("DT_RUN_MODE", "full")  # full is the run of record; test shortens the noise stacks only
SPEC = PACKAGE / knob("DT_INSPECTOR_SPEC", "interface/v2/inspector_spec_v1_1.yaml")  # specification the camera chain is configured from
FRAMES = int(knob("DT_LWIR_COMPARE_FRAMES", "64" if MODE == "full" else "8"))  # noise stack depth per chain
DELTA_K = float(knob("DT_LWIR_COMPARE_DELTA_K", "10"))  # hot half of the plate above the NEDT reference temperature
EMISSIVITY = float(knob("DT_LWIR_COMPARE_EMISSIVITY", "1.0"))  # plate emissivity on both faces
DEFOCUS_RANGE_M = float(knob("DT_LWIR_COMPARE_DEFOCUS_RANGE_M", "5"))  # second plate range, off the focus distance, for the defocus term
PLATE_HALF_SPAN = float(knob("DT_LWIR_COMPARE_PLATE_HALF_SPAN", "2"))  # plate half width in units of its range, so it fills the field
LSF_HALF_PX = int(knob("DT_LWIR_COMPARE_LSF_HALF_PX", "32"))  # half window of the line spread function around the edge
NOISE_MARGIN_PX = int(knob("DT_LWIR_COMPARE_NOISE_MARGIN_PX", "16"))  # columns kept clear of the edge and the image border in the noise split
TGRID_SPAN_K = float(knob("DT_LWIR_COMPARE_TGRID_SPAN_K", "20"))  # temperature grid margin of the lwir.radiance_to_temperature inversion
TGRID_STEP_K = float(knob("DT_LWIR_COMPARE_TGRID_STEP_K", "0.001"))  # temperature grid step of that inversion
GATE_RENDER_RTOL = float(knob("DT_LWIR_GATE_RENDER_RTOL", "1e-6"))  # float32 face radiance in lwir.render against the float64 band integral
GATE_NOISE_RTOL = float(knob("DT_LWIR_GATE_NETD_RTOL", "0.01"))
GATE_MTF_ABS = float(knob("DT_LWIR_GATE_MTF_ABS", "1e-9"))


def say(msg: str) -> None:
    print(msg, flush=True)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)
    say(f"[LWIR compare write] {path} rows={len(rows)} sha256={hashlib.sha256(path.read_bytes()).hexdigest()[:16]}")


def plate_mesh(range_m: float, device: str):
    """Two blackbody half plates facing the camera at range_m, the hot half on the image left, split at the optical axis."""
    half = PLATE_HALF_SPAN * range_m
    z = -range_m
    pts = np.array([[-half, -half, z], [0, -half, z], [0, half, z], [-half, half, z], [half, -half, z], [half, half, z]], dtype=np.float32)
    tris = np.array([[0, 1, 2], [0, 2, 3], [1, 4, 5], [1, 5, 2]], dtype=np.int32)
    n = np.cross(pts[tris[:, 1]] - pts[tris[:, 0]], pts[tris[:, 2]] - pts[tris[:, 0]])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    mesh = wp.Mesh(points=wp.array(pts, dtype=wp.vec3, device=device), indices=wp.array(tris.reshape(-1), dtype=wp.int32, device=device))
    hot = np.array([1, 1, 0, 0], dtype=bool)
    return mesh, wp.array(n.astype(np.float32), dtype=wp.vec3, device=device), hot


def lsf_nyquist(radiance: np.ndarray, centre: int) -> tuple[float, float]:
    """Nyquist modulation of the edge's line spread function and the 10 to 90 percent edge width in pixels, from the row-mean radiance profile."""
    esf = radiance.mean(axis=0)
    lsf = -np.diff(esf[centre - LSF_HALF_PX:centre + LSF_HALF_PX + 1])
    mod = abs(float(np.sum(lsf * (-1.0) ** np.arange(lsf.size)) / np.sum(lsf)))
    seg = esf[centre - LSF_HALF_PX:centre + LSF_HALF_PX + 1]
    frac = (seg[0] - seg) / (seg[0] - seg[-1])

    def crossing(level: float) -> float:
        # first upward crossing, so ringing of a diffraction edge cannot fold the interpolation
        i = int(np.argmax(frac >= level))
        return i - 1 + (level - frac[i - 1]) / (frac[i] - frac[i - 1])

    return mod, float(crossing(0.9) - crossing(0.1))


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
    dev = str(device)
    say(f"[LWIR compare start] mode={MODE} spec={SPEC} device={device} name={device.name} job={os.environ.get('SLURM_JOB_ID', 'absent')} visible={os.environ.get('CUDA_VISIBLE_DEVICES', 'absent')} cupy={cp.__version__}")
    cfg = ls.LwirConfig.from_spec(SPEC)
    seed = ls.knobs()["seed"]
    a_knobs = lwir.lwir_knobs(MODE)
    a_default_t_ref = a_knobs["t_ref_k"]
    a_knobs["t_ref_k"] = cfg.reference_temperature_k
    lo, hi = cfg.band_m
    lens = {"f_number": cfg.f_number, "transmission": cfg.transmission}
    noise_mk = {"temporal": cfg.netd_f1_k * 1e3, "column": cfg.column_f1_k * 1e3, "row": cfg.row_f1_k * 1e3}
    say(f"[LWIR compare match] lens {cfg.lens} f/{cfg.f_number} tau={cfg.transmission}; noise_mk={noise_mk} grade={cfg.netd_grade}; sensor_frame t_ref {a_default_t_ref} K by default, matched to {cfg.reference_temperature_k} K; lwir.render band_samples={a_knobs['band_samples']} max_bounces={a_knobs['max_bounces']}")
    t_ref, t_hot = cfg.reference_temperature_k, cfg.reference_temperature_k + DELTA_K
    nx, ny = cfg.width, cfg.height
    centre = nx // 2
    gates, terms = [], []

    # one radiance image per range from session A's renderer
    renders = {}
    for range_m in (cfg.focus_distance_m, DEFOCUS_RANGE_M):
        say(f"[LWIR compare render] before: plate at {range_m} m, hot {t_hot} K left of the axis, reference {t_ref} K right, emissivity {EMISSIVITY}, {nx}x{ny} rays, focal {cfg.focal_length_m} m pitch {cfg.pixel_pitch_m} m")
        mesh, tri_n, hot = plate_mesh(range_m, dev)
        face_t = np.where(hot, t_hot, t_ref)
        face_rad = lwir.band_radiance(face_t, lo, hi, a_knobs["band_samples"])
        origins, dirs = lwir.camera_rays([0, 0, 0], [0, 0, -1], [0, 1, 0], cfg.focal_length_m, cfg.pixel_pitch_m, nx, ny)
        ones = wp.array(np.ones(4, dtype=np.int32), dtype=wp.int32, device=dev)
        zeros = wp.array(np.zeros(4, dtype=np.int32), dtype=wp.int32, device=dev)
        t0 = time.time()
        rendered = lwir.render(mesh, tri_n, ones, zeros, [EMISSIVITY], [EMISSIVITY], face_rad, np.ones(4, dtype=np.int32), origins, dirs, a_knobs, device=dev)
        rad = rendered[0].reshape(ny, nx)
        expect = np.where(np.arange(nx)[None, :] < centre, EMISSIVITY * face_rad[0], EMISSIVITY * face_rad[2])
        err = float(np.max(np.abs(rad - expect) / expect))
        say(f"[LWIR compare render] after: {time.time() - t0:.3f} s, radiance {rad.min():.6f} to {rad.max():.6f} W m^-2 sr^-1, missed rays {int(np.count_nonzero(rendered[1] < 0))}, unknown share max {rendered[2].max():.3e}, max rel err against the band integral {err:.3e}")
        gates.append({"gate": f"render_plate_{range_m:g}m", "detected": err, "configured": GATE_RENDER_RTOL, "rule": "lwir.render radiance of each half equals eps B(T) of that half", "passed": err <= GATE_RENDER_RTOL and int(np.count_nonzero(rendered[1] < 0)) == 0})
        renders[range_m] = rendered

    rendered = renders[cfg.focus_distance_m]
    rad = rendered[0].reshape(ny, nx)
    rad_gpu = cp.asarray(rad)

    # noise-free chains
    a_clean, a_info = lwir.sensor_frame(rad_gpu, lens, dict.fromkeys(noise_mk, 0.0), lo, hi, cfg.pixel_pitch_m, a_knobs, cp.random.RandomState(seed), xp=cp)
    a_clean = cp.asnumpy(a_clean)
    clean = {}
    for range_m, r in renders.items():
        sen = ls.LwirSensor(cfg, device=dev)
        res = ls.camera_frame(sen, r, range_m, noise=False)
        clean[range_m] = {"radiance": res["focal_radiance"] / cfg.optics_gain, "apparent": res["apparent_k"], "blur_px": res["defocus_blur_px"], "sensor": sen}

    # MTF and defocus terms
    a_mod, a_width = lsf_nyquist(a_clean, centre)
    b_mod, b_width = lsf_nyquist(clean[cfg.focus_distance_m]["radiance"], centre)
    d_mod, d_width = lsf_nyquist(clean[DEFOCUS_RANGE_M]["radiance"], centre)
    disc, _ = clean[DEFOCUS_RANGE_M]["sensor"].defocus_kernel(DEFOCUS_RANGE_M)
    marginal = disc.sum(axis=0)
    disc_nyq = abs(float(np.sum(marginal * (-1.0) ** np.arange(marginal.size))))
    say(f"[LWIR compare mtf] sensor_frame analytic Nyquist MTF {a_info['mtf_nyquist']:.6f} (diffraction at {0.5 * (lo + hi) * 1e6:.1f} um and f/{cfg.f_number} times the pixel aperture), edge-measured {a_mod:.6f}, edge 10-90 width {a_width:.4f} px")
    say(f"[LWIR compare mtf] camera_frame catalog Nyquist MTF {cfg.mtf_nyquist:.6f} (lens fact), edge-measured {b_mod:.6f}, width {b_width:.4f} px; at {DEFOCUS_RANGE_M} m blur {clean[DEFOCUS_RANGE_M]['blur_px']:.4f} px, expected {cfg.mtf_nyquist * disc_nyq:.6f}, measured {d_mod:.6f}, width {d_width:.4f} px")
    gates.append({"gate": "camera_frame_mtf", "detected": abs(b_mod - cfg.mtf_nyquist), "configured": GATE_MTF_ABS, "rule": "edge-measured Nyquist modulation at the focus distance equals the lens MTF fact", "passed": abs(b_mod - cfg.mtf_nyquist) <= GATE_MTF_ABS})
    gates.append({"gate": "camera_frame_defocus_mtf", "detected": abs(d_mod - cfg.mtf_nyquist * disc_nyq), "configured": GATE_MTF_ABS, "rule": "edge-measured Nyquist modulation off focus equals the MTF times the disc response", "passed": abs(d_mod - cfg.mtf_nyquist * disc_nyq) <= GATE_MTF_ABS})
    terms += [
        {"term": "mtf_nyquist", "sensor_frame": a_info["mtf_nyquist"], "camera_frame": cfg.mtf_nyquist, "difference": cfg.mtf_nyquist - a_info["mtf_nyquist"], "unit": "modulation", "note": "sensor_frame: circular-aperture diffraction at the band centre times the pixel aperture; camera_frame: the catalogued lens MTF at Nyquist on axis, no separate pixel aperture"},
        {"term": "mtf_nyquist_edge_measured", "sensor_frame": a_mod, "camera_frame": b_mod, "difference": b_mod - a_mod, "unit": "modulation", "note": f"line spread function of the rendered edge, window +-{LSF_HALF_PX} px"},
        {"term": "edge_width_10_90", "sensor_frame": a_width, "camera_frame": b_width, "difference": b_width - a_width, "unit": "px", "note": "at the focus distance"},
        {"term": "defocus_blur", "sensor_frame": 0.0, "camera_frame": clean[DEFOCUS_RANGE_M]["blur_px"], "difference": clean[DEFOCUS_RANGE_M]["blur_px"], "unit": "px", "note": f"plate at {DEFOCUS_RANGE_M} m against the {cfg.focus_distance_m} m focus; sensor_frame has no range input"},
        {"term": "mtf_nyquist_edge_measured_defocus", "sensor_frame": a_mod, "camera_frame": d_mod, "difference": d_mod - a_mod, "unit": "modulation", "note": f"plate at {DEFOCUS_RANGE_M} m"},
        {"term": "boundary_column0_apparent", "sensor_frame": float(lwir.radiance_to_temperature(a_clean[:, 0].mean(), lo, hi, a_knobs["band_samples"], np.arange(t_ref - TGRID_SPAN_K, t_hot + TGRID_SPAN_K, TGRID_STEP_K))), "camera_frame": float(clean[cfg.focus_distance_m]["apparent"][:, 0].mean()), "difference": None, "unit": "K", "note": f"hot plate {t_hot} K at the left border: sensor_frame's FFT blur wraps the right border in, camera_frame clamps"},
    ]
    terms[-1]["difference"] = terms[-1]["camera_frame"] - terms[-1]["sensor_frame"]

    # lag term: a uniform reference frame, then the edge frame
    lag = ls.LwirSensor(cfg, device=dev)
    ls.camera_frame(lag, np.full(nx * ny, float(face_rad[2]) * EMISSIVITY), cfg.focus_distance_m, noise=False)
    step = ls.camera_frame(lag, rendered, cfg.focus_distance_m, noise=False)
    hot_cols = slice(NOISE_MARGIN_PX, centre - NOISE_MARGIN_PX)
    target = clean[cfg.focus_distance_m]["radiance"][:, hot_cols].mean()
    first = step["focal_radiance"][:, hot_cols].mean() / cfg.optics_gain
    base = float(face_rad[2]) * EMISSIVITY
    frac = (first - base) / (target - base)
    say(f"[LWIR compare lag] first frame after a {DELTA_K} K step reaches {frac:.9f} of the step; 1 - exp(-1/(rate tau)) = {lag.alpha:.9f}; sensor_frame has no lag (1.0)")
    terms.append({"term": "lag_first_frame_fraction", "sensor_frame": 1.0, "camera_frame": frac, "difference": frac - 1.0, "unit": "fraction", "note": f"{cfg.time_constant_s} s time constant at {cfg.frame_rate_hz} Hz"})

    # NEDT scaling term
    scale_a = a_info["nedt_scale"]
    dl_dt_default = float(lwir.band_radiance(a_default_t_ref + 0.5, lo, hi, a_knobs["band_samples"]) - lwir.band_radiance(a_default_t_ref - 0.5, lo, hi, a_knobs["band_samples"]))
    sen = clean[cfg.focus_distance_m]["sensor"]
    terms += [
        {"term": "nedt_lens_scale", "sensor_frame": scale_a, "camera_frame": 1.0 / cfg.optics_gain, "difference": 1.0 / cfg.optics_gain - scale_a, "unit": "factor", "note": "(f/#)^2 over transmission in both"},
        {"term": "band_slope_at_t_ref", "sensor_frame": a_info["dl_dt_w_m2_sr_k"], "camera_frame": sen.slope_ref, "difference": sen.slope_ref - a_info["dl_dt_w_m2_sr_k"], "unit": "W m^-2 sr^-1 K^-1", "note": f"sensor_frame: 1 K central difference of a {a_knobs['band_samples']}-sample trapezoid at the matched {t_ref} K; camera_frame: analytic derivative on {ls.knobs()['band_nodes']} Gauss-Legendre nodes"},
        {"term": "band_slope_default_t_ref", "sensor_frame": dl_dt_default, "camera_frame": sen.slope_ref, "difference": sen.slope_ref - dl_dt_default, "unit": "W m^-2 sr^-1 K^-1", "note": f"sensor_frame at its own default {a_default_t_ref} K instead of the datasheet's {t_ref} K"},
    ]

    # noise split on the reference half
    cols = slice(centre + NOISE_MARGIN_PX, nx - NOISE_MARGIN_PX)
    t_grid = np.arange(t_ref - TGRID_SPAN_K, t_hot + TGRID_SPAN_K, TGRID_STEP_K)
    a_clean_k = lwir.radiance_to_temperature(a_clean[:, cols], lo, hi, a_knobs["band_samples"], t_grid)
    # radiance_to_temperature rebuilds its band table on every call, a host-bound cost per frame; build the table once with lwir.band_radiance and interpolate on the device, checked against the function itself
    table_gpu, grid_gpu = cp.asarray(lwir.band_radiance(t_grid, lo, hi, a_knobs["band_samples"])), cp.asarray(t_grid)

    def a_invert(radiance_gpu):
        return cp.asnumpy(cp.interp(cp.ascontiguousarray(radiance_gpu), table_gpu, grid_gpu))

    inv_err = float(np.max(np.abs(a_invert(cp.asarray(a_clean[:, cols])) - a_clean_k)))
    say(f"[LWIR compare noise] device table inversion against lwir.radiance_to_temperature on the clean frame: max abs difference {inv_err:.3e} K over {t_grid.size} grid temperatures")
    gates.append({"gate": "sensor_frame_inversion_table", "detected": inv_err, "configured": GATE_MTF_ABS, "rule": "the once-built device table inverts as lwir.radiance_to_temperature does", "passed": inv_err <= GATE_MTF_ABS})
    rs = cp.random.RandomState(seed)
    stacks = {"sensor_frame": np.empty((FRAMES, ny, cols.stop - cols.start)), "camera_frame": np.empty((FRAMES, ny, cols.stop - cols.start))}
    noisy_sensor = ls.LwirSensor(cfg, device=dev)
    say(f"[LWIR compare noise] before: {FRAMES} frames per chain, residual against each chain's noise-free frame on columns {cols.start} to {cols.stop - 1} at {t_ref} K, seed {seed}")
    t0 = time.time()
    for f in range(FRAMES):
        a_noisy, a_noisy_info = lwir.sensor_frame(rad_gpu, lens, noise_mk, lo, hi, cfg.pixel_pitch_m, a_knobs, rs, xp=cp)
        stacks["sensor_frame"][f] = a_invert(a_noisy[:, cols]) - a_clean_k
        res = ls.camera_frame(noisy_sensor, rendered, cfg.focus_distance_m, noise=True)
        stacks["camera_frame"][f] = res["apparent_k"][:, cols] - clean[cfg.focus_distance_m]["apparent"][:, cols]
        if f % max(1, FRAMES // 4) == 0 or f == FRAMES - 1:
            say(f"[LWIR compare noise] frame {f + 1}/{FRAMES} elapsed {time.time() - t0:.2f} s, frame std sensor_frame {stacks['sensor_frame'][f].std():.6f} K camera_frame {stacks['camera_frame'][f].std():.6f} K, applied {res['noise_terms']}")
    splits = {k: noise_split(v) for k, v in stacks.items()}
    for term in ls.NOISE_TERMS:
        mine = sen.noise[term]["sigma_focal_w_m2_sr"] / cfg.optics_gain
        terms.append({"term": f"sigma_scene_{term}", "sensor_frame": a_noisy_info["sigma_radiance"][term], "camera_frame": mine, "difference": mine - a_noisy_info["sigma_radiance"][term], "unit": "W m^-2 sr^-1", "note": "scene-referred radiance sigma"})
    for term in ls.NOISE_TERMS:
        configured = sen.noise[term]["netd_lens_k"]
        a_v, b_v = splits["sensor_frame"][term], splits["camera_frame"][term]
        terms.append({"term": f"noise_{term}_measured", "sensor_frame": a_v, "camera_frame": b_v, "difference": b_v - a_v, "unit": "K", "configured": configured, "note": "two-way split of the apparent-temperature residual"})
        for chain, v in (("sensor_frame", a_v), ("camera_frame", b_v)):
            rel = abs(v - configured) / configured
            gates.append({"gate": f"{chain}_{term}_noise", "detected": rel, "configured": GATE_NOISE_RTOL, "rule": f"{term} std equals its f/1 limit times (f/#)^2 / tau", "passed": rel <= GATE_NOISE_RTOL})
        say(f"[LWIR compare noise] {term}: sensor_frame {a_v:.6f} K camera_frame {b_v:.6f} K configured {configured:.6f} K")
    write_csv(out / "tables/terms.csv", terms)
    write_csv(out / "tables/gates.csv", gates)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    x = np.arange(centre - LSF_HALF_PX // 2, centre + LSF_HALF_PX // 2)
    for label, img, style in (("lwir.sensor_frame", a_clean, "k-"), ("camera_frame at focus", clean[cfg.focus_distance_m]["radiance"], "-"), (f"camera_frame at {DEFOCUS_RANGE_M:g} m", clean[DEFOCUS_RANGE_M]["radiance"], "--")):
        axes[0].plot(x, img.mean(axis=0)[x], style, color=None if style == "k-" else "#76b900", label=label)
    axes[0].set(xlabel="column (px)", ylabel="scene band radiance (W m^-2 sr^-1)", title="Edge response")
    axes[0].legend()
    idx = np.arange(len(ls.NOISE_TERMS))
    axes[1].bar(idx - 0.2, [splits["sensor_frame"][t] * 1e3 for t in ls.NOISE_TERMS], 0.4, color="k", label="lwir.sensor_frame")
    axes[1].bar(idx + 0.2, [splits["camera_frame"][t] * 1e3 for t in ls.NOISE_TERMS], 0.4, color="#76b900", label="camera_frame")
    axes[1].scatter(idx, [sen.noise[t]["netd_lens_k"] * 1e3 for t in ls.NOISE_TERMS], color="r", zorder=3, label="configured")
    axes[1].set(xticks=idx, xticklabels=ls.NOISE_TERMS, ylabel="std (mK)", title="Noise split")
    axes[1].legend()
    fig.tight_layout()
    fig_path = out / "figures/lwir_chain_comparison.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=120)
    fig_path.with_suffix(".sidecar.json").write_text(json.dumps(json_safe({"figure": str(fig_path), "terms": terms, "noise_split": splits, "spec": str(SPEC)}), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    say(f"[LWIR compare figure] {fig_path}")

    commit = subprocess.run(["git", "-C", str(PACKAGE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", str(PACKAGE), "status", "--porcelain", "--", "src", "tools", "interface"], capture_output=True, text=True).stdout.strip())
    for g in gates:
        g["passed"] = bool(g["passed"])
    summary = {"schema": "lwir_chain_comparison_v1", "mode": MODE, "job": os.environ.get("SLURM_JOB_ID"), "commit": commit, "dirty": dirty, "spec": str(SPEC),
               "spec_sha256": hashlib.sha256(SPEC.read_bytes()).hexdigest(), "device": {"name": device.name, "ordinal": device.ordinal, "visible": os.environ.get("CUDA_VISIBLE_DEVICES")},
               "sensor_frame_knobs": a_knobs, "sensor_frame_default_t_ref_k": a_default_t_ref, "camera": sen.describe(), "frames": FRAMES, "terms": terms, "noise_split": splits,
               "gates": gates, "passed": all(g["passed"] for g in gates), "elapsed_s": time.time() - started, "warp": wp.__version__, "cupy": cp.__version__}
    (out / "run_summary.json").write_text(json.dumps(json_safe(summary), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for g in gates:
        say(f"[LWIR compare gate] {g['gate']} detected={g['detected']:.3e} configured={g['configured']:.3e} {'PASS' if g['passed'] else 'FAIL'}")
    say(f"[LWIR compare done] passed={summary['passed']} gates={sum(g['passed'] for g in gates)}/{len(gates)} elapsed={summary['elapsed_s']:.1f} s summary={out / 'run_summary.json'}")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
