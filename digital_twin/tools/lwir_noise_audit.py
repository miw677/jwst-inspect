"""Audit the LWIR surround noise of a perforation attempt: uniform-scene recovery of the datasheet NETD by camera_frame, and a decomposition of each saved frame's noisy minus noise-free residual into temperature slope, line and temporal parts."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT / "src"))

from dtlib import lwir_sensor as ls  # noqa: E402


def knob(name: str, default: str) -> str:
    """Read one environment knob with a documented default."""
    return os.environ.get(name, default)


SPEC = PACKAGE_ROOT / knob("DT_PERF_LWIR_SPEC", "interface/v2/inspector_spec_v1_1.yaml")  # the perforation notebook's LWIR specification
SURROUND_PX = int(knob("G1_12S_CONTRAST_BAND_PX", "24"))  # annulus width, as the perforation notebook reads it
UNIFORM_T_K = [float(v) for v in knob("DT_LWIR_AUDIT_UNIFORM_T_K", "303.15,326,270,262,229,218,205").split(",")]  # uniform-scene temperatures: the reference and the run's surround medians
UNIFORM_RANGE_M = float(knob("DT_LWIR_AUDIT_RANGE_M", "5"))  # target range for the uniform frames; a uniform scene is blind to defocus
TOLERANCE_FRAC = float(knob("DT_LWIR_AUDIT_TOLERANCE_FRAC", "0.02"))  # allowed relative error of a recovered NETD over the full array
SEED_OFFSET = int(knob("DT_LWIR_AUDIT_SEED_OFFSET", "101"))  # offset of the second independent realisation's seed, clear of the line streams at +1 and +2


def band(t_k: np.ndarray, lam: np.ndarray, wgt: np.ndarray) -> np.ndarray:
    """Band radiance by the sensor's own quadrature."""
    x = ls.C2 / (lam[None, :] * np.asarray(t_k, dtype=np.float64).reshape(-1, 1))
    return (wgt[None, :] * ls.C1 / lam[None, :] ** 5 / np.expm1(np.minimum(x, 700.0))).sum(axis=1).reshape(np.shape(t_k))


def slope(t_k: np.ndarray, lam: np.ndarray, wgt: np.ndarray) -> np.ndarray:
    """dL/dT of the band radiance by the same quadrature."""
    x = ls.C2 / (lam[None, :] * np.asarray(t_k, dtype=np.float64).reshape(-1, 1))
    return (wgt[None, :] * ls.C1 / lam[None, :] ** 5 * x * np.exp(np.minimum(x, 700.0)) / np.expm1(np.minimum(x, 700.0)) ** 2 / np.asarray(t_k).reshape(-1, 1)).sum(axis=1).reshape(np.shape(t_k))


def expected(cfg: ls.LwirConfig, slope_ref: float, slope_t: np.ndarray, terms: tuple[str, ...]) -> np.ndarray:
    """Scene-referred noise in K the configured terms produce at the given band slopes."""
    lens = {"temporal": cfg.netd_f1_k, "column": cfg.column_f1_k or 0.0, "row": cfg.row_f1_k or 0.0}
    return np.sqrt(sum((lens[t] / cfg.optics_gain) ** 2 for t in terms)) * slope_ref / slope_t


def uniform_validation(cfg: ls.LwirConfig, settings: dict) -> pd.DataFrame:
    """Run camera_frame on uniform scenes and recover the NETD three ways: noisy minus clean, half the difference of two independent noisy frames, and the line-free temporal residual."""
    lam, wgt = ls.gauss_legendre(cfg.band_m, settings["band_nodes"])
    rows = []
    print(f"[uniform] spec={SPEC.name} lens={cfg.lens} netd_lens_k={cfg.netd_lens_k:.5f} column_f1_k={cfg.column_f1_k} row_f1_k={cfg.row_f1_k} temps={UNIFORM_T_K} tol={TOLERANCE_FRAC}", flush=True)
    for t in UNIFORM_T_K:
        t0 = time.time()
        sensor = ls.LwirSensor(cfg, settings=settings)
        rad = sensor.scene_radiance(t, 1.0).numpy()
        clean = ls.camera_frame(ls.LwirSensor(cfg, settings=settings), rad, UNIFORM_RANGE_M, noise=False)["apparent_k"]
        out = {"uniform_t_k": t, "clean_mean_k": float(clean.mean()), "clean_std_k": float(clean.std())}
        for name, terms in (("all", True), ("temporal", ["temporal"])):
            a = ls.camera_frame(ls.LwirSensor(cfg, settings=settings), rad, UNIFORM_RANGE_M, noise=terms)["apparent_k"]
            b = ls.camera_frame(ls.LwirSensor(cfg, settings=settings | {"seed": settings["seed"] + SEED_OFFSET}), rad, UNIFORM_RANGE_M, noise=terms)["apparent_k"]
            want = float(expected(cfg, sensor.slope_ref, slope(np.array([t]), lam, wgt), ("temporal", "column", "row") if terms is True else ("temporal",))[0])
            out |= {f"{name}_noisy_minus_clean_k": float((a - clean).std()), f"{name}_two_realisation_k": float((a - b).std() / np.sqrt(2.0)), f"{name}_expected_k": want}
        out["temporal_at_reference_k"] = float(cfg.netd_lens_k * sensor.slope_ref / slope(np.array([t]), lam, wgt)[0])
        for key in ("all_noisy_minus_clean_k", "all_two_realisation_k", "temporal_noisy_minus_clean_k", "temporal_two_realisation_k"):
            ref = out["all_expected_k"] if key.startswith("all") else out["temporal_expected_k"]
            out[f"{key}_rel_err"] = out[key] / ref - 1.0
        out["pass"] = bool(all(abs(out[k]) <= TOLERANCE_FRAC for k in out if k.endswith("_rel_err")))
        rows.append(out)
        print(f"[uniform] T={t:.2f} clean_std={out['clean_std_k']:.2e} all: nmc={out['all_noisy_minus_clean_k']:.5f} two={out['all_two_realisation_k']:.5f} expected={out['all_expected_k']:.5f} | temporal: nmc={out['temporal_noisy_minus_clean_k']:.5f} two={out['temporal_two_realisation_k']:.5f} expected={out['temporal_expected_k']:.5f} pass={out['pass']} elapsed_s={time.time() - t0:.2f}", flush=True)
    return pd.DataFrame(rows)


def run_audit(cfg: ls.LwirConfig, settings: dict, attempt: Path) -> pd.DataFrame:
    """Decompose each saved damaged frame's noisy minus noise-free residual over the notebook's surround annulus."""
    lam, wgt = ls.gauss_legendre(cfg.band_m, settings["band_nodes"])
    slope_ref = ls.band_radiance_slope(cfg.reference_temperature_k, cfg.band_m, settings["band_nodes"])
    table = pd.read_csv(attempt / "outputs/tables/observability_lwir.csv")
    print(f"[audit] attempt={attempt.name} rows={len(table)} slope_ref={slope_ref:.5e} W/m2/sr/K surround_px={SURROUND_PX}", flush=True)
    rows = []
    yy, xx = np.ogrid[:cfg.height, :cfg.width]
    for _, r in table.iterrows():
        z = np.load(attempt / f"outputs/lwir/lwir_{r['scene']}_{r['view']}.npz")
        clean, noisy, unknown = z["damaged_clean"], z["damaged_noisy"], z["damaged_unknown"]
        col, row = json.loads(r["projected_px"])
        rad = float(r["window_radius_px"])
        r2 = (xx - col) ** 2 + (yy - row) ** 2
        # the notebook's sourced mask needs the first-face map, which the frames do not carry; pixels at an inversion bound carry no noise measure and are dropped
        tmin, tmax = settings["invert_min_k"], settings["invert_max_k"]
        inside = (clean > tmin) & (noisy > tmin) & (clean < tmax) & (noisy < tmax)
        ring = (r2 > rad**2) & (r2 <= (rad + SURROUND_PX) ** 2)
        ann = ring & inside
        diff = noisy - clean
        # residual referred to the reference temperature: the focal-plane radiance noise over the reference slope, lens-referred in K
        ref_k = (band(noisy, lam, wgt) - band(clean, lam, wgt)) / slope_ref
        frame_ok = inside
        row_means = np.nanmean(np.where(frame_ok, ref_k, np.nan), axis=1)
        col_means = np.nanmean(np.where(frame_ok, ref_k, np.nan), axis=0)
        temporal = ref_k - np.nan_to_num(row_means)[:, None] - np.nan_to_num(col_means)[None, :]
        s_t = slope(clean[ann], lam, wgt)
        out = {"scene": r["scene"], "view": r["view"], "range_m": r["range_m"], "csv_measured_noise_k": r["measured_noise_k"], "csv_noise_pixels": int(r["noise_pixels"]),
               "audit_noise_pixels": int(ann.sum()), "reproduced_noise_k": float(diff[ann].std()), "surround_t_median_k": float(np.median(clean[ann])),
               "surround_t_p05_k": float(np.percentile(clean[ann], 5)), "surround_t_p95_k": float(np.percentile(clean[ann], 95)),
               "reference_referred_k": float(ref_k[ann].std()), "row_line_k": float(np.nanstd(row_means)), "column_line_k": float(np.nanstd(col_means)),
               "temporal_reference_referred_k": float(temporal[frame_ok].std()),
               "expected_all_terms_k": float(np.sqrt(np.mean(expected(cfg, slope_ref, s_t, ("temporal", "column", "row")) ** 2))),
               "expected_temporal_k": float(np.sqrt(np.mean(expected(cfg, slope_ref, s_t, ("temporal",)) ** 2))),
               "slope_ratio_median": float(np.median(slope_ref / s_t))}
        out["measured_over_expected"] = out["reproduced_noise_k"] / out["expected_all_terms_k"]
        out |= {"ring_pixels": int(ring.sum()), "ring_clamped_pixels": int((ring & ~inside).sum()), "ring_unknown_pixels": int((ring & (unknown > 0)).sum()),
                "ring_unknown_fraction_median": float(np.median(unknown[ring]))}
        # verdict inputs: the notebook's peak contrast and the noise the sensor produces at the peak pixel's own temperature
        window = r2 <= rad**2
        delta = clean - z["healthy_clean"]
        peak = int(np.argmax(np.where(window, np.abs(delta), -1.0)))
        t_peak = min(float(clean.ravel()[peak]), float(z["healthy_clean"].ravel()[peak]))
        win_ok = window & inside
        out |= {"contrast_k": float(abs(delta.ravel()[peak])), "csv_contrast_k": float(r["contrast_k"]), "signed_contrast_k": float(delta.ravel()[peak]), "peak_t_k": t_peak,
                "noise_at_peak_k": float(expected(cfg, slope_ref, slope(np.array([t_peak]), lam, wgt), ("temporal", "column", "row"))[0]),
                "window_noise_k": float(diff[win_ok].std()) if win_ok.sum() > 1 else float("nan"), "window_pixels": int(win_ok.sum()),
                "detect_sigma": float(r["detect_sigma"]), "netd_lens_k": float(r["netd_lens_k"]), "csv_threshold_k": float(r["threshold_k"]), "csv_observable": bool(r["observable"])}
        rows.append(out)
        print(f"[audit] {r['scene']} {r['view']} csv={out['csv_measured_noise_k']:.4f} reproduced={out['reproduced_noise_k']:.4f} px={out['audit_noise_pixels']}/{out['csv_noise_pixels']} T_med={out['surround_t_median_k']:.1f} ref_referred={out['reference_referred_k']:.4f} row={out['row_line_k']:.4f} col={out['column_line_k']:.4f} temporal_ref={out['temporal_reference_referred_k']:.4f} expected_all={out['expected_all_terms_k']:.4f} expected_temporal={out['expected_temporal_k']:.4f} ratio={out['measured_over_expected']:.3f} ring={out['ring_pixels']} clamped={out['ring_clamped_pixels']} unknown_px={out['ring_unknown_pixels']} contrast={out['contrast_k']:.4f}/{out['csv_contrast_k']:.4f} T_peak={t_peak:.1f} noise_at_peak={out['noise_at_peak_k']:.4f} window_noise={out['window_noise_k']:.4f}", flush=True)
    return pd.DataFrame(rows)


def recompute_verdicts(aud: pd.DataFrame, cfg: ls.LwirConfig) -> pd.DataFrame:
    """LWIR verdicts from the saved frames under the run's surround rule and under noise-only alternatives; the flat datasheet rules ignore the scene-temperature slope and are sensitivities only."""
    k = aud["detect_sigma"]
    all_terms_lens = float(np.sqrt(cfg.netd_lens_k**2 + ((cfg.column_f1_k or 0.0) ** 2 + (cfg.row_f1_k or 0.0) ** 2) / cfg.optics_gain**2))
    rules = {"as_run": aud["csv_threshold_k"], "peak_temperature": k * aud["noise_at_peak_k"], "peak_temperature_temporal_only": k * aud["noise_at_peak_k"] * cfg.netd_lens_k / all_terms_lens,
             "datasheet_lens_all_terms": k * all_terms_lens, "datasheet_lens_temporal": k * cfg.netd_lens_k}
    out = aud[["scene", "view", "range_m", "contrast_k", "signed_contrast_k", "peak_t_k", "surround_t_median_k", "csv_measured_noise_k", "noise_at_peak_k", "csv_observable"]].copy()
    for name, thr in rules.items():
        out[f"threshold_{name}_k"] = thr
        out[f"observable_{name}"] = out["contrast_k"] >= thr
        out[f"changed_{name}"] = out[f"observable_{name}"] != out["csv_observable"]
    for _, r in out.iterrows():
        print(f"[verdict] {r['scene']} {r['view']} contrast={r['contrast_k']:.4f} as_run={r['threshold_as_run_k']:.4f}/{r['observable_as_run']} peak_T={r['threshold_peak_temperature_k']:.4f}/{r['observable_peak_temperature']} temporal_only={r['threshold_peak_temperature_temporal_only_k']:.4f}/{r['observable_peak_temperature_temporal_only']} datasheet_all={r['threshold_datasheet_lens_all_terms_k']:.4f}/{r['observable_datasheet_lens_all_terms']} datasheet_temporal={r['threshold_datasheet_lens_temporal_k']:.4f}/{r['observable_datasheet_lens_temporal']}", flush=True)
    return out


def main() -> None:
    """Run the uniform validation and the frame audit and write both tables to the attempt's outputs."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-attempt", required=True, type=Path, help="perforation attempt root whose saved LWIR frames are audited")
    p.add_argument("--out", required=True, type=Path, help="output directory inside an allocated attempt root")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cfg, settings = ls.LwirConfig.from_spec(SPEC), ls.knobs()
    uni = uniform_validation(cfg, settings)
    aud = run_audit(cfg, settings, a.source_attempt)
    ver = recompute_verdicts(aud, cfg)
    for df, name in ((uni, "uniform_validation.csv"), (aud, "surround_noise_audit.csv"), (ver, "observability_lwir_recomputed.csv")):
        tmp = a.out / f".{name}.tmp"
        df.to_csv(tmp, index=False)
        tmp.replace(a.out / name)
        print(f"[write] {a.out / name} rows={len(df)}", flush=True)


if __name__ == "__main__":
    main()
