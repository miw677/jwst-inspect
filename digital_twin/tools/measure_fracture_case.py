#!/usr/bin/env python
"""Measure the Grady-Kipp damage of one finished fracture crater case run by tools/run_crater_case.py: per dump, the surface diameters of fully damaged (D = 1) and of any damage, the spalled surface, the crack depth and the wave front that bounds them; a damage cross-section with its sidecar; and the comparison against the profile's recorded damage diameter."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "src"))

from dtlib import damage_profile as dp  # noqa: E402
from dtlib import sph_crater as sc  # noqa: E402

CONVERTER = PACKAGE / "tools/miluph_h5_to_npz.py"
SURFACE_DEPTH = float(os.environ.get("DT_CRATER_SURFACE_DEPTH_SPACINGS", "1.0"))  # substrate particles within this many local spacings of the original surface count as the surface
SURFACE_PCT = float(os.environ.get("DT_CRATER_DAMAGE_PERCENTILE", "95"))  # a damage diameter encloses this percentile of the damaged surface particles
FULL_DAMAGE = float(os.environ.get("DT_FRAC_FULL_DAMAGE", "1.0"))  # damage at or above this counts as fully damaged; the solver caps damage at exactly 1
EJECTA_FRAC = float(os.environ.get("DT_SPH_EJECTA_SPEED_FRAC", "0.02"))  # a surface particle rising faster than this fraction of the impact speed has spalled
FRONT_FRAC = float(os.environ.get("DT_FRAC_FRONT_LIMIT_FRAC", "0.9"))  # a damage radius past this fraction of the wave front radius is flagged as bounded by the run end
SECTION_HALF = float(os.environ.get("DT_CRATER_SECTION_HALF_DX", "0.6"))  # cross-section slab half-width in particle spacings
FIELDS = ("x", "v", "material_type", "time", "DIM_root_of_damage_tensile", "number_of_activated_flaws")


def diameter(r, mask, pct):
    """Diameter enclosing a percentile of the masked original radii, the diameter of the farthest, and their count."""
    n = int(mask.sum())
    return (float(2 * np.percentile(r[mask], pct)), float(2 * r[mask].max())) if n >= 3 else (0.0, 0.0), n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--out", help="metrics JSON, default <run-dir>/fracture_metrics.json")
    args = parser.parse_args()
    import cupy as cp
    started = time.perf_counter()
    rdir = Path(args.run_dir)
    case, done = json.loads((rdir / "case_inputs.json").read_text()), json.loads((rdir / "done.json").read_text())
    s, names, weibull = case["scenario"], case["names"], case.get("weibull")
    if not weibull:
        raise SystemExit(f"[fracture measure] {rdir.name} ran without flaws; nothing to measure")
    dumps = sorted(rdir.glob("impact.0*.h5"))
    c_long = 2 * s["radius"] / s["t_return"]
    print(f"[fracture measure] {rdir.name} dumps={len(dumps)} dx={s['dx']:.3e} radius={s['radius']:.3e} c_long={c_long:.1f} m/s k={weibull['k_per_m3']:.3e} V_eff={weibull['veff_m3']:.2e} "
          f"device={os.environ.get('CUDA_VISIBLE_DEVICES')} job={os.environ.get('SLURM_JOB_ID')}", flush=True)
    d0 = sc.read_h5(dumps[0], CONVERTER, fields=("x", "material_type", "sml"))
    x0 = cp.asarray(d0["x"])
    sub = cp.asarray(d0["material_type"] == 0)
    r0 = cp.hypot(x0[:, 0], x0[:, 1])
    surface = sub & (x0[:, 2] > -SURFACE_DEPTH * cp.asarray(d0["sml"]) / s["sml_factor"])
    rows = []
    for dump in dumps[1:]:
        d = sc.read_h5(dump, CONVERTER, fields=FIELDS)
        if "DIM_root_of_damage_tensile" not in d:
            raise RuntimeError(f"{dump.name} carries no tensile damage; the run was not a FRAGMENTATION build")
        dmg = cp.asarray(d["DIM_root_of_damage_tensile"]) ** 3
        t = float(np.ravel(d["time"])[0])
        full, any_damage = sub & (dmg >= FULL_DAMAGE), sub & (dmg > 0)
        spall = surface & full & (cp.asarray(d["v"][:, 2]) > EJECTA_FRAC * s["speed"])
        r0h, depth0 = cp.asnumpy(r0), cp.asnumpy(-x0[:, 2])
        (full_pct, full_max), n_full = diameter(r0h, cp.asnumpy(surface & full), SURFACE_PCT)
        (any_pct, any_max), n_any = diameter(r0h, cp.asnumpy(surface & any_damage), SURFACE_PCT)
        (spall_pct, spall_max), n_spall = diameter(r0h, cp.asnumpy(spall), SURFACE_PCT)
        full_h = cp.asnumpy(full)
        rows.append({"dump": dump.name, "time_s": t, "front_radius_m": c_long * max(t - s["t_contact"], 0.0), "reflected_reach_m": 2 * s["radius"] - c_long * max(t - s["t_contact"], 0.0),
                     "full_surface_diameter_m": full_pct, "full_surface_max_diameter_m": full_max, "full_surface_count": n_full,
                     "any_surface_diameter_m": any_pct, "any_surface_max_diameter_m": any_max, "any_surface_count": n_any,
                     "spall_diameter_m": spall_pct, "spall_max_diameter_m": spall_max, "spall_count": n_spall,
                     "full_count": int(full_h.sum()), "full_depth_max_m": float(depth0[full_h].max()) if full_h.any() else 0.0,
                     "full_radius3d_max_m": float(np.sqrt(r0h[full_h] ** 2 + depth0[full_h] ** 2).max()) if full_h.any() else 0.0,
                     "activated_flaws_mean_substrate": float(np.asarray(d["number_of_activated_flaws"])[cp.asnumpy(sub)].mean())})
        row = rows[-1]
        print(f"[fracture measure] {dump.name} t={t:.3e}s front={row['front_radius_m'] * 1e3:.2f} mm D=1 surface diameter p{SURFACE_PCT:g}={full_pct * 1e3:.3f} max={full_max * 1e3:.3f} mm "
              f"any damage p{SURFACE_PCT:g}={any_pct * 1e3:.3f} mm spall={spall_pct * 1e3:.3f} mm crack depth={row['full_depth_max_m'] * 1e3:.3f} mm", flush=True)
    growth = pd.DataFrame(rows)
    growth.to_csv(rdir / "fracture_growth.csv", index=False)
    last = rows[-1]
    ref_d = case["flight"][next(k for k in case["flight"] if k.endswith("_damage_mm"))] * dp.SI["mm"]
    out = {"run": str(rdir), "target": case["target"], "case": s["name"], "job_run": done.get("job"), "job_measure": os.environ.get("SLURM_JOB_ID"), "particles": done["particles"],
           "solver_elapsed_s": done["elapsed_s"], "energy_drift": done["energy_drift"], "steps_accepted": done.get("steps_accepted"), "binary_sha256": done.get("binary_sha256"),
           "weibull": weibull, "damage_percentile": SURFACE_PCT, "full_damage": FULL_DAMAGE, "ejecta_speed_frac": EJECTA_FRAC, **{k: v for k, v in last.items() if k != "dump"},
           "front_limited": bool(last["full_surface_max_diameter_m"] / 2 >= FRONT_FRAC * last["front_radius_m"]),
           "reflection_reached_damage": bool(last["full_radius3d_max_m"] >= last["reflected_reach_m"]),
           "reference_diameter_m": ref_d, "ratio_full_to_reference": last["full_surface_diameter_m"] / ref_d, "ratio_full_max_to_reference": last["full_surface_max_diameter_m"] / ref_d,
           "ratio_any_to_reference": last["any_surface_diameter_m"] / ref_d, "ratio_spall_to_reference": last["spall_diameter_m"] / ref_d,
           "projectile_basis": case["projectile_basis"], "profile_sha256": case["profile_sha256"]}
    # cross-section through the impact point: tensile damage and activated flaws of the particles in a thin |y| slab of the last dump
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sec = sc.read_h5(dumps[-1], CONVERTER, fields=FIELDS, slice_y=SECTION_HALF * s["dx"])
    half = max(ref_d, last["any_surface_max_diameter_m"]) * 0.6
    keep = (np.abs(sec["x"][:, 0]) < half) & (sec["x"][:, 2] > -half) & (sec["x"][:, 2] < half / 4)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), constrained_layout=True)
    fields = ((sec["DIM_root_of_damage_tensile"] ** 3, "tensile damage D", "magma"), (sec["number_of_activated_flaws"].astype(float), "activated flaws", "viridis"))
    for ax, (field, label, cmap) in zip(axes, fields, strict=True):
        tgt = keep & (sec["material_type"] == 0)
        im = ax.scatter(sec["x"][tgt, 0] * 1e3, sec["x"][tgt, 2] * 1e3, c=field[tgt], s=1, cmap=cmap)
        proj = keep & (sec["material_type"] != 0)
        ax.scatter(sec["x"][proj, 0] * 1e3, sec["x"][proj, 2] * 1e3, c="#76b900", s=2, label=f"projectile ({names[-1]})")
        for dd, col, lab in ((ref_d, "#e05f4f", "reference damage diameter"), (last["full_surface_diameter_m"], "#4fa3e0", f"D = 1 surface diameter (p{SURFACE_PCT:g})")):
            ax.axvline(dd / 2 * 1e3, color=col, lw=1, ls="--", label=lab if ax is axes[0] else None)
            ax.axvline(-dd / 2 * 1e3, color=col, lw=1, ls="--")
        ax.set_aspect("equal")
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("z (mm)")
        fig.colorbar(im, ax=ax, label=f"{names[0]} {label}")
    axes[0].legend(loc="lower left", fontsize=8)
    t_sec = float(np.ravel(sec["time"])[0])
    fig.suptitle(f"{case['target']} {s['name']}: {names[0]} Grady-Kipp damage, m = {weibull['m']:g}, k = {weibull['k_per_m3']:.2e} per m3 (V_eff {weibull['veff_m3']:.1e} m3, {weibull['veff_label']}), "
                 f"t = {t_sec * 1e6:.2f} us")
    fig_path = rdir / "fracture_section.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    out["figure"] = str(fig_path)
    sidecar = {"figure": str(fig_path), "dump": dumps[-1].name, "time_s": t_sec, "slab_half_m": SECTION_HALF * s["dx"], "particles_shown": int(keep.sum()), "reference_diameter_m": ref_d,
               "full_surface_diameter_m": last["full_surface_diameter_m"], "any_surface_diameter_m": last["any_surface_diameter_m"], "spall_diameter_m": last["spall_diameter_m"],
               "weibull_m": weibull["m"], "weibull_k_per_m3": weibull["k_per_m3"], "veff_m3": weibull["veff_m3"], "veff_label": weibull["veff_label"], "names": names, "scenario": s["name"]}
    (rdir / "fracture_section.sidecar.json").write_text(json.dumps(sidecar, indent=2))
    out["elapsed_s"] = round(time.perf_counter() - started, 1)
    target = Path(args.out) if args.out else rdir / "fracture_metrics.json"
    tmp = target.with_suffix(".json.part")
    tmp.write_text(json.dumps(out, indent=2, default=float))
    tmp.replace(target)
    print(f"[fracture measure done] {s['name']} D=1 surface diameter p{SURFACE_PCT:g}={last['full_surface_diameter_m'] * 1e3:.3f} mm max={last['full_surface_max_diameter_m'] * 1e3:.3f} mm "
          f"any damage={last['any_surface_diameter_m'] * 1e3:.3f} mm spall={last['spall_diameter_m'] * 1e3:.3f} mm crack depth={last['full_depth_max_m'] * 1e3:.3f} mm "
          f"against {ref_d * 1e3:.2f} mm front_limited={out['front_limited']} reflection={out['reflection_reached_damage']}; metrics={target} figure={fig_path}", flush=True)


if __name__ == "__main__":
    main()
