#!/usr/bin/env python
"""Measure one finished flight-energy crater case run by tools/run_crater_case.py: crater depth and diameters on the surface map, the substrate damage diameters (yielded and over tension thresholds) over the whole domain, a cross-section figure with its sidecar, and the comparison against the profile's recorded damage diameter."""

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
EXTENT_D = float(os.environ.get("DT_CRATER_EXTENT_D", "6.0"))  # map half-width in projectile diameters, held inside the uniform-spacing radius as in sph_crater_cp1b
EJECTA_FRAC = float(os.environ.get("DT_SPH_EJECTA_SPEED_FRAC", "0.02"))
SURFACE_DEPTH = float(os.environ.get("DT_CRATER_SURFACE_DEPTH_SPACINGS", "1.0"))  # substrate particles within this many local spacings of the original surface count as the surface
SURFACE_PCT = float(os.environ.get("DT_CRATER_DAMAGE_PERCENTILE", "95"))  # the damage diameter encloses this percentile of the damaged surface particles
THRESHOLDS_GPA = np.logspace(np.log10(float(os.environ.get("DT_SPH_TENSION_MIN_GPA", "0.05"))), np.log10(float(os.environ.get("DT_SPH_TENSION_MAX_GPA", "10"))), int(os.environ.get("DT_SPH_TENSION_POINTS", "25")))
BRACKET_FACT = os.environ.get("DT_CRATER_TENSION_BRACKET_FACT", "davis_2016.spall_gpa")  # a sourced glass spall bracket the tension diameters are also read at, labelled a stand-in
SECTION_HALF = float(os.environ.get("DT_CRATER_SECTION_HALF_DX", "0.6"))  # cross-section slab half-width in particle spacings
SECTION_ZOOM = float(os.environ.get("DT_CRATER_SECTION_ZOOM_D", "12"))  # cross-section half-width in projectile diameters


def surface_damage(r0, mask, pct):
    """Diameter enclosing a percentile of the masked surface particles' original radii, and their count."""
    return (float(2 * np.percentile(r0[mask], pct)) if mask.sum() >= 3 else 0.0), int(mask.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--sources-attempt", required=True)
    parser.add_argument("--out", help="metrics JSON, default <run-dir>/metrics.json")
    args = parser.parse_args()
    import cupy as cp
    started = time.perf_counter()
    rdir = Path(args.run_dir)
    case = json.loads((rdir / "case_inputs.json").read_text())
    done = json.loads((rdir / "done.json").read_text())
    s, names = case["scenario"], case["names"]
    dumps = sorted(rdir.glob("impact.0*.h5"))
    print(f"[crater measure] {rdir.name} target={case['target']} names={names} dumps={len(dumps)} dx={s['dx']:.3e} r_fine={s['r_fine']:.3e} radius={s['radius']:.3e} job={os.environ.get('SLURM_JOB_ID')}", flush=True)
    d0 = sc.read_h5(dumps[0], CONVERTER, fields=("x", "material_type", "sml"))
    extent, cell = min(EXTENT_D * s["diameter"], s["r_fine"]), s["dx"]
    mask0 = d0["material_type"] == 0
    hmap0 = sc.surface_map(cp.asarray(d0["x"][:, 0]), cp.asarray(d0["x"][:, 1]), cp.asarray(d0["x"][:, 2]), cp.asarray(mask0), extent, cell, xp=cp)
    growth = []
    for dump in dumps[1:]:
        d = sc.read_h5(dump, CONVERTER, fields=("x", "v", "p_min", "material_type", "time", "total_plastic_strain"))
        if not np.array_equal(d0["material_type"], d["material_type"]):
            raise RuntimeError(f"{rdir.name}: particle order changed between dumps")
        mask = sc.surface_mask(d["x"], d["v"], d["material_type"], [0], 0.0, EJECTA_FRAC * s["speed"])
        hmap = sc.surface_map(cp.asarray(d["x"][:, 0]), cp.asarray(d["x"][:, 1]), cp.asarray(d["x"][:, 2]), cp.asarray(mask), extent, cell, xp=cp) - hmap0
        r, prof = sc.radial_profile(hmap, extent, cell, int(extent / cell), xp=cp)
        growth.append({"time_s": float(np.ravel(d["time"])[0]), **sc.crater_metrics(cp.asnumpy(r), cp.asnumpy(prof), ref=0.0, interpolate=True)})
        print(f"[crater measure] {dump.name} t={growth[-1]['time_s']:.3e}s depth={growth[-1]['depth'] * 1e3:.4f} mm level diameter={growth[-1]['diameter_at_level'] * 1e3:.4f} mm", flush=True)
    last = growth[-1]
    x0, x1, mat = d0["x"], d["x"], d["material_type"]
    r0 = np.hypot(x0[:, 0], x0[:, 1])
    spacing = d0["sml"] / s["sml_factor"]
    surface = (mat == 0) & (x0[:, 2] > -SURFACE_DEPTH * spacing)
    strain = d["total_plastic_strain"]
    yielded_d, yielded_n = surface_damage(r0, surface & (strain > 0), SURFACE_PCT)
    tension_d = sc.tension_curve(x0[:, 0], x0[:, 1], d["p_min"], surface, THRESHOLDS_GPA * 1e9)
    facts = pd.read_csv(Path(args.sources_attempt) / "outputs/tables/facts.csv")
    bracket = sc.fact_values(facts, *BRACKET_FACT.split(".", 1))[:2]
    bracket_d = sc.tension_curve(x0[:, 0], x0[:, 1], d["p_min"], surface, np.asarray(bracket) * 1e9)
    reference = case["flight"]
    damage_key = next(k for k in reference if k.endswith("_damage_mm"))
    ref_d = reference[damage_key] * dp.SI["mm"]
    edge = max(r0[mat == 0])
    out = {"run": str(rdir), "target": case["target"], "case": s["name"], "job_run": done.get("job"), "job_measure": os.environ.get("SLURM_JOB_ID"), "particles": done["particles"],
           "solver_elapsed_s": done["elapsed_s"], "energy_drift": done["energy_drift"], "steps_accepted": done.get("steps_accepted"), "time_s": last["time_s"],
           "depth_m": last["depth"], "diameter_at_level_m": last["diameter_at_level"], "rim_diameter_m": last["rim_diameter"], "rim_height_m": last["rim_height"], "map_extent_m": extent,
           "map_saturated": bool(last["diameter_at_level"] >= 2 * extent * 0.95) if np.isfinite(last["diameter_at_level"]) else None,
           "depth_change_last3_frac": float((growth[-1]["depth"] - growth[-3]["depth"]) / growth[-1]["depth"]) if len(growth) >= 3 and growth[-1]["depth"] else None,
           "surface_particles": int(surface.sum()), "yielded_diameter_m": yielded_d, "yielded_count": yielded_n, "damage_percentile": SURFACE_PCT,
           "tension_thresholds_gpa": THRESHOLDS_GPA.tolist(), "tension_diameter_m": tension_d.tolist(), "bracket_fact": BRACKET_FACT, "bracket_gpa": bracket, "bracket_diameter_m": bracket_d.tolist(),
           "substrate_peak_tension_gpa": float(-d["p_min"][mat == 0].min() / 1e9), "plastic_strain_p99": float(np.percentile(strain[mat == 0], 99)), "domain_radius_m": float(edge),
           "reference_key": damage_key, "reference_diameter_m": ref_d,
           "ratio_level_to_reference": last["diameter_at_level"] / ref_d, "ratio_yielded_to_reference": yielded_d / ref_d, "ratio_bracket_to_reference": [b / ref_d for b in bracket_d.tolist()],
           "projectile_stand_in": case["projectile_stand_in"], "projectile_basis": case["projectile_basis"], "layer_gaps": case["layer_gaps"], "profile_sha256": case["profile_sha256"]}
    pd.DataFrame(growth).to_csv(rdir / "growth.csv", index=False)
    # cross-section through the impact point: material and peak tension of the particles in a thin |y| slab of the last dump
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sec = sc.read_h5(dumps[-1], CONVERTER, fields=("x", "p_min", "material_type", "time", "total_plastic_strain"), slice_y=SECTION_HALF * s["dx"])
    zoom = SECTION_ZOOM * s["diameter"]
    keep = (np.abs(sec["x"][:, 0]) < zoom) & (sec["x"][:, 2] > -zoom) & (sec["x"][:, 2] < zoom / 2)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), constrained_layout=True)
    for ax, field, label, cmap in ((axes[0], -sec["p_min"][keep] / 1e9, "peak tension (GPa)", "magma"), (axes[1], sec["total_plastic_strain"][keep], "plastic strain", "viridis")):
        sub = sec["material_type"][keep] == 0
        im = ax.scatter(sec["x"][keep][sub, 0] * 1e3, sec["x"][keep][sub, 2] * 1e3, c=field[sub], s=2, cmap=cmap)
        ax.scatter(sec["x"][keep][~sub, 0] * 1e3, sec["x"][keep][~sub, 2] * 1e3, c="#76b900", s=2, label=f"projectile ({names[-1]})")
        for k, (dd, col) in enumerate(((ref_d, "#e05f4f"), (yielded_d, "#4fa3e0"))):
            ax.axvline(dd / 2 * 1e3, color=col, lw=1, ls="--", label=("reference damage diameter" if k == 0 else "yielded surface diameter") if ax is axes[0] else None)
            ax.axvline(-dd / 2 * 1e3, color=col, lw=1, ls="--")
        ax.set_aspect("equal")
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("z (mm)")
        fig.colorbar(im, ax=ax, label=f"{names[0]} {label}")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle(f"{case['target']} {s['name']}: {names[0]} substrate, {names[-1]} projectile {s['diameter'] * 1e6:.0f} um at {s['speed'] / 1e3:.2f} km/s, t = {float(np.ravel(sec['time'])[0]) * 1e6:.2f} us")
    fig_path = rdir / "cross_section.png"
    fig.savefig(fig_path, dpi=150)
    out["figure"] = str(fig_path)
    sidecar = {"figure": str(fig_path), "dump": dumps[-1].name, "time_s": float(np.ravel(sec["time"])[0]), "slab_half_m": SECTION_HALF * s["dx"], "particles_shown": int(keep.sum()),
               "reference_diameter_m": ref_d, "yielded_diameter_m": yielded_d, "names": names, "scenario": s["name"]}
    (rdir / "cross_section.sidecar.json").write_text(json.dumps(sidecar, indent=2))
    out["elapsed_s"] = round(time.perf_counter() - started, 1)
    target = Path(args.out) if args.out else rdir / "metrics.json"
    target.write_text(json.dumps(out, indent=2, default=float))
    print(f"[crater measure done] depth={last['depth'] * 1e3:.4f} mm level diameter={last['diameter_at_level'] * 1e3:.4f} mm rim diameter={last['rim_diameter'] * 1e3:.4f} mm yielded surface diameter={yielded_d * 1e3:.4f} mm "
          f"bracket {bracket} GPa diameters={[round(b * 1e3, 4) for b in bracket_d]} mm reference {ref_d * 1e3:.2f} mm; metrics={target} figure={fig_path}", flush=True)


if __name__ == "__main__":
    main()
