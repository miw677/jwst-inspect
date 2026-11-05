#!/usr/bin/env python
"""Run one glass-validation crater case (D-apmc5-435): a public fused silica shot from the lane attempt (projectile size, speed and angle as the source prints them) on the target profile's fused silica with its Grady-Kipp flaws, in the graded-shell geometry and solver build of the Heliospace fracture cases."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from dtlib import sph_crater as sc


def knobs():
    """Knobs of a validation case, read from the environment with their documented defaults."""
    k = sc.crater_v2_knobs("full")
    return {**k,
            "across": int(os.environ.get("DT_SPH_C3_ACROSS", "8")),  # impactor particles across its diameter, the resolution of job 10343
            "fine_d": float(os.environ.get("DT_SPH_C3_FINE_D", "4.0")),  # radius of uniform spacing, in projectile diameters, as the Heliospace cases
            "radius_t": float(os.environ.get("DT_GLASS_RADIUS_T", "1.6")),  # domain radius in plate thicknesses, so the hemisphere release reaches the damage edge after the plate's rear release
            "end": os.environ.get("DT_GLASS_END", "plate"),  # plate: stop when the rear-face release of the tested plate returns to the surface; boundary: at the domain return time
            "end_frac": float(os.environ.get("DT_GLASS_END_FRAC", "1.0")),  # fraction of that release or return time the run lasts after contact
            "projectile": os.environ.get("DT_GLASS_PROJECTILE", "pyrex"),  # the material set's recorded analogue of soda-lime glass beads
            "dry_run": os.environ.get("DT_GLASS_DRY_RUN", "0") == "1"}


def shot(attempt, case):
    """Conditions and measured features of one shot: the figure labels the lane transcribes and the Table I row matched in the text, with the source digest."""
    figures = pd.read_csv(attempt / "outputs/figures.csv").set_index("figure")
    facts = pd.read_csv(attempt / "outputs/facts.csv").set_index("fact")
    fig, row = figures.loc[f"fig18_{case}"], facts.loc[f"row_{case}"]
    values, groups = json.loads(fig["values"]), json.loads(row["groups"])
    return {"case": case, "source": fig["source"], "pdf_sha256": fig["pdf_sha256"], "figure_page": int(fig["page"]), "figure_png_sha256": fig["png_sha256"], "table_page": int(row["page"]),
            "projectile_diameter_m": values["projectile_diameter_mm"] * 1e-3, "speed_m_s": values["speed_kms"] * 1e3, "angle_deg": float(values["angle_deg"]),
            "thickness_m": float(groups[0]) * 1e-3, "table_speed_kms": float(groups[1]), "table_angle_deg": float(groups[2]), "pit_depth_m": float(groups[3]) * 1e-3,
            "damage_depth_m": float(groups[4]) * 1e-3, "table_diameter_m": float(groups[5]) * 1e-3, "figure_diameter_m": values["crater_diameter_mm"] * 1e-3,
            "figure_damage_depth_m": values["damage_depth_mm"] * 1e-3}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", required=True, help="glass_validation attempt holding the lane sources and the runs")
    parser.add_argument("--materials-attempt", required=True)
    parser.add_argument("--sources-attempt", required=True, help="damage_sources attempt the target profile resolves against")
    parser.add_argument("--case", required=True, help="HITF number of the shot, for example 07575")
    parser.add_argument("--run-name", help="run directory name under outputs/runs, default glass_<case>_v<veff point>")
    args = parser.parse_args()
    attempt = Path(args.attempt)
    k, fk = knobs(), sc.fracture_knobs()
    materials = json.loads((Path(args.materials_attempt) / "outputs/materials.json").read_text())
    t = shot(attempt, args.case)
    if abs(t["speed_m_s"] / 1e3 - t["table_speed_kms"]) > 1e-9 or t["angle_deg"] != t["table_angle_deg"] or t["figure_damage_depth_m"] != t["damage_depth_m"]:
        raise SystemExit(f"[glass case] {args.case} figure labels disagree with Table I on speed, angle or damage depth: {t}")
    profile = sc.crater_profile(args.sources_attempt, args.materials_attempt, partial=True)
    basis = f"{t['source']} HITF {args.case} fired soda-lime glass spheres; {k['projectile']} is the material set's recorded soda-lime analogue"
    profile = sc.fill_projectile(profile, k["projectile"], basis)
    wave = materials[profile["wave_material"]]
    c_long = float(np.sqrt((wave["bulk_pa"] + 4 / 3 * wave["shear_pa"]) / wave["rho0_kgm3"]))
    d, v = t["projectile_diameter_m"], t["speed_m_s"]
    dx, radius = d / k["across"], k["radius_t"] * t["thickness_m"]
    gap = (k["sml_factor"] + 1) * dx
    t_plate, t_return = 2 * t["thickness_m"] / c_long, 2 * radius / c_long
    t_end = gap / v + k["end_frac"] * (min(t_plate, t_return) if k["end"] == "plate" else t_return)
    s = {"name": f"glass_{args.case}", "kind": "glass_validation", "dx": dx, "radius": radius, "r_fine": k["fine_d"] * d, "speed": v, "projectile": k["projectile"], "diameter": d,
         "mass": materials[k["projectile"]]["rho0_kgm3"] * np.pi / 6 * d**3, "gap": gap, "t_contact": gap / v, "t_return": t_return, "t_plate_release": t_plate, "t_end": t_end,
         "sml_factor": k["sml_factor"], "angle_deg": t["angle_deg"], "end_frac": k["end_frac"]}
    particles, sml, tmat, nproj = sc.shell_case_particles(s, profile["flight_layers"], 0, len(profile["flight_materials"]) - 1, materials, profile["flight_materials"], k["seed"])
    names = profile["flight_materials"]
    dicts = sc.crater_v2_dicts(names, materials, None, 0.0, profile=profile)
    frac, rec = profile["fracture"], materials[profile["fracture"]["material"]]
    weibull = sc.weibull_parameters(frac, 9 * rec["bulk_pa"] * rec["shear_pa"] / (3 * rec["bulk_pa"] + rec["shear_pa"]), fk["veff_point"])
    volume = np.asarray(particles[4]) / np.asarray(particles[5])
    flaws = sc.flaw_strains(volume, np.asarray(particles[6]) == names.index(frac["material"]), weibull["m"], weibull["k_per_m3"], fk["flaws_per_particle"], fk["max_flaws"], k["seed"])
    flawed = flaws[0] > 0
    weibull.update(flawed_particles=int(flawed.sum()), flaws_per_particle=int(flaws[0].max()), lowest_strain_min=float(flaws[1][flawed, 0].min()),
                   lowest_strain_median=float(np.median(flaws[1][flawed, 0])), highest_strain_max=float(flaws[1][flawed].max()))
    energy = 0.5 * s["mass"] * v**2
    print(f"[glass case] HITF {args.case} {k['projectile']} d={d * 1e3:.3f} mm v={v / 1e3:.3f} km/s angle={t['angle_deg']:g} E={energy:.4f} J plate={t['thickness_m'] * 1e3:.2f} mm "
          f"particles={len(particles[0])} projectile={nproj} dx={dx:.3e} r_fine={s['r_fine']:.3e} radius={radius:.3e} c_long={c_long:.1f} t_plate={t_plate:.3e} t_return={t_return:.3e} "
          f"t_end={t_end:.3e} names={names} binary={fk['binary']} job={os.environ.get('SLURM_JOB_ID')} device={os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)
    print(f"[glass fracture] m={weibull['m']:g} sigma_theta={weibull['sigma_theta_pa']:.4g} Pa V_eff={weibull['veff_m3']:.3e} m3 ({weibull['veff_label']} bracket {weibull['veff_bracket_m3']}, "
          f"point {weibull['veff_point']:g}) k={weibull['k_per_m3']:.4e} /m3 flawed={weibull['flawed_particles']} per_particle={weibull['flaws_per_particle']} "
          f"lowest strain min/median={weibull['lowest_strain_min']:.3e}/{weibull['lowest_strain_median']:.3e}", flush=True)
    if k["dry_run"]:
        return
    case_inputs = {"target": profile["target"], "profile_sha256": profile["profile_sha256"], "names": names, "scenario": s, "shot": t, "projectile_basis": basis, "dicts": dicts,
                   "flight": {"glass_damage_mm": t["figure_diameter_m"] * 1e3}, "sources_attempt": str(args.sources_attempt), "materials_attempt": str(args.materials_attempt),
                   "fracture": frac, "weibull": weibull, "knobs": {kk: str(vv) for kk, vv in k.items()}}
    rdir = attempt / "outputs/runs" / (args.run_name or f"glass_{args.case}_v{fk['veff_point']:g}")
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / "case_inputs.json").write_text(json.dumps(case_inputs, indent=2, default=float))
    rec = sc.run_case(rdir, particles, names, materials, dx, t_end, k["sml_factor"], k["dumps"], k["rk_precision"], fk["binary"], lambda row: print(f"[glass heartbeat] {args.case} {row}", flush=True),
                      sml=sml, material_dicts=dicts, resume_binary=fk["binary"] if k["resume"] else None, flaws=flaws)
    print(f"[glass case] HITF {args.case} cache={rec['cache']} elapsed={rec['elapsed_s']:.0f}s energy drift={rec['energy_drift']:.2e} input={rec['input_sha256'][:12]}", flush=True)


if __name__ == "__main__":
    main()
