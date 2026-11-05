#!/usr/bin/env python
"""Run one crater case outside its notebook, in the same attempt and from the same inputs, so independent cases can run on both GPUs concurrently."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from dtlib import sph_crater as sc


def cp1_case(args, attempt, materials):
    """Rebuild a sph_crater_cp1 case from the attempt's scenario table, with the _ymax suffix for the strength bracket."""
    profile = sc.crater_profile(args.sources_attempt, args.materials_attempt)
    base = args.case.removesuffix("_ymax")
    s = pd.read_csv(attempt / "outputs/tables/scenarios.csv").set_index("name").loc[base].to_dict()
    record_set, strength = materials, profile["substrate"]
    if args.case.endswith("_ymax"):
        record_set = {**materials, strength: {**materials[strength], "yield_pa": materials[strength]["yield_max_pa"]}}
    if s["kind"] == "test":
        particles, _, _ = sc.test_particles(s, profile, materials)
        mats = profile["test_materials"]
    else:
        particles, _ = sc.c3_particles(s, profile, materials)
        mats = profile["flight_materials"]
    knobs = {"sml": float(os.environ.get("DT_SPH_SML_FACTOR", "2.8")), "dumps": int(os.environ.get("DT_SPH_DUMPS", "20")), "rk": os.environ.get("DT_SPH_RK_PRECISION", "1e-1")}
    binary = Path(os.environ.get("DT_MILUPH_BINARY", f"/data/scratch/{os.environ['USER']}/g1_24_fault_pack_v2/codes/miluphcuda-build/crater/build/miluphcuda"))
    print(f"[crater case] {args.case} target={profile['target']} kind={s['kind']} particles={len(particles[0])} mats={mats} substrate_yield={record_set[strength]['yield_pa']:.3e} knobs={knobs} "
          f"job={os.environ.get('SLURM_JOB_ID')} device={os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)
    return lambda rdir, log: sc.run_case(rdir, particles, mats, record_set, s["dx"], s["t_end"], knobs["sml"], knobs["dumps"], knobs["rk"], binary, log)


def environment_projectile(args, profile, materials, knobs):
    """Fill a flight projectile the profile names a gap from an impact-environment attempt: the catalog material nearest its quantile density, fired at its quantile speed."""
    if not args.environment_attempt:
        raise SystemExit(f"[crater case] {profile['target']} names no flight projectile; give --environment-attempt to take it from the impact environment")
    samples = Path(args.environment_attempt) / f"outputs/samples/{profile['target']}__{knobs['env_attitude']}.parquet"
    frame = pd.read_parquet(samples, columns=["density_g_cm3", "speed_kms"])
    q = knobs["env_quantile"]
    density, speed = float(frame.density_g_cm3.quantile(q)), float(frame.speed_kms.quantile(q))
    material = min(materials, key=lambda k: abs(materials[k]["rho0_kgm3"] - density * 1e3))
    basis = (f"no sourced projectile; the {q:g} quantile of {len(frame)} samples in {samples} gives {density:g} g/cm3 at {speed:.4f} km/s, and {material} "
             f"({materials[material]['rho0_kgm3']:g} kg/m3) is the catalog material nearest that density; the case fires it normal to the surface")
    print(f"[crater case] projectile gap filled: {basis}", flush=True)
    return sc.fill_projectile(profile, material, basis), {"density_g_cm3": density, "speed_kms": speed, "quantile": q, "samples": str(samples), "samples_rows": len(frame), "material": material}


def cp1b_case(args, materials, build_only=False):
    """Rebuild a sph_crater_cp1b graded-shell case for the DT_TARGET profile from the shared inputs and knobs, with the _p suffix for the pressure-term bracket; build_only returns the parts instead of the runner."""
    knobs = sc.crater_v2_knobs(os.environ.get("DT_RUN_MODE", "full"))
    knobs.update(env_attitude=os.environ.get("DT_SPH_ENV_ATTITUDE", "isotropic_pointing"), env_quantile=float(os.environ.get("DT_SPH_ENV_QUANTILE", "0.5")))
    profile = sc.crater_profile(args.sources_attempt, args.materials_attempt, partial=True)
    print(f"[crater case] target={profile['target']} ready={profile['ready']} gaps={profile['gaps']} layers left out={profile['layer_gaps']} substrate={profile['substrate']} "
          f"strength={profile['strength_material']} aperture_area_m2={profile['aperture_area_m2']:.6g}", flush=True)
    stand_in = None
    if profile["flight_projectile"] is None:
        profile, stand_in = environment_projectile(args, profile, materials, knobs)
        knobs["c3_speed_kms"] = stand_in["speed_kms"]
    lab, flight, steinberg = sc.read_crater_inputs(args.sources_attempt, args.materials_attempt, profile)
    scenarios, _ = sc.crater_v2_scenarios(lab, flight, materials, knobs, profile)
    base = args.case.removesuffix("_p")
    s = next((s for s in scenarios if s["name"] == base), None)
    if s is None:
        raise SystemExit(f"[crater case] {base} is not among {[x['name'] for x in scenarios]}")
    pressure = steinberg["gp_over_g0_printed"] / sc.MBAR_PA if args.case.endswith("_p") else 0.0
    particles, sml, names, nproj = sc.crater_v2_case(s, profile, materials, knobs["seed"])
    dicts = sc.crater_v2_dicts(names, materials, steinberg, pressure, profile=profile)
    flaws, weibull, binary, resume_binary = None, None, knobs["binary"], knobs["resume_binary"]
    if profile.get("fracture") and os.environ.get("DT_SPH_FRACTURE", "1") == "1":
        frac, fk = profile["fracture"], sc.fracture_knobs()
        rec = materials[frac["material"]]
        weibull = sc.weibull_parameters(frac, 9 * rec["bulk_pa"] * rec["shear_pa"] / (3 * rec["bulk_pa"] + rec["shear_pa"]), fk["veff_point"])
        volume = np.asarray(particles[4]) / np.asarray(particles[5])
        flaws = sc.flaw_strains(volume, np.asarray(particles[6]) == names.index(frac["material"]), weibull["m"], weibull["k_per_m3"], fk["flaws_per_particle"], fk["max_flaws"], knobs["seed"])
        binary = resume_binary = fk["binary"]
        flawed = flaws[0] > 0
        weibull.update(flawed_particles=int(flawed.sum()), flaws_per_particle=int(flaws[0].max()), lowest_strain_min=float(flaws[1][flawed, 0].min()),
                       lowest_strain_median=float(np.median(flaws[1][flawed, 0])), highest_strain_max=float(flaws[1][flawed].max()))
        print(f"[crater fracture] material={frac['material']} m={weibull['m']:g} sigma_theta={weibull['sigma_theta_pa']:.4g} Pa E_solver={weibull['solver_young_pa']:.4g} Pa "
              f"V_eff={weibull['veff_m3']:.3e} m3 ({weibull['veff_label']} bracket {weibull['veff_bracket_m3']}, point {weibull['veff_point']:g}) k={weibull['k_per_m3']:.4e} /m3 "
              f"flawed={weibull['flawed_particles']} per_particle={weibull['flaws_per_particle']} lowest strain min/median={weibull['lowest_strain_min']:.3e}/{weibull['lowest_strain_median']:.3e} "
              f"binary={binary}", flush=True)
    print(f"[crater case] {args.case} kind={s['kind']} particles={len(particles[0])} projectile={nproj} names={names} dx={s['dx']:.3e} r_fine={s['r_fine']:.3e} radius={s['radius']:.3e} "
          f"diameter={s['diameter']:.4e} speed={s['speed']:.5g} energy={flight[profile['flight_energy']]} J t_end={s['t_end']:.3e} pressure_coeff={pressure:.3e}/Pa binary={binary} "
          f"job={os.environ.get('SLURM_JOB_ID')} device={os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)
    case_inputs = {"target": profile["target"], "profile_sha256": profile["profile_sha256"], "ready": profile["ready"], "gaps": profile["gaps"], "layer_gaps": profile["layer_gaps"],
                   "names": names, "scenario": s, "flight": flight, "projectile_stand_in": stand_in, "projectile_basis": profile.get("projectile_basis"), "dicts": dicts,
                   "sources_attempt": str(args.sources_attempt), "materials_attempt": str(args.materials_attempt), "environment_attempt": args.environment_attempt, "fracture": profile.get("fracture"), "weibull": weibull}
    if build_only:
        return {"particles": particles, "sml": sml, "names": names, "nproj": nproj, "scenario": s, "dicts": dicts, "flaws": flaws, "binary": binary, "resume_binary": resume_binary,
                "knobs": knobs, "case_inputs": case_inputs}

    def run(rdir, log):
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / "case_inputs.json").write_text(json.dumps(case_inputs, indent=2, default=float))
        return sc.run_case(rdir, particles, names, materials, s["dx"], s["t_end"], knobs["sml_factor"], knobs["dumps"], knobs["rk_precision"], binary, log,
                           sml=sml, material_dicts=dicts, resume_binary=resume_binary if knobs["resume"] else None, flaws=flaws)
    return run


def plate_case(args, materials):
    """Rebuild the sph_crater_cp1b flight case unchanged and cut its target at the facesheet thickness a sourced bracket row gives: a finite plate with a free back face over an open pocket, its edge at the half-space domain radius."""
    if not (args.bracket_attempt and args.facesheet_row):
        raise SystemExit("[plate case] --bracket-attempt and --facesheet-row name the sourced facesheet thickness")
    bracket = pd.read_csv(Path(args.bracket_attempt) / "facesheet_bracket.csv").set_index("row")
    if args.facesheet_row not in bracket.index:
        raise SystemExit(f"[plate case] {args.facesheet_row} is not among {list(bracket.index)}")
    t = float(bracket.loc[args.facesheet_row, "t_mm"]) * 1e-3
    b = cp1b_case(args, materials, build_only=True)
    s, names, particles, sml = b["scenario"], b["names"], b["particles"], b["sml"]
    if args.halfspace_reference:
        # the uncut particle file must be the half-space case's own input, so the plate differs from it by the cut alone
        ref = json.loads((Path(args.halfspace_reference) / "done.json").read_text())
        probe = Path(args.attempt) / "outputs/runs" / f".halfspace_check_{os.getpid()}.impact"
        probe.parent.mkdir(parents=True, exist_ok=True)
        sc.write_particles(probe, *particles, sml=sml, flaws=b["flaws"])
        digest = sc.sha256_path(probe)
        probe.unlink()
        print(f"[plate case] half-space regeneration sha256={digest[:12]} reference {Path(args.halfspace_reference).name}={ref['input_sha256'][:12]} match={digest == ref['input_sha256']}", flush=True)
        if digest != ref["input_sha256"]:
            raise SystemExit("[plate case] the regenerated half-space inputs differ from the reference case; the plate would not be comparable")
    mat, z = np.asarray(particles[6]), np.asarray(particles[2])
    projectile_id = len(names) - 1
    keep = (mat == projectile_id) | (z >= -t)
    particles = tuple(np.asarray(a)[keep] for a in particles)
    sml = np.asarray(sml)[keep]
    flaws = None if b["flaws"] is None else tuple(np.asarray(f)[keep] for f in b["flaws"])
    target = particles[6] != projectile_id
    kept_volume = float((particles[4][target] / particles[5][target]).sum())
    exact_volume = float(np.pi * (s["radius"] ** 2 * t - t**3 / 3))
    plate = {"facesheet_row": args.facesheet_row, "facesheet_basis": bracket.loc[args.facesheet_row, "basis"], "facesheet_source": bracket.loc[args.facesheet_row, "source"],
             "bracket_attempt": str(args.bracket_attempt), "plate_thickness": t, "plate_radius": s["radius"], "target_particles": int(target.sum()), "dropped_particles": int((~keep).sum()),
             "target_volume_m3": kept_volume, "exact_volume_m3": exact_volume, "volume_error": kept_volume / exact_volume - 1, "halfspace_reference": args.halfspace_reference}
    print(f"[plate case] {args.case} facesheet {args.facesheet_row} t={t * 1e3:.4f} mm over the free back face; target particles {plate['target_particles']} kept, {plate['dropped_particles']} dropped below z=-t; "
          f"volume {kept_volume:.6e} m3 against {exact_volume:.6e} m3 (error {plate['volume_error']:+.4%}); particles={len(particles[0])} dx={s['dx']:.4e} r_fine={s['r_fine']:.4e} t/dx={t / s['dx']:.1f} "
          f"t_end={s['t_end']:.4e} binary={b['binary']} resume={b['resume_binary']} job={os.environ.get('SLURM_JOB_ID')} device={os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)
    case_inputs = {**b["case_inputs"], "scenario": {**s, "plate_thickness": t}, "plate": plate}
    knobs = b["knobs"]

    def run(rdir, log):
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / "case_inputs.json").write_text(json.dumps(case_inputs, indent=2, default=float))
        return sc.run_case(rdir, particles, names, materials, s["dx"], s["t_end"], knobs["sml_factor"], knobs["dumps"], knobs["rk_precision"], b["binary"], log,
                           sml=sml, material_dicts=b["dicts"], resume_binary=b["resume_binary"] if knobs["resume"] else None, flaws=flaws)
    return run


def ladder_case(args, materials):
    """Rebuild a sph_crater_ladder calibration case: the CP1b test geometry with the coating and the overcoat cut at their spall strengths."""
    knobs = sc.ladder_knobs(os.environ.get("DT_RUN_MODE", "full"))
    profile = sc.crater_profile(args.sources_attempt, args.materials_attempt)
    lab, flight, steinberg = sc.read_crater_inputs(args.sources_attempt, args.materials_attempt, profile)
    spall = sc.coating_spall(args.spall_attempt, profile)
    s = next(s for s in sc.ladder_calibration_scenarios(lab, flight, materials, knobs, spall, profile) if s["name"] == args.case)
    particles, sml, names, nproj = sc.crater_v2_case(s, profile, materials, knobs["seed"])
    dicts = sc.crater_v2_dicts(names, materials, steinberg, 0.0, tension_cutoffs_pa=sc.layer_tension_cutoffs(s, profile), profile=profile)
    print(f"[crater case] {args.case} particles={len(particles[0])} projectile={nproj} dx={s['dx']:.3e} t_end={s['t_end']:.3e} coating cut={s['gold_cutoff_pa']:.3e} Pa overcoat cut={s['oxide_cutoff_pa']:.3e} Pa "
          f"binary={knobs['binary']} job={os.environ.get('SLURM_JOB_ID')} device={os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)
    return lambda rdir, log: sc.run_case(rdir, particles, names, materials, s["dx"], s["t_end"], knobs["sml_factor"], knobs["dumps"], knobs["rk_precision"], knobs["binary"], log,
                                         sml=sml, material_dicts=dicts, resume_binary=knobs["resume_binary"] if knobs["resume"] else None)


def perforation_case(args, materials):
    """Rebuild a sph_perforation_v1 film case: the film cut at its failure stress, the strengthless projectile without tension."""
    from dtlib import sph_film as sf
    knobs = sf.film_knobs(os.environ.get("DT_RUN_MODE", "full"))
    profile = sf.film_profile(args.sources_attempt, args.materials_attempt)
    s = next(s for s in sf.perforation_scenarios(sf.perforation_inputs(args.sources_attempt, profile), materials, knobs, profile) if s["name"] == args.case)
    particles, sml, names, nproj = sf.film_case(s, materials, knobs["seed"])
    dicts = sf.film_dicts(names, materials, materials[s["film"]]["yield_pa"])
    binary = sc.crater_v2_knobs("full")["binary"]
    print(f"[film case] {args.case} particles={len(particles[0])} projectile={nproj} dx={s['dx']:.3e} radius={s['radius']:.3e} t_end={s['t_end']:.3e} binary={binary} "
          f"job={os.environ.get('SLURM_JOB_ID')} device={os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)
    return lambda rdir, log: sc.run_case(rdir, particles, names, materials, s["dx"], s["t_end"], knobs["sml_factor"], knobs["dumps"], knobs["rk_precision"], binary, log,
                                         sml=sml, material_dicts=dicts, resume_binary=binary)


def severity_case(args, materials):
    """Rebuild a sph_perforation_v2 severity case from the perforation scene draws: the film cut at its failure stress, the strengthless low-density projectile without tension."""
    from dtlib import sph_film as sf
    knobs = sf.severity_knobs(os.environ.get("DT_RUN_MODE", "full"))
    if not args.draws:
        raise SystemExit("[film case] sph_perforation_v2 needs --draws, the perforation scene band_draws table")
    profile = sf.film_profile(args.sources_attempt, args.materials_attempt)
    draws = sf.severity_draws(args.draws)
    scenarios, ladder = sf.severity_scenarios(draws, materials, knobs, profile["film_material"])
    s = next((s for s in scenarios if s["name"] == args.case), None)
    if s is None:
        raise SystemExit(f"[film case] {args.case} is not among {[x['name'] for x in scenarios]}")
    particles, sml, names, nproj = sf.film_case(s, materials, knobs["seed"])
    dicts = sf.film_dicts(names, materials, materials[s["film"]]["yield_pa"])
    binary = sc.crater_v2_knobs("full")["binary"]
    print(f"[film case] {args.case} roles={s['roles']} particles={len(particles[0])} projectile={nproj} dx={s['dx']:.3e} radius={s['radius']:.3e} speed={s['speed']:.0f} angle={s['angle_deg']:g} "
          f"dp/t={s['dp_over_t']:.3g} t_end={s['t_end']:.3e} binary={binary} job={os.environ.get('SLURM_JOB_ID')} device={os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)
    return lambda rdir, log: sc.run_case(rdir, particles, names, materials, s["dx"], s["t_end"], knobs["sml_factor"], knobs["dumps"], knobs["rk_precision"], binary, log,
                                         sml=sml, material_dicts=dicts, resume_binary=binary)


def main():
    """Rebuild the named case and run or verify it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", required=True)
    parser.add_argument("--materials-attempt", required=True)
    parser.add_argument("--sources-attempt", required=True)
    parser.add_argument("--case", required=True, help="scenario name, with _ymax (cp1) or _p (cp1b) for the strength brackets")
    parser.add_argument("--experiment", default="sph_crater_cp1", choices=["sph_crater_cp1", "sph_crater_cp1b", "sph_crater_ladder", "sph_perforation_v1", "sph_perforation_v2", "sph_c3_perforation_v1"])
    parser.add_argument("--draws", help="perforation scene band_draws table whose spans the severity ladder covers (sph_perforation_v2)")
    parser.add_argument("--bracket-attempt", help="c3 perforation sources directory whose facesheet_bracket.csv gives the plate thickness (sph_c3_perforation_v1)")
    parser.add_argument("--facesheet-row", help="row of facesheet_bracket.csv the plate is cut at (sph_c3_perforation_v1)")
    parser.add_argument("--halfspace-reference", help="finished half-space run directory whose input sha256 the uncut particles must reproduce (sph_c3_perforation_v1)")
    parser.add_argument("--spall-attempt", help="coating-strength catalog attempt (sph_crater_ladder)")
    parser.add_argument("--environment-attempt", default=os.environ.get("DT_IMPACT_ENVIRONMENT_ATTEMPT"), help="impact_environment_v1 attempt that fills a flight projectile the profile names a gap (sph_crater_cp1b)")
    parser.add_argument("--verify-only", action="store_true", help="regenerate inputs and compare with an existing finished case")
    parser.add_argument("--run-name", help="run directory name under outputs/runs, default the case name; the restart check resumes a copy under its own name")
    args = parser.parse_args()
    attempt = Path(args.attempt)
    materials = json.loads((Path(args.materials_attempt) / "outputs/materials.json").read_text())
    builders = {"sph_crater_cp1b": lambda: cp1b_case(args, materials), "sph_crater_ladder": lambda: ladder_case(args, materials), "sph_crater_cp1": lambda: cp1_case(args, attempt, materials),
                "sph_perforation_v1": lambda: perforation_case(args, materials), "sph_perforation_v2": lambda: severity_case(args, materials),
                "sph_c3_perforation_v1": lambda: plate_case(args, materials)}
    run = builders[args.experiment]()
    rdir = attempt / "outputs/runs" / (args.run_name or args.case)
    if args.verify_only and not (rdir / "done.json").exists():
        raise SystemExit(f"[crater case] {args.case} has no finished record to verify")
    rec = run(rdir, lambda row: print(f"[crater heartbeat] {args.case} {row}", flush=True))
    print(f"[crater case] {args.case} cache={rec['cache']} elapsed={rec['elapsed_s']:.0f}s energy drift={rec['energy_drift']:.2e} input={rec['input_sha256'][:12]}", flush=True)


if __name__ == "__main__":
    main()
