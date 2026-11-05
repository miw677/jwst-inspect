"""Prove that the profile-driven physics modules regenerate the JWST inputs byte for byte: build the crater, perforation and tear inputs through the modules and through an independent composition of the resolved profile, and compare both with the digests the hardcoded modules gave (the baseline report) and with the input files the recorded runs wrote."""

import argparse
import contextlib
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "src"))

from dtlib import damage_profile as dp  # noqa: E402
from dtlib import damage_sources as ds  # noqa: E402
from dtlib import sph_crater as sc  # noqa: E402
from dtlib import sph_film as sf  # noqa: E402

CHECKS = Path(f"/data/scratch/{os.environ.get('USER', 'unknown')}/digital_twin/checks")
# perforation input keys the hardcoded module named after the JWST target; the baseline digests carry them
LEGACY_FILM_KEYS = {"film_m": "jwst_film_m"}
EXECUTIONS = Path(os.environ.get("DT_EXECUTIONS_ROOT", f"/data/scratch/{os.environ.get('USER', 'unknown')}/digital_twin/executions"))


def digest(*parts) -> str:
    """sha256 over arrays (dtype, shape and bytes) and JSON-able values, in order."""
    h = hashlib.sha256()
    for part in parts:
        if isinstance(part, np.ndarray):
            h.update(f"{part.dtype}{part.shape}".encode())
            h.update(np.ascontiguousarray(part).tobytes())
        else:
            h.update(json.dumps(part, sort_keys=True, default=float).encode())
    return h.hexdigest()


def case_digest(particles, sml, names, cfg_text) -> str:
    return digest(*[np.asarray(a) for a in particles], np.asarray(sml), names, cfg_text)


@contextlib.contextmanager
def knob_env(assignments):
    """Environment knobs set for the duration of a block and restored after it."""
    saved = {k: os.environ.get(k) for k in assignments}
    os.environ.update(assignments)
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def cfg_text(dicts, sml_factor, dx, fixed):
    with tempfile.TemporaryDirectory() as tmp:
        return sc.material_cfg(Path(tmp) / "material.cfg", dicts, sml_factor * dx, fixed_sml=fixed)


def file_sha(particles, sml) -> str:
    """sha256 of the miluphcuda input file the run writes for one case."""
    with tempfile.TemporaryDirectory(dir=os.environ.get("DT_ID_TMP", None)) as tmp:
        path = Path(tmp) / "impact.0000"
        sc.write_particles(path, *particles, sml=sml)
        return sc.sha256_path(path)


# the profile-driven composition of the crater inputs: the same arithmetic as sph_crater, with every material, layer and fact key taken from the resolved profile

def crater_inputs_profile(r, sources_attempt, materials_attempt):
    facts1 = pd.read_csv(Path(materials_attempt) / "outputs/tables/facts.csv")
    lab = {k: (v["raw"]) for k, v in r["lab_facts"].items()}
    lab["oxide_nm"], lab["gold_nm"] = r["layer_facts"]["overcoat"]["raw"], r["layer_facts"]["coating"]["raw"]
    pats = r["raw_patterns"]
    corrected, c3_page = sc.read_pattern(Path(sources_attempt) / f"outputs/raw/{pats['c3_corrected_nm']['raw']}.pdf", pats["c3_corrected_nm"]["pattern"])
    energy, e_page = sc.read_pattern(Path(sources_attempt) / f"outputs/raw/{pats['c3_energy_j']['raw']}.pdf", pats["c3_energy_j"]["pattern"])
    flight = {"c3_wfe_nm": r["flight_facts"]["c3_wfe_nm"]["raw"], "c3_corrected_nm": corrected[0], "c3_corrected_page": c3_page, "c3_energy_j": energy[0], "c3_energy_page": e_page,
              "c3_energy_range_j": r["flight_facts"]["c3_energy_range_j"]["raw"],
              "segment_flat_m": dp.resolve_ref(r["aperture"]["flat_to_flat"], dp.Facts(sources_attempt, materials_attempt))["raw"]}
    flight["c3_local_nm"] = float(np.sqrt(flight["c3_corrected_nm"] ** 2 - flight["c3_wfe_nm"][0] ** 2))
    flight["segment_area_m2"] = r["aperture_area_m2"]
    source, fact = r["strength"]["fact"].split(".")
    g0, y0, ymax, beta, n = sc.fact_values(facts1, source, fact)
    raw = Path(materials_attempt) / f"outputs/raw/{r['strength']['derivatives']['raw']}.pdf"
    deriv, page = sc.read_pattern(raw, r["strength"]["derivatives"]["pattern"])
    spall, spall_page = sc.read_rows(Path(materials_attempt) / f"outputs/raw/{r['spall']['raw']}.pdf", r["spall"]["rows"])
    steinberg = {"g0_gpa": g0, "y0_gpa": y0, "ymax_gpa": ymax, "beta": beta, "n": n, "gp_over_g0_printed": deriv[0], "gt_over_g0_printed": deriv[1], "tm0_k": deriv[2], "gamma0": deriv[3], "page": page,
                 "spall_rs_gpa": float(spall.spall_rs_gpa.mean()), "spall_rs_range_gpa": [float(spall.spall_rs_gpa.min()), float(spall.spall_rs_gpa.max())],
                 "spall_pullback_range_gpa": [float(spall.spall_pullback_gpa.min()), float(spall.spall_pullback_gpa.max())], "spall_page": spall_page, "spall_tests": spall.to_dict(orient="records")}
    return lab, flight, steinberg


def crater_scenarios_profile(r, lab, flight, materials, knobs):
    wave = materials[r["wave_material"]]
    c_long = float(np.sqrt((wave["bulk_pa"] + 4 / 3 * wave["shear_pa"]) / wave["rho0_kgm3"]))
    out = []
    d_lab = lab["latex_diameter_um"] * 1e-6
    v_lab = float(np.mean(lab["latex_speed_kms"])) * 1e3
    test_proj, flight_proj = r["test_projectile"], r["flight_projectile"]
    for dx_nm in knobs["test_dx_nm"]:
        dx, radius = dx_nm * 1e-9, knobs["test_radius_um"] * 1e-6
        gap = (knobs["sml_factor"] + 1) * dx
        out.append({"name": f"test_dx{dx_nm:g}nm", "kind": "test", "dx": dx, "radius": radius, "r_fine": knobs["test_fine_d"] * d_lab, "speed": v_lab, "projectile": test_proj,
                    "diameter": d_lab, "mass": materials[test_proj]["rho0_kgm3"] * np.pi / 6 * d_lab**3, "gap": gap, "t_contact": gap / v_lab, "t_return": 2 * radius / c_long,
                    "t_end": gap / v_lab + knobs["end_frac"] * 2 * radius / c_long, "sml_factor": knobs["sml_factor"]})
    v = knobs["c3_speed_kms"] * 1e3
    mass = 2 * flight["c3_energy_j"] / v**2
    d = (6 * mass / (np.pi * materials[flight_proj]["rho0_kgm3"])) ** (1 / 3)
    for across in knobs["c3_across"]:
        dx, radius = d / across, knobs["c3_radius_mm"] * 1e-3
        gap = (knobs["sml_factor"] + 1) * dx
        out.append({"name": f"c3_a{across}", "kind": "c3", "dx": dx, "radius": radius, "r_fine": knobs["c3_fine_d"] * d, "speed": v, "projectile": flight_proj, "diameter": d, "mass": mass,
                    "gap": gap, "t_contact": gap / v, "t_return": 2 * radius / c_long, "t_end": gap / v + knobs["end_frac"] * 2 * radius / c_long, "sml_factor": knobs["sml_factor"]})
    return out, c_long


def crater_case_profile(r, s, materials, seed):
    if s["kind"] == "test":
        names = [*r["test_materials"][:-1], s.get("projectile", r["test_projectile"])]
        layers = r["test_layers"]
    else:
        names, layers = r["flight_materials"], r["flight_layers"]
    particles, sml, tmat, nproj = sc.shell_case_particles(s, layers, 0, len(names) - 1, materials, names, seed)
    return particles, sml, names, nproj


def crater_dicts_profile(r, names, materials, steinberg, pressure_coeff_per_pa):
    out = []
    for k in names:
        if k == r["strength_material"]:
            if not np.isclose(materials[k]["yield_pa"], steinberg["y0_gpa"] * 1e9):
                raise ValueError(f"{k} yield differs from its Steinberg Y0")
            mat = sc.steinberg_material(k, materials[k], materials[k]["eos_table"], {"beta": steinberg["beta"], "n": steinberg["n"], "ymax_pa": steinberg["ymax_gpa"] * 1e9,
                                                                                  "ep_offset": 0.0, "pressure_coeff_per_pa": pressure_coeff_per_pa})
            mat["eos"]["tension_cutoff"] = f"{steinberg['spall_rs_gpa'] * 1e9:.6e}"
        else:
            mat = sc.table_material(k, materials[k], materials[k]["eos_table"])
            if os.environ.get("DT_SPH_STRENGTHLESS_NO_TENSION", "1") == "1" and materials[k].get("yield_pa") == 0.0:
                mat["eos"]["no_tension"] = "1.0"
        out.append(mat)
    return out


def film_scenarios_profile(rf, inputs, materials, knobs):
    a, b, c = inputs["nk"]
    t_nk, v_nk = inputs["film_m"], knobs["nk_speed_kms"] * 1e3
    film, nk_proj, kent_proj = rf["film_material"], rf["nk_projectile"], rf["kent_projectile"]
    out = []
    for ratio in knobs["nk_ratios"]:
        out.append(sf.film_scenario(f"nk_r{ratio:g}_L{knobs['nk_layers']}", film, nk_proj, t_nk, ratio * t_nk, v_nk, knobs["nk_layers"], sf.neish_kibe_hole(ratio, a, b, c) * t_nk, materials, knobs))
    for layers in knobs["layers"]:
        if layers != knobs["nk_layers"] or knobs["resolution_ratio"] not in knobs["nk_ratios"]:
            ratio = knobs["resolution_ratio"]
            out.append(sf.film_scenario(f"nk_r{ratio:g}_L{layers}", film, nk_proj, t_nk, ratio * t_nk, v_nk, layers, sf.neish_kibe_hole(ratio, a, b, c) * t_nk, materials, knobs))
    shots = inputs["kent_shots"]
    v_kent = float(shots[shots.comment == "Good"].speed_kms.median()) * 1e3
    d_kent = knobs["kent_diameter_mm"] * 1e-3
    out.append(sf.film_scenario(f"kent_d{d_kent * 1e6:g}um_L{knobs['kent_layers']}", rf["kent_film_material"], kent_proj, inputs["kent_film_m"], d_kent, v_kent, knobs["kent_layers"], d_kent, materials,
                                knobs, spacing="film", end_crossings=knobs["kent_end_crossings"]))
    for s in out:
        s["nk_dh"] = sf.neish_kibe_hole(s["diameter"] / s["thickness"], a, b, c) * s["thickness"]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources-attempt", default=os.environ.get("DT_ID_SOURCES_ATTEMPT"), required=os.environ.get("DT_ID_SOURCES_ATTEMPT") is None,
                        help="damage_sources_v1 attempt of a catalog carrying the profile's facts")
    parser.add_argument("--materials-attempt", default=os.environ.get("DT_ID_MATERIALS_ATTEMPT", str(EXECUTIONS / "sph_materials_v1__20261003T232418Z__apmc5__9eea4d")))
    parser.add_argument("--roman-materials-attempt", default=os.environ.get("DT_ID_ROMAN_MATERIALS_ATTEMPT", str(EXECUTIONS / "sph_materials_v1__20261004T035655Z__apmc5__3daed6")),
                        help="materials attempt the roman profile cites; the jwst comparisons stay on --materials-attempt")
    parser.add_argument("--baseline", default=os.environ.get("DT_ID_BASELINE", str(CHECKS / "dp_identity_v3.json")),
                        help="identity report of the hardcoded modules (job 10162); each row's current digest is the value the rewired modules must reproduce")
    parser.add_argument("--cp1b-attempt", default=os.environ.get("DT_ID_CP1B_ATTEMPT", str(EXECUTIONS / "sph_crater_cp1b__20261003T145851Z__apmc5__b96d3b")))
    parser.add_argument("--cp1b-sources", default=os.environ.get("DT_ID_CP1B_SOURCES", str(EXECUTIONS / "damage_sources_v1__20261002T232139Z__apmc5__632ce5")))
    parser.add_argument("--cp1b-materials", default=os.environ.get("DT_ID_CP1B_MATERIALS", str(EXECUTIONS / "sph_materials_v1__20261003T000345Z__apmc5__055a1d")))
    parser.add_argument("--perforation-attempt", default=os.environ.get("DT_ID_PERFORATION_ATTEMPT", str(EXECUTIONS / "sph_perforation_v1__20261004T001051Z__apmc5__258cf4")))
    parser.add_argument("--cp2-attempt", default=os.environ.get("DT_ID_CP2_ATTEMPT", str(EXECUTIONS / "sph_perforation_v1__20261004T021419Z__apmc5__c29e53")),
                        help="the CP2 perforation refinement attempt whose recorded input files every finished run is regenerated against")
    parser.add_argument("--cp2-materials", default=os.environ.get("DT_ID_CP2_MATERIALS", str(EXECUTIONS / "sph_materials_v1__20261003T232418Z__apmc5__9eea4d")))
    # the knobs the CP2 refinement jobs 10032 to 10034 and 10232 were submitted with (sacct SubmitLine)
    parser.add_argument("--cp2-knobs", default=os.environ.get("DT_ID_CP2_KNOBS", "DT_RUN_MODE=full,DT_FILM_NK_LAYERS=16,DT_FILM_KENT_END_CROSSINGS=20"))
    parser.add_argument("--tear-attempt", default=os.environ.get("DT_ID_TEAR_ATTEMPT", str(EXECUTIONS / "pd_tear_v1__20261004T010512Z__apmc5__5c4f4e")))
    parser.add_argument("--file-cases", default=os.environ.get("DT_ID_FILE_CASES", "test_dx50nm,nk_r1_L8"), help="cases whose full miluphcuda input file is rewritten and hashed against the recorded run")
    parser.add_argument("--out", default=os.environ.get("DT_ID_OUT", ""))
    args = parser.parse_args()
    started = time.perf_counter()
    sa, ma = Path(args.sources_attempt), Path(args.materials_attempt)
    seed = int(os.environ.get("DT_SEED", "50"))
    file_cases = [c for c in args.file_cases.split(",") if c]
    baseline_report = json.loads(Path(args.baseline).read_text())
    baseline = {r["check"]: r.get("current") for r in baseline_report["rows"] if "current" in r}
    print(f"[identity] verifying that the profile-driven sph_crater and sph_film regenerate the JWST inputs; sources={sa.name} materials={ma.name} seed={seed} baseline={args.baseline} "
          f"(job {baseline_report.get('job')}, {len(baseline)} digests of the hardcoded modules)", flush=True)
    rows, ok = [], True

    def record(check, module, profile, extra=None):
        nonlocal ok
        legacy = baseline.get(check)
        same = module == profile and (check not in baseline or module == legacy)
        ok &= same
        rows.append({"check": check, "current": module, "profile": profile, "baseline": legacy, "in_baseline": check in baseline, "match": same, **(extra or {})})
        print(f"[identity] {check}: {'match' if same else 'MISMATCH'} module={str(module)[:40]} profile={str(profile)[:40]} baseline={str(legacy)[:40]}", flush=True)

    # profile validation for both targets
    target_materials = {"jwst": ma, "roman": Path(args.roman_materials_attempt)}
    for target in ("jwst", "roman"):
        summary = dp.check(target, sa, target_materials[target])
        print(f"[identity] profile {target} checked against materials={target_materials[target].name}", flush=True)
        for fam, s in summary.items():
            print(f"[identity] profile {target}.{fam}: applicable={s['applicable']} ready={s['ready']} refs={s['references']} gaps={len(s['gaps'])} hosts={s['host_classes']}", flush=True)
        rows.append({"check": f"profile_valid_{target}", "match": True, "summary": summary})

    # crater: the rewired module against the independent profile composition and the hardcoded baseline
    materials = json.loads((ma / "outputs/materials.json").read_text())
    with knob_env({"DT_TARGET": "jwst"}):
        prof = sc.crater_profile(sa, ma)
    r = dp.resolve("jwst", "mirror_crater", sa, ma)
    record("crater.test_materials", prof["test_materials"], r["test_materials"])
    record("crater.c3_materials", prof["flight_materials"], r["flight_materials"])
    lab, flight, steinberg = sc.read_crater_inputs(sa, ma, prof)
    lab_p, flight_p, steinberg_p = crater_inputs_profile(r, sa, ma)
    record("crater.lab_inputs", digest(lab), digest(lab_p))
    record("crater.flight_inputs", digest(flight), digest(flight_p))
    record("crater.steinberg_inputs", digest(steinberg), digest(steinberg_p))
    for mode in ("full", "test"):
        knobs = sc.crater_v2_knobs(mode)
        scen, _ = sc.crater_v2_scenarios(lab, flight, materials, knobs, prof)
        scen_p, _ = crater_scenarios_profile(r, lab_p, flight_p, materials, knobs)
        record(f"crater.scenarios_{mode}", digest(scen), digest(scen_p))
    knobs = sc.crater_v2_knobs("full")
    pc = steinberg["gp_over_g0_printed"] / sc.MBAR_PA
    full, full_p = sc.crater_v2_scenarios(lab, flight, materials, knobs, prof)[0], crater_scenarios_profile(r, lab_p, flight_p, materials, knobs)[0]
    for s, sp in zip(full, full_p, strict=True):
        t0 = time.perf_counter()
        particles, sml, names, _ = sc.crater_v2_case(s, prof, materials, seed)
        cfg = cfg_text(sc.crater_v2_dicts(names, materials, steinberg, pc, profile=prof), s["sml_factor"], s["dx"], True)
        particles_p, sml_p, names_p, _ = crater_case_profile(r, sp, materials, seed)
        cfg_p = cfg_text(crater_dicts_profile(r, names_p, materials, steinberg_p, steinberg_p["gp_over_g0_printed"] / sc.MBAR_PA), sp["sml_factor"], sp["dx"], True)
        record(f"crater.case.{s['name']}", case_digest(particles, sml, names, cfg), case_digest(particles_p, sml_p, names_p, cfg_p),
               {"particles": int(len(particles[0])), "elapsed_s": round(time.perf_counter() - t0, 1)})
    spall = sc.coating_spall(sa, prof)
    spall_p = {"gold_gpa": r["coating_spall"]["coating"]["raw"][2], "gold_range_gpa": r["coating_spall"]["coating"]["raw"][:2], "gold_sd_gpa": r["coating_spall"]["coating"]["raw"][3],
               "glass_range_gpa": r["overcoat_spall_bracket"]["raw"][:2]}
    record("crater.coating_spall", digest(spall), digest(spall_p))
    record("crater.segment_area_m2", flight["segment_area_m2"], r["aperture_area_m2"])

    # crater against the recorded CP1b input files, with the attempts CP1b ran on
    cp1b_runs = Path(args.cp1b_attempt) / "outputs/runs"
    materials_c = json.loads((Path(args.cp1b_materials) / "outputs/materials.json").read_text())
    r_c = dp.resolve("jwst", "mirror_crater", sa, args.cp1b_materials)
    lab_c, flight_c, _ = sc.read_crater_inputs(args.cp1b_sources, args.cp1b_materials, r_c)
    lab_cp, flight_cp, _ = crater_inputs_profile(r_c, sa, args.cp1b_materials)
    scen_c = {s["name"]: s for s in sc.crater_v2_scenarios(lab_c, flight_c, materials_c, knobs, r_c)[0]}
    scen_cp = {s["name"]: s for s in crater_scenarios_profile(r_c, lab_cp, flight_cp, materials_c, knobs)[0]}
    for name in [c for c in file_cases if c in scen_c]:
        recorded = json.loads((cp1b_runs / name / "done.json").read_text())["input_sha256"]
        particles, sml, _, _ = sc.crater_v2_case(scen_c[name], r_c, materials_c, seed)
        current = file_sha(particles, sml)
        particles_p, sml_p, _, _ = crater_case_profile(r_c, scen_cp[name], materials_c, seed)
        profile = file_sha(particles_p, sml_p)
        record(f"crater.cp1b_file.{name}", current, profile, {"recorded_sha256": recorded, "current_equals_recorded": current == recorded, "profile_equals_recorded": profile == recorded})
        ok &= current == recorded

    # perforation: the rewired module against the profile composition and the baseline
    with knob_env({"DT_TARGET": "jwst"}):
        film = sf.film_profile(sa, ma)
    rf = dp.resolve("jwst", "film_perforation_spray", sa, ma)
    inputs = sf.perforation_inputs(sa, film)
    inputs_p = {"nk": (rf["nk_a_and_b"]["raw"][0], rf["nk_a_and_b"]["raw"][1], rf["nk_constant"]["raw"][0]), "film_m": rf["film_thickness"]["si"], "kent_film_m": rf["kent_film_thickness"]["si"],
                "kent_tolerance_pct": rf["kent_tolerance_pct"]["raw"], "kent_shots": pd.read_csv(rf["kent_shots_table"])}

    def legacy_inputs(d):
        return digest({LEGACY_FILM_KEYS.get(k, k): v for k, v in d.items() if k != "kent_shots"}, d["kent_shots"].to_dict(orient="list"))
    record("film.inputs", legacy_inputs(inputs), legacy_inputs(inputs_p))
    for mode in ("full", "test"):
        fk = sf.film_knobs(mode)
        fs, fs_p = sf.perforation_scenarios(inputs, materials, fk, film), film_scenarios_profile(rf, inputs_p, materials, fk)
        record(f"film.scenarios_{mode}", digest(fs), digest(fs_p))
    fk = sf.film_knobs("full")
    for s, sp in zip(sf.perforation_scenarios(inputs, materials, fk, film), film_scenarios_profile(rf, inputs_p, materials, fk), strict=True):
        particles, sml, names, _ = sf.film_case(s, materials, seed)
        particles_p, sml_p, names_p, _ = sf.film_case(sp, materials, seed)
        cfg = cfg_text(sf.film_dicts(names, materials, materials[s["film"]]["yield_pa"]), s["sml_factor"], s["dx"], True)
        cfg_p = cfg_text(sf.film_dicts(names_p, materials, materials[sp["film"]]["yield_pa"]), sp["sml_factor"], sp["dx"], True)
        record(f"film.case.{s['name']}", case_digest(particles, sml, names, cfg), case_digest(particles_p, sml_p, names_p, cfg_p), {"particles": int(len(particles[0]))})
        if s["name"] in file_cases:
            done = Path(args.perforation_attempt) / "outputs/runs" / s["name"] / "done.json"
            recorded = json.loads(done.read_text())["input_sha256"] if done.exists() else None
            current, profile = file_sha(particles, sml), file_sha(particles_p, sml_p)
            record(f"film.recorded_file.{s['name']}", current, profile, {"recorded_sha256": recorded, "current_equals_recorded": current == recorded, "profile_equals_recorded": profile == recorded})
            ok &= current == recorded

    # CP2 refinement: every finished run of the attempt regenerated through the module and the profile composition with the knobs it ran with, against the file it wrote
    cp2 = Path(args.cp2_attempt)
    cp2_knobs = dict(kv.split("=", 1) for kv in args.cp2_knobs.split(",") if kv)
    materials_2 = json.loads((Path(args.cp2_materials) / "outputs/materials.json").read_text())
    recorded_2 = {d.parent.name: json.loads(d.read_text())["input_sha256"] for d in sorted((cp2 / "outputs/runs").glob("*/done.json"))}
    print(f"[identity] CP2 refinement {cp2.name}: {len(recorded_2)} finished runs {sorted(recorded_2)} knobs={cp2_knobs} materials={Path(args.cp2_materials).name}", flush=True)
    with knob_env({**cp2_knobs, "DT_TARGET": "jwst"}):
        fk2 = sf.film_knobs(cp2_knobs.get("DT_RUN_MODE", "full"))
        film_2 = sf.film_profile(sa, args.cp2_materials)
        inputs_2 = sf.perforation_inputs(sa, film_2)
        scen_2 = {s["name"]: s for s in sf.perforation_scenarios(inputs_2, materials_2, fk2, film_2)}
        scen_2p = {s["name"]: s for s in film_scenarios_profile(rf, inputs_p, materials_2, fk2)}
    module_2, profile_2, detail = {}, {}, []
    for name, recorded in recorded_2.items():
        t0 = time.perf_counter()
        if name not in scen_2:
            module_2[name] = profile_2[name] = None
            detail.append({"run": name, "recorded_sha256": recorded, "module_sha256": None, "note": "not a scenario of the module at these knobs"})
            continue
        particles, sml, _, _ = sf.film_case(scen_2[name], materials_2, seed)
        module_2[name] = file_sha(particles, sml)
        particles_p, sml_p, _, _ = sf.film_case(scen_2p[name], materials_2, seed)
        profile_2[name] = file_sha(particles_p, sml_p)
        detail.append({"run": name, "particles": int(len(particles[0])), "recorded_sha256": recorded, "module_sha256": module_2[name], "profile_sha256": profile_2[name],
                       "module_equals_recorded": module_2[name] == recorded, "elapsed_s": round(time.perf_counter() - t0, 1)})
        print(f"[identity] CP2 {name}: particles={len(particles[0])} module={module_2[name][:16]} recorded={recorded[:16]} {'match' if module_2[name] == recorded else 'MISMATCH'}", flush=True)
    record("film.cp2_refinement_files", module_2, profile_2, {"recorded": recorded_2, "runs": detail, "attempt": str(cp2), "knobs": cp2_knobs})
    ok &= module_2 == recorded_2

    # tear: the values the tear notebook reads by name against the resolved profile, and against the conditions the tear run wrote
    rt = dp.resolve("jwst", "membrane_tear", sa, ma)
    facts = pd.read_csv(sa / "outputs/tables/facts.csv")

    def fact(source, name):
        return [ds.number(v) for v in __import__("ast").literal_eval(facts[(facts.source_id == source) & (facts.fact == name)]["values"].iloc[0])]
    current = {"thickness": fact("nasa_sunshield", "layers25_mm")[0] * 1e-3, "sigma_design": fact("fellini_2008", "average_stress")[1] * 1e3,
               "a": fact("spacenews_2018", "largest_tear_cm")[0] * 1e-2 / 2, "ripstop_ft": fact("nasa_webb_sunshield_page", "ripstop_strips_ft")[0],
               "elmendorf_n": fact("dupont_kapton_summary", "elmendorf_25um_n")[0], "graves": fact("ngst_films_2001", "kapton_e_tear_n"),
               "e_hn": fact("dupont_kapton_summary", "modulus_gpa")[0] * 1e9, "poisson": fact("dupont_kapton_summary", "poisson")[0],
               "e_cold": fact("ngst_films_2001", "kapton_e_cold")[1] * 1e6, "e_hot": fact("ngst_films_2001", "kapton_e_hot")[1] * 1e6, "rho": materials["polyimide"]["rho0_kgm3"]}
    p = rt["properties"]
    profile = {"thickness": rt["film_thickness"]["si"], "sigma_design": rt["tension"]["si"], "a": rt["largest_tear"]["si"] / 2, "ripstop_ft": rt["ripstop_pitch"]["raw"],
               "elmendorf_n": p["elmendorf_n"]["si"], "graves": p["initial_tear_e_n"]["raw"], "e_hn": p["modulus_ambient"]["si"], "poisson": p["poisson"]["raw"],
               "e_cold": p["modulus_cold"]["si"], "e_hot": p["modulus_hot"]["si"], "rho": p["density"]["si"]}
    record("tear.inputs", digest(current), digest(profile))
    conditions = pd.read_csv(Path(args.tear_attempt) / "outputs/tables/conditions.csv")
    record("tear.recorded_moduli", conditions.e_pa.tolist(), [profile["e_hn"], profile["e_cold"], profile["e_hot"]])

    baseline_checks = [x for x in rows if x["check"] in {r["check"] for r in baseline_report["rows"]}]
    report = {"passed": bool(ok), "checks": len(rows), "baseline_checks": len(baseline_checks), "baseline_matched": sum(x["match"] for x in baseline_checks), "new_checks": [x["check"] for x in rows if x not in baseline_checks],
              "mismatches": [x["check"] for x in rows if not x["match"]], "baseline": args.baseline, "baseline_job": baseline_report.get("job"),
              "sources_attempt": str(sa), "materials_attempt": str(ma), "roman_materials_attempt": str(target_materials["roman"]),
              "profile_sha256": {t: ds.sha256_file(dp.profile_path(t)) for t in ("jwst", "roman")}, "seed": seed, "elapsed_s": round(time.perf_counter() - started, 1),
              "job": os.environ.get("SLURM_JOB_ID"), "rows": rows}
    out = Path(args.out) if args.out else CHECKS / f"damage_profile_identity_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".json.part")
    tmp.write_text(json.dumps(report, indent=2, default=float))
    tmp.replace(out)
    print(f"[identity done] passed={ok} checks={len(rows)} baseline={report['baseline_matched']}/{report['baseline_checks']} new={report['new_checks']} mismatches={report['mismatches']} report={out} "
          f"elapsed_s={report['elapsed_s']}", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
