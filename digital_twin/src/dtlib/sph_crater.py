"""Mirror crater runs with miluphcuda: particle setup, material config, run supervision and crater measurement."""

import itertools
import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

STALL_S = float(os.environ.get("DT_SPH_STALL_S", "900"))
POLL_S = float(os.environ.get("DT_SPH_POLL_S", "15"))
C3_RADIUS_MM_DEFAULT = "5.0"  # the CP1b C3 domain radius; its cases keep their unsuffixed names
SHAPE_METRICS = ("depth", "diameter_at_level", "rim_diameter", "rim_height")  # crater depth, bowl diameter at the original surface, rim-crest diameter and rim height


def target_hemisphere(radius, dx, layers, substrate, xp=np):
    """Simple-cubic lattice filling a hemisphere below z = 0, layered from the surface down; returns x, y, z, material id."""
    n = int(np.ceil(radius / dx))
    axis = (xp.arange(-n, n + 1) * dx).astype(xp.float64)
    zaxis = -(xp.arange(0, n + 1) + 0.5) * dx
    gx, gy, gz = xp.meshgrid(axis, axis, zaxis, indexing="ij")
    keep = gx**2 + gy**2 + gz**2 <= radius**2
    x, y, z = gx[keep], gy[keep], gz[keep]
    mat = xp.full(x.shape, substrate, dtype=xp.int32)
    top = 0.0
    for mid, thickness in layers:
        mat = xp.where((z > -(top + thickness)) & (z <= -top) & (mat == substrate), mid, mat)
        top += thickness
    return x, y, z, mat


def projectile_sphere(diameter, dx, gap, xp=np, match_volume=True, search=0.15, steps=301):
    """Simple-cubic lattice filling a sphere whose lowest particle sits one gap above the surface; the cut radius is chosen so the lattice volume matches the sphere's; returns x, y, z."""
    r0 = diameter / 2
    n = int(np.ceil(r0 * (1 + search) / dx))
    axis = (xp.arange(-n, n + 1) * dx).astype(xp.float64)
    gx, gy, gz = xp.meshgrid(axis, axis, axis, indexing="ij")
    rr = gx**2 + gy**2 + gz**2
    r = r0
    if match_volume:
        radii = np.linspace(r0 * (1 - search), r0 * (1 + search), steps)
        counts = np.asarray([int((rr <= c**2).sum()) for c in radii])
        r = float(radii[int(np.argmin(np.abs(counts * dx**3 - np.pi / 6 * diameter**3)))])
    keep = rr <= r**2
    z = gz[keep]
    return gx[keep], gy[keep], z - z.min() + gap


def planar_flyer(dx, width, depth, flyer, gap):
    """Square target slab below z = 0 and a flyer slab of the same width one gap above it; returns x, y, z and a flyer mask."""
    ax = (np.arange(int(round(width / dx))) + 0.5) * dx - width / 2
    tz = -(np.arange(int(round(depth / dx))) + 0.5) * dx
    fz = (np.arange(int(round(flyer / dx))) + 0.5) * dx + gap
    gx, gy, gz = np.meshgrid(ax, ax, np.concatenate([tz, fz]), indexing="ij")
    return gx.ravel(), gy.ravel(), gz.ravel(), gz.ravel() > 0


def graded_boundaries(dx, r_fine, radius):
    """Radial shell boundaries from the impact point: spacing dx inside r_fine, then growing in proportion to radius, ending at radius."""
    b = [0.0]
    while b[-1] < radius:
        b.append(b[-1] + dx * max(1.0, (b[-1] + 0.5 * dx) / r_fine))
    b[-1] = radius
    return np.asarray(b)


def shell_points(b_in, b_out, cap, rng):
    """Points of one spherical shell on latitude rings with a random azimuthal phase per ring, polar angle 0 to cap from the -z axis; returns x, y, z, volume."""
    t = b_out - b_in
    rc = 0.75 * (b_out**4 - b_in**4) / (b_out**3 - b_in**3)
    n_theta = max(1, int(round(cap * rc / t)))
    edges = np.linspace(0.0, cap, n_theta + 1)
    theta = 0.5 * (edges[:-1] + edges[1:])
    n_phi = np.maximum(1, np.rint(2 * np.pi * rc * np.sin(theta) / t).astype(np.int64))
    ring = np.repeat(np.arange(n_theta), n_phi)
    k = np.arange(ring.size) - np.repeat(np.cumsum(n_phi) - n_phi, n_phi)
    phi = 2 * np.pi * (k + rng.uniform(0.0, 1.0, n_theta)[ring]) / n_phi[ring]
    vol = (b_out**3 - b_in**3) / 3 * (np.cos(edges[:-1]) - np.cos(edges[1:]))[ring] * 2 * np.pi / n_phi[ring]
    th = theta[ring]
    return rc * np.sin(th) * np.cos(phi), rc * np.sin(th) * np.sin(phi), -rc * np.cos(th), vol


def shell_target(dx, r_fine, radius, layers, substrate, rng):
    """Graded hemispherical shells below z = 0 centred on the impact point, layered by depth from the surface; returns x, y, z, volume, local spacing, material id."""
    b = graded_boundaries(dx, r_fine, radius)
    parts = [(*shell_points(b0, b1, np.pi / 2, rng), b1 - b0) for b0, b1 in zip(b[:-1], b[1:], strict=True)]
    x, y, z, vol = (np.concatenate([p[i] for p in parts]) for i in range(4))
    spacing = np.concatenate([np.full(p[0].size, p[4]) for p in parts])
    mat = np.full(x.shape, substrate, dtype=np.int32)
    top = 0.0
    for mid, thickness in layers:
        mat = np.where((z > -(top + thickness)) & (z <= -top) & (mat == substrate), mid, mat)
        top += thickness
    return x, y, z, vol, spacing, mat


def shell_projectile(diameter, dx, gap, rng):
    """Uniform spherical shells filling a sphere exactly, its lowest particle one gap above the surface; returns x, y, z, volume, spacing."""
    radius = diameter / 2
    n = max(1, int(round(radius / dx)))
    b = np.linspace(0.0, radius, n + 1)
    parts = [shell_points(b0, b1, np.pi, rng) for b0, b1 in zip(b[:-1], b[1:], strict=True)]
    x, y, z, vol = (np.concatenate([p[i] for p in parts]) for i in range(4))
    return x, y, z - z.min() + gap, vol, radius / n


def write_particles(path, x, y, z, vz, mass, rho, mat, vx=None, sml=None, flaws=None):
    """Write the miluphcuda solid input: x y z vx vy vz mass density energy [smoothing length] material [flaw count, damage root] S(9) [activation strains], with vy zero and vx zero unless given; flaws is (count, strains) for a FRAGMENTATION build."""
    n = len(x)
    frame = pd.DataFrame({"x": x, "y": y, "z": z, "vx": np.zeros(n) if vx is None else vx, "vy": np.zeros(n), "vz": vz, "m": mass, "rho": rho, "e": np.zeros(n)})
    if sml is not None:
        frame["h"] = sml
    frame["mat"] = mat
    if flaws is not None:
        frame["nof"], frame["d"] = flaws[0], 0.0
    for k in range(9):
        frame[f"s{k}"] = 0.0
    tmp = Path(str(path) + ".part")
    if flaws is None:
        frame.to_csv(tmp, sep=" ", header=False, index=False, float_format="%.9e")
    else:
        # a row carries exactly its own flaw count of strains, so the flawed rows get their strains appended
        lines = frame.to_csv(sep=" ", header=False, index=False, float_format="%.9e").splitlines()
        flawed = np.flatnonzero(flaws[0] > 0)
        strains = pd.DataFrame(flaws[1][flawed]).to_csv(sep=" ", header=False, index=False, float_format="%.9e").splitlines()
        for i, extra in zip(flawed, strains, strict=True):
            lines[i] = f"{lines[i]} {extra}"
        tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(path)
    return n


def fracture_knobs():
    """Knobs of the Grady-Kipp flaw assignment: the log-space point in the profile's stressed-volume bracket, the flaws per particle (0 derives it) and the build's MAX_NUM_FLAWS."""
    return {"veff_point": float(os.environ.get("DT_SPH_FLAW_VEFF_POINT", "0.5")),  # 0 is the small-volume end (large k), 1 the large-volume end
            "flaws_per_particle": int(os.environ.get("DT_SPH_FLAWS_PER_PARTICLE", "0")),  # 0 takes ceil(ln N) of the flawed particles, the Benz-Asphaug mean
            "max_flaws": int(os.environ.get("DT_SPH_MAX_NUM_FLAWS", "40")),  # MAX_NUM_FLAWS of config/damage/miluphcuda/crater_frag_v2.defines
            "binary": Path(os.environ.get("DT_MILUPH_BINARY_FRAG", f"/data/scratch/{os.environ['USER']}/g1_24_fault_pack_v2/codes/miluphcuda-build/crater_frag_v2/build/miluphcuda"))}


def weibull_parameters(fracture, solver_young_pa, veff_point):
    """Grady-Kipp m and k of a flagged substrate: n(eps) = k eps^m flaws per volume, and a stressed volume V that fails at the characteristic strength with probability 1 - 1/e gives k = (E / sigma_theta)^m / V."""
    m = float(fracture["weibull_modulus"]["raw"])
    sigma = float(fracture["characteristic_strength"]["si"])
    lo, hi = (float(v) for v in fracture["effective_volume_bracket_m3"]["bracket"])
    if not 0.0 <= veff_point <= 1.0:
        raise ValueError(f"DT_SPH_FLAW_VEFF_POINT {veff_point} is outside [0, 1]")
    veff = float(np.exp(np.log(lo) + veff_point * (np.log(hi) - np.log(lo))))
    k = float((solver_young_pa / sigma) ** m / veff)
    return {"m": m, "k_per_m3": k, "veff_m3": veff, "veff_bracket_m3": [lo, hi], "veff_point": veff_point, "veff_label": fracture["effective_volume_bracket_m3"]["label"],
            "sigma_theta_pa": sigma, "solver_young_pa": solver_young_pa, "source_young_pa": float(fracture["young"]["si"]),
            "k_bracket_per_m3": [float((solver_young_pa / sigma) ** m / hi), float((solver_young_pa / sigma) ** m / lo)],
            "derivation": "k = (E / sigma_theta)^m / V_eff from P_f = 1 - exp(-k V_eff (sigma / E)^m) at sigma = sigma_theta; E is the solver Young modulus 9KG/(3K+G) of the material record"}


def flaw_strains(volume, flawed, m, k, per_particle, max_flaws, seed):
    """Activation strains of each flawed particle, the lowest per_particle of a Poisson process of rate k V_i eps^m in its own volume, so particles of graded size keep the flaw density; others get none."""
    n_flawed = int(flawed.sum())
    count = per_particle or int(np.ceil(np.log(n_flawed)))
    if count > max_flaws:
        raise ValueError(f"{count} flaws per particle exceed MAX_NUM_FLAWS {max_flaws} of the fracture build")
    # a child stream of the project seed, independent of the stream that placed the particles
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
    arrivals = np.cumsum(rng.exponential(size=(n_flawed, count)), axis=1)
    strains = np.zeros((len(volume), count))
    strains[flawed] = (arrivals / (k * volume[flawed, None])) ** (1.0 / m)
    return np.where(flawed, count, 0).astype(np.int32), strains


def material_cfg(path, materials, sml, fixed_sml=False):
    """Write a libconfig material file; each entry is one tabulated (type 7) or Tillotson (type 2) material dictionary, with per-particle smoothing lengths held at their file values when fixed_sml."""
    blocks = []
    for mid, m in enumerate(materials):
        eos = [f"            type = {m['type']}"] + [f"            {k} = {v}" for k, v in m["eos"].items()]
        hold = ["        factor_sml_min = 1.0", "        factor_sml_max = 1.0"] if fixed_sml else []
        blocks.append("\n".join(["    {", f"        ID = {mid}", f'        name = "{m["name"]}"', f"        sml = {sml:.6e}", *hold,
                                 "        artificial_viscosity = { alpha = 1.0; beta = 2.0; };", "        eos = {", *eos, "        };", "    }"]))
    text = "materials = (\n" + ",\n".join(blocks) + "\n);\n"
    tmp = Path(str(path) + ".part")
    tmp.write_text(text)
    tmp.replace(path)
    return text


def table_material(name, record, table_path):
    """Material dictionary for a Mie-Grueneisen table from the materials record."""
    return {"name": name, "type": 7, "eos": {"table_path": f'"{table_path}"', "n_rho": record["n_rho"], "n_e": record["n_e"],
                                             "aneos_rho_0": f"{record['rho0_kgm3']:.6e}", "aneos_bulk_cs": f"{record['bulk_cs_ms']:.6e}",
                                             "shear_modulus": f"{record['shear_pa']:.6e}", "bulk_modulus": f"{record['bulk_pa']:.6e}",
                                             "yield_stress": f"{(record['yield_pa'] or 0.0):.6e}"}}


def steinberg_material(name, record, table_path, steinberg):
    """Material dictionary for a Mie-Grueneisen table with Steinberg strength entries (beta, n, Ymax, plastic-strain offset, pressure coefficient per Pa) and rho_0 for the compression."""
    mat = table_material(name, record, table_path)
    mat["eos"].update({"rho_0": f"{record['rho0_kgm3']:.6e}", "steinberg_beta": f"{steinberg['beta']:.6e}", "steinberg_n": f"{steinberg['n']:.6e}",
                       "steinberg_ymax": f"{steinberg['ymax_pa']:.6e}", "steinberg_ep_offset": f"{steinberg['ep_offset']:.6e}",
                       "steinberg_pressure_coeff": f"{steinberg['pressure_coeff_per_pa']:.6e}"})
    return mat


def target_knob():
    """Target whose damage profile the crater and film cases read, the knob DT_TARGET."""
    return os.environ.get("DT_TARGET", "jwst")


def crater_profile(sources_attempt, materials_attempt, target=None, partial=False):
    """Resolved mirror-crater profile of a target (DT_TARGET when none is named): materials, layers, case facts, strength and spall flags and aperture area; partial builds a profile that still names gaps."""
    from dtlib import damage_profile as dp
    profile = dp.resolve(target or target_knob(), "mirror_crater", Path(sources_attempt), Path(materials_attempt), partial=partial)
    if not profile["applicable"] or not (profile["ready"] or partial):
        raise LookupError(f"{profile['target']} mirror_crater is not runnable: {profile.get('reason') or profile['gaps']}")
    return profile


def fill_projectile(profile, material, basis):
    """Copy of a crater profile whose flight projectile, a gap in the profile, is given by the run with its stated basis."""
    if profile["flight_projectile"] is not None:
        raise ValueError(f"{profile['target']} names its flight projectile {profile['flight_projectile']}; it is not a gap to fill")
    return {**profile, "flight_projectile": material, "flight_materials": [*profile["flight_materials"], material], "projectile_basis": basis}


def shell_case_particles(s, layers, target_id, projectile_id, materials, names, seed):
    """Particles of a graded shell case: target shells with layers, projectile shells on a trajectory through the impact point at angle_deg from the normal (in the x-z plane), masses from exact volumes, smoothing lengths from local spacing."""
    rng = np.random.default_rng(seed)
    tx, ty, tz, tvol, tsp, tmat = shell_target(s["dx"], s["r_fine"], s["radius"], layers, target_id, rng)
    qx, qy, qz, qvol, qsp = shell_projectile(s["diameter"], s["dx"], s["gap"], rng)
    angle = np.deg2rad(s.get("angle_deg", 0.0))
    rho0 = np.array([materials[k]["rho0_kgm3"] for k in names])
    mat = np.concatenate([tmat, np.full(qx.shape, projectile_id, dtype=np.int32)])
    vol = np.concatenate([tvol, qvol])
    sml = s["sml_factor"] * np.concatenate([tsp, np.full(qx.shape, qsp)])
    if angle == 0.0:
        vz = np.concatenate([np.zeros(tx.shape), np.full(qx.shape, -s["speed"])])
        return (np.concatenate([tx, qx]), np.concatenate([ty, qy]), np.concatenate([tz, qz]), vz, rho0[mat] * vol, rho0[mat], mat), sml, tmat, len(qx)
    # shift the sphere uprange so its centre's trajectory meets the surface at the origin; the gap stays the vertical clearance
    qx = qx - np.average(qz, weights=qvol) * np.tan(angle)
    vz = np.concatenate([np.zeros(tx.shape), np.full(qx.shape, -s["speed"] * np.cos(angle))])
    vx = np.concatenate([np.zeros(tx.shape), np.full(qx.shape, s["speed"] * np.sin(angle))])
    return (np.concatenate([tx, qx]), np.concatenate([ty, qy]), np.concatenate([tz, qz]), vz, rho0[mat] * vol, rho0[mat], mat, vx), sml, tmat, len(qx)


def _lattice_case(s, layers, names, materials):
    """Particles of a simple-cubic lattice case: the substrate hemisphere under the given layers and the last named material as a sphere falling normal to it."""
    tx, ty, tz, tmat = target_hemisphere(s["radius"], s["dx"], layers, 0)
    qx, qy, qz = projectile_sphere(s["diameter"], s["dx"], s["gap"])
    rho0 = np.array([materials[k]["rho0_kgm3"] for k in names])
    mat = np.concatenate([tmat, np.full(qx.shape, len(names) - 1)])
    vz = np.concatenate([np.zeros(tx.shape), np.full(qx.shape, -s["speed"])])
    return (np.concatenate([tx, qx]), np.concatenate([ty, qy]), np.concatenate([tz, qz]), vz, rho0[mat] * s["dx"] ** 3, rho0[mat], mat), tmat, len(qx)


def test_particles(s, profile, materials):
    """Particles of a lattice test-condition case: the profile's substrate under its layers, the lab projectile falling normal to it."""
    return _lattice_case(s, profile["test_layers"], profile["test_materials"], materials)


def c3_particles(s, profile, materials):
    """Particles of a lattice flight case: the profile's bare substrate and its flight projectile falling normal to it."""
    particles, _, nproj = _lattice_case(s, profile["flight_layers"], profile["flight_materials"], materials)
    return particles, nproj


MBAR_PA = 1e11


def read_rows(pdf, rows):
    """Table rows a profile pattern matches on the first page of a raw PDF that carries any, as floats where a column parses, with that page."""
    from dtlib import damage_sources as ds
    pattern = re.compile(rows["pattern"], re.M)
    for page, text in enumerate(ds.pdf_pages(Path(pdf), layout=rows.get("layout", False)), start=1):
        found = pattern.findall(text)
        if found:
            frame = pd.DataFrame(found, columns=rows["columns"])
            numeric = [c for c in rows["columns"] if pd.to_numeric(frame[c], errors="coerce").notna().all()]
            frame[numeric] = frame[numeric].astype(float)
            return frame, page
    raise LookupError(f"no rows of {rows['columns']} matched in {pdf}")


def fact_values(table, source_id, fact_id):
    """Numeric values of one matched fact in an attempt's facts table."""
    import ast

    from dtlib import damage_sources as ds
    return [ds.number(v) for v in ast.literal_eval(table[(table.source_id == source_id) & (table.fact == fact_id)]["values"].iloc[0])]


def read_pattern(pdf, pattern):
    """Numeric groups of a pattern matched in a raw PDF, with its page."""
    from dtlib import damage_sources as ds
    hit = ds.find_fact(ds.document_pages(Path(pdf), "pdf"), pattern, [])
    return [ds.number(v) for v in hit["groups"]], hit["page"]


def _raw_pdf(sources_attempt, materials_attempt, node):
    """Raw PDF a profile node names, in the attempt of its catalog."""
    return Path(materials_attempt if node.get("catalog") == "materials" else sources_attempt) / f"outputs/raw/{node['raw']}.pdf"


def read_crater_inputs(sources_attempt, materials_attempt, profile=None):
    """Laboratory, flight and substrate strength values of a target's crater cases, every one read from the attempts' tables and raw documents through its damage profile; the strength is None when the profile gives the substrate no strength model."""
    profile = profile or crater_profile(sources_attempt, materials_attempt)
    lab = {k: v["raw"] for k, v in profile["lab_facts"].items()}
    lab.update({v["key"].split(".", 1)[1]: v["raw"] for v in profile["layer_facts"].values()})
    flight = {k: v["raw"] for k, v in profile["flight_facts"].items()}
    for key, node in profile["raw_patterns"].items():
        groups, page = read_pattern(_raw_pdf(sources_attempt, materials_attempt, node), node["pattern"])
        flight[key], flight[f"{key.rsplit('_', 1)[0]}_page"] = groups[0], page
    from dtlib import damage_profile as dp
    facts = dp.Facts(sources_attempt, materials_attempt)
    size = profile["aperture"].get("flat_to_flat") or profile["aperture"]["diameter"]
    flight[size["fact"].split(".", 1)[1]] = dp.resolve_ref(size, facts)["raw"]
    for key, rule in profile["flight_derived"].items():
        total, removed = (flight[k] for k in rule["root_difference_of_squares"])
        flight[key] = float(np.sqrt(total**2 - (removed[0] if isinstance(removed, list) else removed) ** 2))
    flight["segment_area_m2"] = profile["aperture_area_m2"]
    strength = profile["strength"]
    if not strength or strength.get("model") != "steinberg":
        return lab, flight, None
    steinberg = dict(zip(strength["fields"], dp.resolve_ref(strength, facts)["raw"], strict=True))
    deriv, page = read_pattern(_raw_pdf(sources_attempt, materials_attempt, strength["derivatives"]), strength["derivatives"]["pattern"])
    steinberg.update(dict(zip(strength["derivatives"]["fields"], deriv, strict=True)), page=page)
    spall, spall_page = read_rows(_raw_pdf(sources_attempt, materials_attempt, profile["spall"]), profile["spall"]["rows"])
    steinberg.update({"spall_rs_gpa": float(spall.spall_rs_gpa.mean()), "spall_rs_range_gpa": [float(spall.spall_rs_gpa.min()), float(spall.spall_rs_gpa.max())],
                      "spall_pullback_range_gpa": [float(spall.spall_pullback_gpa.min()), float(spall.spall_pullback_gpa.max())], "spall_page": spall_page, "spall_tests": spall.to_dict(orient="records")})
    return lab, flight, steinberg


def crater_v2_knobs(run_mode):
    """Knobs of the graded-shell crater cases, read from the environment with their documented defaults."""
    full = run_mode == "full"
    return {"test_dx_nm": [float(v) for v in os.environ.get("DT_SPH_TEST_DX_NM", "50,35,25" if full else "50").split(",")],
            "test_radius_um": float(os.environ.get("DT_SPH_TEST_RADIUS_UM", "10.0")),  # domain radius; the release from it returns after the crater stops deepening
            "test_fine_d": float(os.environ.get("DT_SPH_TEST_FINE_D", "2.0")),  # radius of uniform spacing, in projectile diameters
            "c3_across": [int(v) for v in os.environ.get("DT_SPH_C3_ACROSS", "20" if full else "8").split(",")],  # impactor particles across its diameter
            "c3_radii_mm": [float(v) for v in os.environ.get("DT_SPH_C3_RADIUS_MM", C3_RADIUS_MM_DEFAULT).split(",")],  # domain radii; a radius other than the default names its cases _r<mm>mm
            "c3_radius_mm": float(os.environ.get("DT_SPH_C3_RADIUS_MM", C3_RADIUS_MM_DEFAULT).split(",")[0]), "c3_fine_d": float(os.environ.get("DT_SPH_C3_FINE_D", "4.0")),
            "c3_speed_kms": float(os.environ.get("DT_SPH_C3_SPEED_KMS", "20")), "sml_factor": float(os.environ.get("DT_SPH_SML_FACTOR", "2.8")),
            "end_frac": float(os.environ.get("DT_SPH_END_FRAC_RETURN", "1.0" if full else "0.3")), "dumps": int(os.environ.get("DT_SPH_DUMPS", "20")),
            "rk_precision": os.environ.get("DT_SPH_RK_PRECISION", "1e-1"), "seed": int(os.environ.get("DT_SEED", "50")),
            "binary": Path(os.environ.get("DT_MILUPH_BINARY_V2", f"/data/scratch/{os.environ['USER']}/g1_24_fault_pack_v2/codes/miluphcuda-build/crater_v3/build/miluphcuda")),
            "resume": os.environ.get("DT_SPH_RESUME", "1") == "1",
            "resume_binary": Path(os.environ.get("DT_MILUPH_BINARY_V2_RESUME", f"/data/scratch/{os.environ['USER']}/g1_24_fault_pack_v2/codes/miluphcuda-build/crater_v3/build/miluphcuda")),
            "strengthless_no_tension": os.environ.get("DT_SPH_STRENGTHLESS_NO_TENSION", "1") == "1"}


def crater_v2_scenarios(lab, flight, materials, knobs, profile):
    """Graded-shell lab test ladder (when the profile names a lab projectile) and flight-energy cases (the profile's flight case at the knob speed): geometry, fine radius, contact, boundary return and end times."""
    from dtlib import damage_profile as dp
    wave = materials[profile["wave_material"]]
    c_long = float(np.sqrt((wave["bulk_pa"] + 4 / 3 * wave["shear_pa"]) / wave["rho0_kgm3"]))
    out = []
    if profile["test_projectile"]:
        diameter, speed = (profile["lab_facts"][profile["test_case"][k]] for k in ("diameter", "speed"))
        d_lab = lab[profile["test_case"]["diameter"]] * dp.SI[diameter["unit"]]
        v_lab = float(np.mean(lab[profile["test_case"]["speed"]])) * dp.SI[speed["unit"]]
        test = profile["test_projectile"]
        for dx_nm in knobs["test_dx_nm"]:
            dx, radius = dx_nm * 1e-9, knobs["test_radius_um"] * 1e-6
            gap = (knobs["sml_factor"] + 1) * dx
            out.append({"name": f"test_dx{dx_nm:g}nm", "kind": "test", "dx": dx, "radius": radius, "r_fine": knobs["test_fine_d"] * d_lab, "speed": v_lab, "projectile": test,
                        "diameter": d_lab, "mass": materials[test]["rho0_kgm3"] * np.pi / 6 * d_lab**3, "gap": gap, "t_contact": gap / v_lab, "t_return": 2 * radius / c_long,
                        "t_end": gap / v_lab + knobs["end_frac"] * 2 * radius / c_long, "sml_factor": knobs["sml_factor"]})
    projectile = profile["flight_projectile"]
    if projectile is None:
        raise LookupError(f"{profile['target']} flight case names no projectile; fill the gap with fill_projectile and state its basis")
    v, name = knobs["c3_speed_kms"] * 1e3, profile["flight_name"]
    mass = 2 * flight[profile["flight_energy"]] / v**2
    d = (6 * mass / (np.pi * materials[projectile]["rho0_kgm3"])) ** (1 / 3)
    for across, radius_mm in itertools.product(knobs["c3_across"], knobs.get("c3_radii_mm", [knobs["c3_radius_mm"]])):
        dx, radius = d / across, radius_mm * 1e-3
        gap = (knobs["sml_factor"] + 1) * dx
        tag = "" if radius_mm == float(C3_RADIUS_MM_DEFAULT) else f"_r{radius_mm:g}mm"
        out.append({"name": f"{name}_a{across}{tag}", "kind": name, "dx": dx, "radius": radius, "r_fine": knobs["c3_fine_d"] * d, "speed": v, "projectile": projectile, "diameter": d, "mass": mass,
                    "gap": gap, "t_contact": gap / v, "t_return": 2 * radius / c_long, "t_end": gap / v + knobs["end_frac"] * 2 * radius / c_long, "sml_factor": knobs["sml_factor"]})
    return out, c_long


def coating_spall(spall_attempt, profile):
    """Sourced coating spall strengths in GPa, read from a coating-strength catalog attempt through the profile's fact keys: the coating mean, range and spread, and the overcoat bracket."""
    facts = pd.read_csv(Path(spall_attempt) / "outputs/tables/facts.csv")
    coating = fact_values(facts, *profile["coating_spall"]["coating"]["key"].split(".", 1))
    bracket = fact_values(facts, *profile["overcoat_spall_bracket"]["key"].split(".", 1))
    return {"gold_gpa": coating[2], "gold_range_gpa": coating[:2], "gold_sd_gpa": coating[3], "glass_range_gpa": bracket[:2]}


def layer_tension_cutoffs(s, profile):
    """Tension cutoffs of a ladder calibration case keyed by the profile's coating and overcoat materials."""
    return {profile["roles"]["coating"]: s["gold_cutoff_pa"], profile["roles"]["overcoat"]: s["oxide_cutoff_pa"]}


def ladder_knobs(run_mode):
    """Knobs of the crater ladder: the CP1b case knobs plus the calibration spacings and the number of oxide cutoff points across the sourced glass bracket."""
    full = run_mode == "full"
    return {**crater_v2_knobs(run_mode),
            "cal_dx_nm": [float(v) for v in os.environ.get("DT_SPH_CAL_DX_NM", "50,35" if full else "50").split(",")],
            "oxide_points": int(os.environ.get("DT_SPH_OXIDE_POINTS", "3" if full else "2"))}


def ladder_calibration_scenarios(lab, flight, materials, knobs, spall, profile):
    """Lab calibration cases: the CP1b test geometry at each calibration spacing, the coating cut at its sourced mean spall strength and the overcoat at points spanning its sourced bracket."""
    tests = [s for s in crater_v2_scenarios(lab, flight, materials, {**knobs, "test_dx_nm": knobs["cal_dx_nm"]}, profile)[0] if s["kind"] == "test"]
    return [{**s, "name": f"cal_{s['name'].removeprefix('test_')}_ox{ox:.2f}", "base": s["name"], "oxide_cutoff_pa": float(ox) * 1e9, "gold_cutoff_pa": spall["gold_gpa"] * 1e9}
            for s in tests for ox in np.linspace(*spall["glass_range_gpa"], knobs["oxide_points"])]


def crater_v2_dicts(names, materials, steinberg, pressure_coeff_per_pa, strengthless_no_tension=None, tension_cutoffs_pa=None, *, profile):
    """Material dictionaries of one case: the profile's Steinberg substrate when it flags one, the others tabulated with their constant yield, a material whose record gives no strength carrying no tension either, and any material named in tension_cutoffs_pa cut at that spall strength."""
    if strengthless_no_tension is None:
        strengthless_no_tension = os.environ.get("DT_SPH_STRENGTHLESS_NO_TENSION", "1") == "1"
    out = []
    for k in names:
        if k == profile["strength_material"]:
            if not np.isclose(materials[k]["yield_pa"], steinberg["y0_gpa"] * 1e9):
                raise ValueError(f"{k} yield {materials[k]['yield_pa']:.4e} Pa differs from the Steinberg Y0 {steinberg['y0_gpa']} GPa")
            mat = steinberg_material(k, materials[k], materials[k]["eos_table"], {"beta": steinberg["beta"], "n": steinberg["n"], "ymax_pa": steinberg["ymax_gpa"] * 1e9,
                                                                                "ep_offset": 0.0, "pressure_coeff_per_pa": pressure_coeff_per_pa})
            mat["eos"]["tension_cutoff"] = f"{steinberg['spall_rs_gpa'] * 1e9:.6e}"
            out.append(mat)
        else:
            mat = table_material(k, materials[k], materials[k]["eos_table"])
            # a zero yield makes the material a fluid in the strength model; without a sourced cavitation strength it is given no tension either
            if strengthless_no_tension and materials[k].get("yield_pa") == 0.0:
                mat["eos"]["no_tension"] = "1.0"
            if tension_cutoffs_pa and k in tension_cutoffs_pa:
                mat["eos"]["tension_cutoff"] = f"{tension_cutoffs_pa[k]:.6e}"
            out.append(mat)
    return out


def crater_v2_case(s, profile, materials, seed, target_only=False):
    """Particles, smoothing lengths and material names of one graded-shell case, materials and layers from the profile; target_only drops the projectile for the settling run."""
    if s["kind"] == "test":
        layers, names = profile["test_layers"], [*profile["test_materials"][:-1], s.get("projectile", profile["test_projectile"])]
    else:
        layers, names = profile["flight_layers"], profile["flight_materials"]
    particles, sml, tmat, nproj = shell_case_particles(s, layers, 0, len(names) - 1, materials, names, seed)
    if target_only:
        n = len(tmat)
        particles, sml, nproj = tuple(np.asarray(a)[:n] for a in particles), sml[:n], 0
    return particles, sml, names, nproj


def sha256_path(path, chunk=1 << 22):
    """Hex digest of a file."""
    import hashlib
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def h5_complete(path):
    """True when an HDF5 dump opens and its last particle rows read, so a run killed while writing it resumes from the dump before."""
    probe = ("import h5py, sys; f = h5py.File(sys.argv[1], 'r'); "
             "[f[k][-1] for k in ('x', 'v', *[k for k in ('p_min', 'deviatoric_stress', 'total_plastic_strain', 'sml') if k in f])]; f['time'][()]")
    return subprocess.run([H5_PYTHON, "-c", probe, str(path)], capture_output=True).returncode == 0


def case_lock(rdir):
    """Claim a case directory for this process, refusing when the Slurm job that holds it is still alive."""
    lock = Path(rdir) / "running.lock"
    if lock.exists():
        holder = lock.read_text().split()
        if holder and holder[0] != "none":
            state = subprocess.run(["squeue", "-h", "-j", holder[0], "-o", "%T"], capture_output=True, text=True).stdout.strip()
            if state and holder[0] != os.environ.get("SLURM_JOB_ID"):
                raise RuntimeError(f"{Path(rdir).name} is held by job {holder[0]} ({state}); refusing to run it twice")
    lock.write_text(f"{os.environ.get('SLURM_JOB_ID', 'none')} {os.getpid()} {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
    return lock


def last_steps(output):
    """Accepted and rejected step counts from the last time-step line of one solver output, or None when it has none."""
    tail = subprocess.run(["tail", "-c", "200000", str(output)], capture_output=True, text=True).stdout
    hits = TIME_LINE.findall(tail)
    return (int(hits[-1][2]), int(hits[-1][3])) if hits else (None, None)


def segment_wall_s(rdir, seg):
    """Wall time of one solver segment; a segment cut off by its job runs from its start stamp to its output's last write."""
    if seg.get("elapsed_s") is not None:
        return float(seg["elapsed_s"])
    import calendar
    started = calendar.timegm(time.strptime(seg["started_utc"], "%Y-%m-%dT%H:%M:%SZ"))
    return float((Path(rdir) / seg["output"]).stat().st_mtime - started)


def case_wall_s(rdir, rec):
    """Wall time of a finished case over all its solver segments."""
    import json
    path = Path(rdir) / "segments.json"
    return sum(segment_wall_s(rdir, seg) for seg in json.loads(path.read_text())) if path.exists() else float(rec["elapsed_s"])


def run_case(rdir, particles, mats, record_set, dx, t_end, sml_factor, dumps, rk_precision, binary, log, sml=None, material_dicts=None, resume_binary=None, flaws=None):
    """Write, run and record one solver case; a finished record is reused only when the regenerated inputs match its files byte for byte, and an unfinished run with the same inputs resumes from its last complete dump when a restart-capable binary is given."""
    # without resume_binary an unfinished run is recomputed from its first state, because the stock HDF5 restart resets the running extremes the analysis reads
    import json
    rdir = Path(rdir)
    rdir.mkdir(parents=True, exist_ok=True)
    dicts = material_dicts if material_dicts is not None else [table_material(k, record_set[k], record_set[k]["eos_table"]) for k in mats]
    cfg = material_cfg(rdir / "material.cfg.candidate", dicts, sml_factor * dx, fixed_sml=sml is not None)
    args = ["-f", "impact.0000", "-m", "material.cfg", "-n", str(dumps), "-t", f"{t_end / dumps:.6e}", "-I", "rk2_adaptive", "-Q", str(rk_precision), "-v", "-H", "-A"]
    write_particles(rdir / "impact.0000.candidate", *particles, sml=sml, flaws=flaws)
    key = sha256_path(rdir / "impact.0000.candidate")
    record = rdir / "done.json"
    same_inputs = (rdir / "impact.0000").exists() and (rdir / "material.cfg").exists() and key == sha256_path(rdir / "impact.0000") and cfg == (rdir / "material.cfg").read_text()
    if record.exists():
        rec = json.loads(record.read_text())
        if same_inputs and rec.get("args", args) == args:
            (rdir / "impact.0000.candidate").unlink()
            (rdir / "material.cfg.candidate").unlink()
            return {**rec, "cache": "hit", "input_sha256": key}
        raise RuntimeError(f"{rdir.name}: a finished record exists but its inputs differ from the regenerated ones; use a new attempt")
    lock = case_lock(rdir)
    start = 0
    if resume_binary is not None and same_inputs:
        for path in sorted(rdir.glob("impact.[0-9][0-9][0-9][0-9].h5"), reverse=True):
            k = int(path.name[7:11])
            if k == 0:
                break
            if h5_complete(path):
                start = k
                break
            path.replace(path.with_suffix(".h5.partial"))
            log({"resume": "partial dump set aside", "dump": path.name})
    segments_path = rdir / "segments.json"
    segments = json.loads(segments_path.read_text()) if start and segments_path.exists() else []
    if start == 0:
        (rdir / "impact.0000.candidate").replace(rdir / "impact.0000")
        (rdir / "material.cfg.candidate").replace(rdir / "material.cfg")
        run_args, stem, run_binary = args, "miluphcuda", Path(binary)
    else:
        (rdir / "impact.0000.candidate").unlink()
        (rdir / "material.cfg.candidate").unlink()
        cons_path = rdir / "conserved_quantities.log"
        lines = cons_path.read_text().splitlines(keepends=True)
        header = [line for line in lines if line.lstrip().startswith("#")]
        rows = [line for line in lines if line.strip() and not line.lstrip().startswith("#")]
        cons_path.write_text("".join(header + rows[: start + 1]))
        run_args, stem, run_binary = ["-X", "-f", f"impact.{start:04d}", "-m", "material.cfg", "-n", str(dumps - start), *args[6:]], f"miluphcuda.resume{start:04d}", Path(resume_binary)
        log({"resume": "from dump", "dump": start, "conserved_rows_kept": min(len(rows), start + 1), "binary": str(run_binary)})
    segment = {"start_dump": start, "args": run_args, "binary": str(run_binary), "binary_sha256": sha256_path(run_binary), "output": f"{stem}.output", "job": os.environ.get("SLURM_JOB_ID"),
               "device": os.environ.get("CUDA_VISIBLE_DEVICES"), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "returncode": None}
    segments_path.write_text(json.dumps([*segments, segment], indent=2))
    code, beats, elapsed = run_miluph(run_binary, rdir, run_args, log, t_end, stem=stem)
    segment.update(returncode=code, elapsed_s=elapsed, finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    segments = [*segments, segment]
    for seg in segments:
        seg["steps_accepted"], seg["steps_rejected"] = last_steps(rdir / seg["output"])
    segments_path.write_text(json.dumps(segments, indent=2))
    beats.to_csv(rdir / ("heartbeats.csv" if start == 0 else f"heartbeats.resume{start:04d}.csv"), index=False)
    if code != 0:
        raise RuntimeError(f"{rdir.name} solver exit {code}; see {rdir / (stem + '.error')}")
    cons = np.loadtxt(rdir / "conserved_quantities.log", comments="#", ndmin=2)
    total = cons[:, 5] + cons[:, 6]
    counted = [s for s in segments if s["steps_accepted"] is not None]
    rec = {"name": rdir.name, "returncode": code, "elapsed_s": float(sum(segment_wall_s(rdir, s) for s in segments)), "particles": len(particles[0]),
           "steps_accepted": sum(s["steps_accepted"] for s in counted) if counted else None, "steps_rejected": sum(s["steps_rejected"] for s in counted) if counted else None,
           "energy_drift": float(total[-1] / total[0] - 1), "energy_extreme": float(np.abs(total / total[0] - 1).max()), "conserved_rows": int(len(cons)),
           "dumps": len(list(rdir.glob("impact.[0-9][0-9][0-9][0-9].h5"))) - 1, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "materials": mats, "args": args, "input_sha256": key,
           "segments": len(segments), "binary_sha256": sorted({s["binary_sha256"] for s in segments}), "job": os.environ.get("SLURM_JOB_ID"), "device": os.environ.get("CUDA_VISIBLE_DEVICES")}
    record.write_text(json.dumps(rec, indent=2))
    lock.unlink(missing_ok=True)
    return {**rec, "cache": "miss"}


TIME_LINE = re.compile(r"Timestep information system: t=\s*([\d.eE+-]+)\s+dt=\s*([\d.eE+-]+).*?acc=\s*(\d+)\s+rej=\s*(\d+)")


def run_miluph(binary, workdir, args, log_heartbeat, end_time, stem="miluphcuda"):
    """Run miluphcuda in workdir, poll its log on a stall window, and return the exit status and heartbeat rows."""
    workdir = Path(workdir)
    output = workdir / f"{stem}.output"
    out, err = output.open("w"), (workdir / f"{stem}.error").open("w")
    started = time.time()
    proc = subprocess.Popen([str(binary), *args], cwd=workdir, stdout=out, stderr=err)
    rows, last_size, last_change = [], 0, time.time()
    while proc.poll() is None:
        time.sleep(POLL_S)
        size = output.stat().st_size
        if size != last_size:
            last_size, last_change = size, time.time()
        tail = subprocess.run(["tail", "-c", "20000", str(output)], capture_output=True, text=True).stdout
        hits = TIME_LINE.findall(tail)
        if hits:
            t, dt, acc, rej = hits[-1]
            row = {"elapsed_s": time.time() - started, "t": float(t), "dt": float(dt), "accepted": int(acc), "rejected": int(rej), "progress": float(t) / end_time,
                   "dumps": len(list(workdir.glob("*.h5")))}
            rows.append(row)
            log_heartbeat(row)
        if time.time() - last_change > STALL_S:
            probe = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
            log_heartbeat({"stall": True, "log_age_s": time.time() - last_change, "gpu": probe, "pid": proc.pid})
            proc.terminate()
            proc.wait()
            break
    out.close()
    err.close()
    return proc.returncode, pd.DataFrame(rows), time.time() - started


H5_PYTHON = os.environ.get("DT_H5_PYTHON", "/data/shared/env/miniforge3/envs/jwst-astro/bin/python")


def read_h5(path, converter, fields=("x", "v", "rho", "e", "p", "p_min", "p_max", "material_type", "time"), slice_y=None):
    """Read selected datasets of one miluphcuda HDF5 dump through the h5py converter, caching the archive beside the dump under its field list and slice."""
    import hashlib
    tag = ("full" if slice_y is None else f"slice{slice_y:.3e}") + "." + hashlib.sha1(",".join(fields).encode()).hexdigest()[:8]
    archive = Path(str(path).replace(".h5", f".{tag}.npz"))
    if not archive.exists():
        cmd = [H5_PYTHON, str(converter), str(path), str(archive), "--fields", ",".join(fields)]
        if slice_y is not None:
            cmd += ["--slice-y", str(slice_y)]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    with np.load(archive) as data:
        return {k: data[k] for k in data.files}


def surface_map(x, y, z, mask, extent, cell, xp=np):
    """Highest target-particle z per (x, y) cell centred on lattice points over a square extent; empty cells are NaN."""
    nb = 2 * int(round(extent / cell)) + 1
    ix = xp.clip(xp.rint(x[mask] / cell).astype(xp.int64) + nb // 2, 0, nb - 1)
    iy = xp.clip(xp.rint(y[mask] / cell).astype(xp.int64) + nb // 2, 0, nb - 1)
    flat = ix * nb + iy
    top = xp.full(nb * nb, -xp.inf)
    if xp is np:
        np.maximum.at(top, flat, z[mask])
    else:
        import cupyx
        cupyx.scatter_max(top, flat, z[mask])
    top = xp.where(xp.isfinite(top), top, xp.nan)
    return top.reshape(nb, nb)


def surface_material(x, y, z, mat, mask, extent, cell):
    """Material id of the highest masked particle in each (x, y) cell over a square extent; empty cells are -1."""
    nb = 2 * int(round(extent / cell)) + 1
    sel = mask & (np.abs(x) < extent) & (np.abs(y) < extent)
    ix = np.clip(np.rint(x[sel] / cell).astype(np.int64) + nb // 2, 0, nb - 1)
    iy = np.clip(np.rint(y[sel] / cell).astype(np.int64) + nb // 2, 0, nb - 1)
    flat = ix * nb + iy
    order = np.lexsort((z[sel], flat))
    last = np.r_[flat[order][1:] != flat[order][:-1], True]
    out = np.full(nb * nb, -1, dtype=np.int64)
    out[flat[order][last]] = mat[sel][order][last]
    return out.reshape(nb, nb)


def radial_profile(height, extent, cell, bins, xp=np):
    """Azimuthal mean and minimum of a height map in radial bins, with bin centres."""
    nb = height.shape[0]
    c = (xp.arange(nb) - nb // 2) * cell
    gx, gy = xp.meshgrid(c, c, indexing="ij")
    r = xp.sqrt(gx**2 + gy**2).ravel()
    h = height.ravel()
    edges = xp.linspace(0, extent, bins + 1)
    idx = xp.clip(xp.searchsorted(edges, r) - 1, 0, bins - 1)
    good = xp.isfinite(h) & (r < extent)
    total = xp.bincount(idx[good], weights=h[good], minlength=bins)
    count = xp.bincount(idx[good], minlength=bins)
    mean = total / xp.maximum(count, 1)
    return (edges[:-1] + edges[1:]) / 2, xp.where(count > 0, mean, xp.nan)


def azimuthal_radii(height, cell, level, depth, rays, frac, step_frac, smooth_cells=0.0, crest_window=np.inf, from_deepest=False, xp=np):
    """Crater edge and rim-crest radius along rays from the impact point through a bilinear interpolation of the height map, each ray smoothed over a length of cells; NaN where a ray never rises out of the crater."""
    if xp is np:
        from scipy.ndimage import map_coordinates
    else:
        from cupyx.scipy.ndimage import map_coordinates
    h = xp.nan_to_num(xp.asarray(height, dtype=xp.float64), nan=level)
    nb = h.shape[0]
    r = xp.arange(0, (nb // 2) * cell, step_frac * cell)
    theta = (xp.arange(rays) + 0.5) / rays * 2 * xp.pi - xp.pi
    ix = r[None, :] * xp.cos(theta)[:, None] / cell + nb // 2
    iy = r[None, :] * xp.sin(theta)[:, None] / cell + nb // 2
    prof = map_coordinates(h, xp.stack([ix.ravel(), iy.ravel()]), order=1, mode="nearest").reshape(rays, r.size)
    k = max(1, int(round(smooth_cells / step_frac)))
    if k > 1:
        csum = xp.cumsum(xp.pad(prof, ((0, 0), (k // 2, k - 1 - k // 2)), mode="edge"), axis=1)
        csum = xp.concatenate([xp.zeros((rays, 1)), csum], axis=1)
        prof = (csum[:, k:] - csum[:, :-k]) / k
    threshold = level - frac * depth
    rows = xp.arange(rays)
    idx = xp.arange(r.size)[None, :]
    # starting at each ray's deepest point keeps debris resting above the impact point from being read as the edge
    start = xp.argmin(prof, axis=1) if from_deepest else xp.zeros(rays, dtype=xp.int64)
    above = (prof >= threshold) & (idx >= start[:, None])
    found = above.any(axis=1)
    first = xp.argmax(above, axis=1)
    j0 = xp.clip(first - 1, 0, r.size - 1)
    h0, h1 = prof[rows, j0], prof[rows, first]
    w = xp.clip(xp.where(h1 != h0, (threshold - h0) / xp.where(h1 != h0, h1 - h0, 1.0), 0.0), 0.0, 1.0)
    edge = xp.where(found, r[j0] + w * (r[first] - r[j0]), xp.nan)
    window = (r[None, :] > edge[:, None]) & (r[None, :] <= crest_window * edge[:, None])
    crest = xp.where(found & window.any(axis=1), r[xp.argmax(xp.where(window, prof, -xp.inf), axis=1)], xp.nan)
    to_host = (lambda a: a) if xp is np else xp.asnumpy
    return to_host(theta), to_host(edge), to_host(crest)


def harmonic_amplitude(theta, radius, order):
    """Amplitude of one azimuthal harmonic of a radius against azimuth, relative to the mean radius, over the finite rays."""
    ok = np.isfinite(radius)
    return float(2 * np.abs(np.sum(radius[ok] * np.exp(-1j * order * theta[ok]))) / np.sum(radius[ok]))


def disc_edge_floor(shape, cell, radius, rays, step_frac, order, **measure):
    """Harmonic amplitude the ray edge measure reports for an ideal disc of one radius on the same map grid, its quantization floor."""
    nb = shape[0]
    c = (np.arange(nb) - nb // 2) * cell
    gx, gy = np.meshgrid(c, c, indexing="ij")
    disc = np.where(np.hypot(gx, gy) <= radius, -1.0, 0.0)
    theta, edge, _ = azimuthal_radii(disc, cell, 0.0, 1.0, rays, 0.5, step_frac, **measure)
    return harmonic_amplitude(theta, edge, order)


def crater_metrics(r, mean_h, ref_frac=0.2, inner_frac=0.25, ref=None, interpolate=False):
    """Depth below and diameter at a reference surface level (given, or the median of the outer profile), and rim height and diameter, from a radial profile; interpolate places the level crossing and the rim crest between bins."""
    r, mean_h = np.asarray(r), np.asarray(mean_h)
    ref = float(np.nanmedian(mean_h[r > (1 - ref_frac) * r.max()])) if ref is None else float(ref)
    inner = r < inner_frac * r.max()
    depth = ref - float(np.nanmin(mean_h[inner]))
    above = np.where(np.isfinite(mean_h) & (mean_h >= ref))[0]
    first_up = above[above > int(np.nanargmin(np.where(inner, mean_h, np.inf)))]
    level_d = float(2 * r[first_up[0]]) if first_up.size else float("nan")
    rim_i = int(np.nanargmax(mean_h))
    rim_r, rim_h = float(r[rim_i]), float(mean_h[rim_i])
    if interpolate and first_up.size and first_up[0] > 0 and np.isfinite(mean_h[first_up[0] - 1]):
        j = first_up[0]
        level_d = float(2 * (r[j - 1] + (ref - mean_h[j - 1]) / (mean_h[j] - mean_h[j - 1]) * (r[j] - r[j - 1])))
    if interpolate and 0 < rim_i < len(r) - 1 and np.all(np.isfinite(mean_h[rim_i - 1:rim_i + 2])):
        # vertex of the parabola through the highest bin and its neighbours
        h0, h1, h2 = mean_h[rim_i - 1], mean_h[rim_i], mean_h[rim_i + 1]
        curv = h0 - 2 * h1 + h2
        if curv < 0:
            shift = 0.5 * (h0 - h2) / curv
            rim_r, rim_h = float(r[rim_i] + shift * (r[rim_i + 1] - r[rim_i])), float(h1 - 0.25 * (h0 - h2) * shift)
    return {"depth": depth, "diameter_at_level": level_d, "rim_height": rim_h - ref, "rim_diameter": 2 * rim_r, "far_field_level": ref}


def shape_gate_knobs(late_default, resolution_default):
    """Late-growth and resolution tolerances of each crater shape metric: DT_GATE_C3_LATE_<M> and DT_GATE_C3_RESOLUTION_<M>, defaulting to the depth gate's and the test ladder's tolerances."""
    late_dumps = int(os.environ.get("DT_GATE_C3_LATE_DUMPS", "3"))  # dumps spanned by the late-growth change, as in the depth gate
    late = {m: float(os.environ.get(f"DT_GATE_C3_LATE_{m.upper()}", str(late_default))) for m in SHAPE_METRICS}
    resolution = {m: float(os.environ.get(f"DT_GATE_C3_RESOLUTION_{m.upper()}", str(resolution_default))) for m in SHAPE_METRICS}
    return {"late_dumps": late_dumps, "late": late, "resolution": resolution}


def shape_late_change(growth, dumps):
    """Relative change of each shape metric over the last dumps of a growth table, signed, over the last value."""
    late = growth.tail(dumps)
    return {m: float((late[m].iloc[-1] - late[m].iloc[0]) / late[m].iloc[-1]) for m in SHAPE_METRICS}


def shape_convergence_gates(final, growth, scenarios, knobs):
    """Gate rows for every C3 run's late growth, for each pair of runs one resolution step apart at one radius, and for each pair one radius step apart at one resolution."""
    rows = []
    for name, g in growth.items():
        for m, v in shape_late_change(g, knobs["late_dumps"]).items():
            rows.append({"gate": f"{name} {m} change over the last {knobs['late_dumps']} dumps", "kind": "late", "metric": m, "value": abs(v), "tolerance": knobs["late"][m]})
    frame = pd.DataFrame([{"name": n, "across": s["diameter"] / s["dx"], "radius": s["radius"]} for n, s in scenarios.items()])
    for axis, held in (("across", "radius"), ("radius", "across")):
        for _, group in frame.groupby(frame[held].round(9)):
            ordered = group.sort_values(axis).name.tolist()
            for coarse, fine in zip(ordered, ordered[1:], strict=False):
                for m in SHAPE_METRICS:
                    rows.append({"gate": f"{coarse} to {fine} {m} change", "kind": axis, "metric": m, "value": abs(final[fine][m] / final[coarse][m] - 1), "tolerance": knobs["resolution"][m]})
    return pd.DataFrame(rows)


def surface_mask(x, v, mat, target_ids, surface_z, ejecta_speed):
    """Target particles that are not ejecta, where ejecta sit above the original surface and move upward faster than a speed."""
    ejecta = (x[:, 2] > surface_z) & (v[:, 2] > ejecta_speed)
    return np.isin(mat, target_ids) & ~ejecta


def coating_damage(x0, y0, z0, x1, y1, z1, mask, displacement):
    """Diameter enclosing the coating particles displaced by more than a length, and their count."""
    d = np.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2 + (z1 - z0) ** 2)
    moved = mask & (d > displacement)
    if not moved.any():
        return 0.0, 0
    return float(2 * np.percentile(np.sqrt(x0[moved] ** 2 + y0[moved] ** 2), 95)), int(moved.sum())


def tension_curve(x0, y0, p_min, mask, thresholds):
    """Diameter enclosing 95 percent of the coating particles whose peak tension exceeded each threshold (Pa)."""
    r = np.sqrt(x0**2 + y0**2)
    out = []
    for s in thresholds:
        hit = mask & (-p_min >= s)
        out.append(float(2 * np.percentile(r[hit], 95)) if hit.sum() >= 3 else 0.0)
    return np.asarray(out)


def segment_wfe_rms(height, cell, segment_area):
    """RMS reflected wavefront error over a segment area from a local height map (twice the surface rms; zero outside the map)."""
    h = np.nan_to_num(np.asarray(height), nan=0.0)
    return float(2 * np.sqrt(np.sum(h**2) * cell**2 / segment_area))
