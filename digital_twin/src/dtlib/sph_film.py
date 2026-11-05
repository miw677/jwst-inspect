"""Thin-film perforation cases for miluphcuda: a free film disc on concentric rings, a projectile through it, and the open hole measured as Neish and Kibe measured it."""

import os

import numpy as np

from dtlib import sph_crater as sc


def film_disc(dx, thickness, radius, rng):
    """Particles of a free film disc of uniform spacing: layers through the thickness, concentric rings in each layer with a random azimuthal phase per ring; returns x, y, z, volume, spacing."""
    layers = max(1, int(round(thickness / dx)))
    dz = thickness / layers
    # ring bounds divide the radius exactly, so the disc carries the film's exact volume
    rings = max(1, int(round(radius / dx)))
    dr = radius / rings
    r = (np.arange(rings) + 0.5) * dr
    n_phi = np.maximum(1, np.rint(2 * np.pi * r / dx).astype(np.int64))
    ring = np.repeat(np.arange(rings), n_phi)
    k = np.arange(ring.size) - np.repeat(np.cumsum(n_phi) - n_phi, n_phi)
    xs, ys, zs, vols = [], [], [], []
    for j in range(layers):
        phi = 2 * np.pi * (k + rng.uniform(0.0, 1.0, rings)[ring]) / n_phi[ring]
        xs.append(r[ring] * np.cos(phi))
        ys.append(r[ring] * np.sin(phi))
        zs.append(np.full(ring.size, -(j + 0.5) * dz))
        # each ring carries the annulus area between its bounds, shared by its particles
        vols.append(np.pi * ((r[ring] + dr / 2) ** 2 - (r[ring] - dr / 2) ** 2) / n_phi[ring] * dz)
    x, y, z, vol = (np.concatenate(a) for a in (xs, ys, zs, vols))
    return x, y, z, vol, np.full(x.shape, max(dx, dz))


def film_knobs(run_mode):
    """Knobs of the perforation cases, read from the environment with their documented defaults."""
    full = run_mode == "full"
    return {"layers": [int(v) for v in os.environ.get("DT_FILM_LAYERS", "8,12,16" if full else "8").split(",")],  # particles across the smaller of the film thickness and the projectile, the resolution ladder
            "radius_dh": float(os.environ.get("DT_FILM_RADIUS_DH", "3.0")),  # film disc radius over the expected hole radius
            "end_crossings": float(os.environ.get("DT_FILM_END_CROSSINGS", "10.0" if full else "3.0")),  # run end in film longitudinal crossings of the expected hole radius after contact; the probe hole settled after about 3
            "kent_end_crossings": float(os.environ.get("DT_FILM_KENT_END_CROSSINGS", os.environ.get("DT_FILM_END_CROSSINGS", "10.0" if full else "3.0"))),  # the Kent case alone, default the common run end
            "nk_ratios": [float(v) for v in os.environ.get("DT_FILM_NK_RATIOS", "0.5,1,2,4" if full else "1").split(",")],  # projectile diameter over film thickness of the Neish-Kibe cases
            "nk_layers": int(os.environ.get("DT_FILM_NK_LAYERS", "12" if full else "8")),  # spacing of the ratio ladder
            "nk_speed_kms": float(os.environ.get("DT_FILM_NK_SPEED_KMS", "5")),  # the Neish-Kibe light-gas gun speed
            "resolution_ratio": float(os.environ.get("DT_FILM_RESOLUTION_RATIO", "1")),  # the Neish-Kibe ratio rerun over the layer ladder
            "kent_diameter_mm": float(os.environ.get("DT_FILM_KENT_DIAMETER_MM", "0.1")),  # the Kent projectile diameter simulated, f/d = 1/8 at the small end of their range
            "kent_layers": int(os.environ.get("DT_FILM_KENT_LAYERS", "8" if full else "4")),
            "sml_factor": float(os.environ.get("DT_SPH_SML_FACTOR", "2.8")), "dumps": int(os.environ.get("DT_SPH_DUMPS", "20")),
            "rk_precision": os.environ.get("DT_SPH_RK_PRECISION", "1e-1"), "seed": int(os.environ.get("DT_SEED", "50")),
            "voxel_frac": float(os.environ.get("DT_FILM_VOXEL_FRAC", "1.0")),  # voxel edge over the particle spacing for the sheet connectivity and the hole map
            "band_t": float(os.environ.get("DT_FILM_BAND_T", "3.0"))}  # film particles within this many thicknesses of the original plane count as film


def neish_kibe_hole(dp_over_t, a, b, c):
    """Hole diameter over film thickness from Neish-Kibe equation 3, dp/T = c + (Dh/T)(1 - a^(Dh/T + b)), solved by bisection."""
    lo, hi = 0.0, 10.0 * dp_over_t + 10.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if c + mid * (1 - a ** (mid + b)) < dp_over_t:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def film_scenario(name, film, projectile, thickness, diameter, speed, layers, expected_dh, materials, knobs, angle_deg=0.0, spacing="smaller", end_crossings=None):
    """One perforation case: spacing from the layer count across the smaller of film and projectile (or the film alone), disc radius from the expected hole, contact and end times from the film's longitudinal sound speed."""
    rec = materials[film]
    c_long = float(np.sqrt((rec["bulk_pa"] + 4 / 3 * rec["shear_pa"]) / rec["rho0_kgm3"]))
    dx = (thickness if spacing == "film" else min(thickness, diameter)) / layers
    cos_a = np.cos(np.deg2rad(angle_deg))
    # an oblique sphere cuts an ellipse whose major axis is the diameter over the cosine; the disc spans that axis
    radius = knobs["radius_dh"] * max(expected_dh, diameter) / 2 / cos_a
    gap = (knobs["sml_factor"] + 1) * dx
    t_contact = gap / (speed * cos_a)
    # the hole settles over sound crossings of the larger of the hole and the film's own scale; a hole smaller than twice the film thickness opens over the thickness
    settle_length = max(expected_dh, diameter / cos_a, 2 * thickness) / 2
    return {"name": name, "kind": "film", "film": film, "projectile": projectile, "thickness": thickness, "diameter": diameter, "speed": speed, "angle_deg": angle_deg, "layers": layers,
            "dx": dx, "radius": radius, "r_fine": radius, "gap": gap, "expected_dh": expected_dh, "c_long": c_long, "t_contact": t_contact,
            "t_end": t_contact + diameter / (speed * cos_a) + (knobs["end_crossings"] if end_crossings is None else end_crossings) * settle_length / c_long, "sml_factor": knobs["sml_factor"],
            "mass": materials[projectile]["rho0_kgm3"] * np.pi / 6 * diameter**3}


def film_profile(sources_attempt, materials_attempt=None, target=None):
    """Resolved film perforation profile of a target (DT_TARGET when none is named): the case film, its thickness and the Neish-Kibe and Kent gate projectiles, films and constants."""
    from pathlib import Path

    from dtlib import damage_profile as dp
    profile = dp.resolve(target or sc.target_knob(), "film_perforation_spray", Path(sources_attempt), Path(materials_attempt) if materials_attempt else None)
    if not profile["applicable"] or not profile["ready"]:
        raise LookupError(f"{profile['target']} film_perforation_spray is not runnable: {profile.get('reason') or profile['gaps']}")
    return profile


def perforation_inputs(sources_attempt, profile=None):
    """Neish-Kibe equation 3 constants, the case and Kent film thicknesses, and Kent's shot table, read from a damage-sources attempt through the target's damage profile (its case and gate facts alone when no resolved profile is given)."""
    from pathlib import Path

    import pandas as pd

    from dtlib import damage_profile as dp
    profile = profile or dp.resolve_film_case(sc.target_knob(), Path(sources_attempt))
    a, b = profile["nk_a_and_b"]["raw"]
    (c,) = profile["nk_constant"]["raw"]
    return {"nk": (a, b, c), "film_m": profile["film_thickness"]["si"], "kent_film_m": profile["kent_film_thickness"]["si"],
            "kent_tolerance_pct": profile["kent_tolerance_pct"]["raw"], "kent_shots": pd.read_csv(profile["kent_shots_table"])}


def perforation_scenarios(inputs, materials, knobs, profile):
    """Neish-Kibe ratio ladder with the profile's gate beads at their light-gas gun speed on the case film, its resolution ladder at one ratio, and one Kent case at the median speed of Kent's good shots."""
    a, b, c = inputs["nk"]
    t_nk, v_nk = inputs["film_m"], knobs["nk_speed_kms"] * 1e3
    film, beads = profile["film_material"], profile["nk_projectile"]
    out = []
    for ratio in knobs["nk_ratios"]:
        out.append(film_scenario(f"nk_r{ratio:g}_L{knobs['nk_layers']}", film, beads, t_nk, ratio * t_nk, v_nk, knobs["nk_layers"], neish_kibe_hole(ratio, a, b, c) * t_nk, materials, knobs))
    for layers in knobs["layers"]:
        if layers != knobs["nk_layers"] or knobs["resolution_ratio"] not in knobs["nk_ratios"]:
            ratio = knobs["resolution_ratio"]
            out.append(film_scenario(f"nk_r{ratio:g}_L{layers}", film, beads, t_nk, ratio * t_nk, v_nk, layers, neish_kibe_hole(ratio, a, b, c) * t_nk, materials, knobs))
    shots = inputs["kent_shots"]
    v_kent = float(shots[shots.comment == "Good"].speed_kms.median()) * 1e3
    d_kent = knobs["kent_diameter_mm"] * 1e-3
    # the Kent projectile is many film thicknesses across, so the film sets the spacing
    out.append(film_scenario(f"kent_d{d_kent * 1e6:g}um_L{knobs['kent_layers']}", profile["kent_film_material"], profile["kent_projectile"], inputs["kent_film_m"], d_kent, v_kent, knobs["kent_layers"], d_kent,
                             materials, knobs, spacing="film", end_crossings=knobs["kent_end_crossings"]))
    for s in out:
        s["nk_dh"] = neish_kibe_hole(s["diameter"] / s["thickness"], a, b, c) * s["thickness"]
    return out


def severity_knobs(run_mode):
    """Knobs of the severity ladder that covers the perforation scene draws, read from the environment with their documented defaults."""
    full = run_mode == "full"
    knobs = film_knobs(run_mode)
    knobs.update({"projectile": os.environ.get("DT_SEV_PROJECTILE", "styrolux"),  # catalog material standing in for the low-density meteoroid of the draws
                  "n_speeds": int(os.environ.get("DT_SEV_N_SPEEDS", "4" if full else "2")),  # speed points, geometric between the slowest and fastest draw
                  "n_ratios": int(os.environ.get("DT_SEV_N_RATIOS", "4" if full else "2")),  # projectile over film points, geometric between the smallest and largest draw
                  "angles_deg": [float(v) for v in os.environ.get("DT_SEV_ANGLES_DEG", "0,45,70" if full else "0,45").split(",")],
                  "core_ratio_index": int(os.environ.get("DT_SEV_CORE_RATIO_INDEX", "1" if full else "0")),  # the ratio carrying the speed by incidence grid
                  "ratio_speed_indices": [int(v) for v in os.environ.get("DT_SEV_RATIO_SPEED_INDICES", "0,-1").split(",")],  # speeds of the normal-incidence ratio sweep
                  "sev_layers": int(os.environ.get("DT_SEV_LAYERS", "6" if full else "4")),  # particles across the film thickness for the ladder
                  "resolution_layers": [int(v) for v in os.environ.get("DT_SEV_RESOLUTION_LAYERS", "4,6,8" if full else "4").split(",")],  # resolution ladder at the core ratio
                  "resolution_speed_index": int(os.environ.get("DT_SEV_RESOLUTION_SPEED_INDEX", "1" if full else "0")),
                  "expected_dh_dp": float(os.environ.get("DT_SEV_EXPECTED_DH_DP", "1.0")),  # disc sizing only: Kent's holes equal the sphere for f/d 1/8 to 1/80
                  "hole_disc_frac": float(os.environ.get("DT_GATE_HOLE_DISC_FRAC", "0.67")),  # hole radius allowed as a fraction of the disc radius before the edge can bound it
                  "eos_cell_frac": float(os.environ.get("DT_GATE_EOS_OUT_FRAC", "0.01"))})  # particle fraction allowed outside the EOS table in any dump
    return knobs


def severity_draws(draws_path):
    """Spans of the perforation scene draws: speed, incidence, projectile over film, film thickness and projectile density, with the thickness consistency checked."""
    import pandas as pd
    d = pd.read_parquet(draws_path) if str(draws_path).endswith(".parquet") else pd.read_csv(draws_path)
    t = d.diameter_m / d.dp_over_t
    spread = float((t.max() - t.min()) / t.median())
    if spread > 1e-9:
        raise ValueError(f"draw film thickness is not single-valued: {t.min():.3e} to {t.max():.3e} m (spread {spread:.2e})")
    return {"rows": len(d), "bands": sorted(d.band.unique()), "thickness_m": float(t.median()), "speed_ms": (float(d.speed_ms.min()), float(d.speed_ms.max())),
            "incidence_deg": (float(d.incidence_deg.min()), float(d.incidence_deg.max())), "dp_over_t": (float(d.dp_over_t.min()), float(d.dp_over_t.max())),
            "density_kgm3": (float(d.density_kgm3.min()), float(d.density_kgm3.max())), "table": d}


def severity_scenarios(draws, materials, knobs, film):
    """Severity ladder over the draw spans: a speed by incidence grid at the core ratio, a normal-incidence ratio sweep at the slowest and fastest speeds, and a resolution ladder at the core ratio."""
    t = draws["thickness_m"]
    speeds = np.geomspace(*draws["speed_ms"], knobs["n_speeds"])
    ratios = np.geomspace(*draws["dp_over_t"], knobs["n_ratios"])
    core = float(ratios[knobs["core_ratio_index"]])
    proj, f = knobs["projectile"], knobs["expected_dh_dp"]
    out, seen = [], set()

    def add(v, a, r, layers, role):
        name = f"sev_v{v / 1e3:.1f}_a{a:g}_r{r:.3g}_L{layers}"
        if name in seen:
            next(s for s in out if s["name"] == name)["roles"].append(role)
            return
        seen.add(name)
        s = film_scenario(name, film, proj, t, r * t, float(v), layers, f * r * t, materials, knobs, angle_deg=a, spacing="film")
        s.update({"dp_over_t": r, "roles": [role]})
        out.append(s)

    for v in speeds:
        for a in knobs["angles_deg"]:
            add(v, a, core, knobs["sev_layers"], "speed_incidence")
    for i in knobs["ratio_speed_indices"]:
        for r in ratios:
            add(speeds[i], 0.0, float(r), knobs["sev_layers"], "ratio")
    for layers in knobs["resolution_layers"]:
        add(speeds[knobs["resolution_speed_index"]], 0.0, core, layers, "resolution")
    return out, {"speeds_ms": speeds.tolist(), "ratios": ratios.tolist(), "core_ratio": core, "angles_deg": knobs["angles_deg"]}


def severity_coverage(draws, ladder):
    """Per band, the fraction of draws whose speed, incidence and ratio each lie inside the ladder's span."""
    d = draws["table"]
    inside = {"speed": d.speed_ms.between(min(ladder["speeds_ms"]) * (1 - 1e-9), max(ladder["speeds_ms"]) * (1 + 1e-9)),
              "incidence": d.incidence_deg.between(min(ladder["angles_deg"]), max(ladder["angles_deg"])),
              "ratio": d.dp_over_t.between(min(ladder["ratios"]) * (1 - 1e-9), max(ladder["ratios"]) * (1 + 1e-9))}
    rows = []
    for band, g in d.groupby("band"):
        row = {"band": band, "draws": len(g)}
        for k, m in inside.items():
            row[f"{k}_covered_frac"] = float(m[g.index].mean())
        row["all_covered_frac"] = float((inside["speed"] & inside["incidence"] & inside["ratio"])[g.index].mean())
        rows.append(row)
    return rows


def eos_out_of_table(d, names, eos_rows):
    """Per material, the fraction of particles whose density or specific energy in one dump lies outside its EOS table, the regime the solver extrapolates."""
    out = {}
    for i, mid in enumerate(names):
        m = d["material_type"] == i
        if not m.any():
            continue
        row = eos_rows[mid]
        rho, e = d["rho"][m], d["e"][m]
        outside = (rho > row["rho_max"]) | (rho < row["rho_min"]) | (e > row["e_max"])
        out[mid] = {"out_frac": float(outside.mean()), "rho_max_seen": float(rho.max()), "e_max_seen": float(e.max())}
    return out


def hole_series(rdir, s, converter, knobs, xp=np):
    """Hole diameter, film peak tension and projectile peak pressure in every dump of one perforation run."""
    import pandas as pd
    rows = []
    for dump in sorted(rdir.glob("impact.0*.h5"))[1:]:
        d = sc.read_h5(dump, converter, fields=("x", "material_type", "time", "p_min", "p_max"))
        film = d["material_type"] == 0
        dh, _ = hole_diameter(d["x"], film, s["dx"], s["thickness"], s["radius"], knobs, xp=xp)
        rows.append({"time_s": float(np.ravel(d["time"])[0]), "dh": dh, "dh_over_dp": dh / s["diameter"], "film_tension_peak_pa": float(-d["p_min"][film].min()),
                     "projectile_p_peak_pa": float(d["p_max"][~film].max())})
    return pd.DataFrame(rows), d


def debris_cloud(d, s, gaps_m, knobs, quantiles=(0.5, 0.9)):
    """Debris leaving the film's rear face in one dump: mass by material, speed and cone-angle quantiles by mass, and the ballistic footprint radius and areal mass density on a parallel layer at each gap."""
    x, v, mass, mat = d["x"], d["v"], d["m"], d["material_type"]
    rear = -s["thickness"]
    sel = (x[:, 2] < rear - knobs["band_t"] * s["thickness"]) & (v[:, 2] < 0)
    if not sel.any():
        return {"debris_mass_kg": 0.0}, None
    m, xs, vs = mass[sel], x[sel], v[sel]
    speed = np.linalg.norm(vs, axis=1)
    angle = np.degrees(np.arccos(np.clip(-vs[:, 2] / speed, -1.0, 1.0)))

    def wq(values, q):
        order = np.argsort(values)
        cum = np.cumsum(m[order]) / m.sum()
        return float(values[order][np.searchsorted(cum, q)])
    out = {"debris_mass_kg": float(m.sum()), "projectile_mass_frac": float(m[mat[sel] == 1].sum() / m.sum()), "film_mass_kg": float(m[mat[sel] == 0].sum())}
    for q in quantiles:
        out[f"speed_p{int(q * 100)}_ms"], out[f"angle_p{int(q * 100)}_deg"] = wq(speed, q), wq(angle, q)
    footprint = []
    for gap in gaps_m:
        # each particle flies straight from where it is to the plane one gap below the rear face
        tof = (xs[:, 2] - (rear - gap)) / -vs[:, 2]
        r = np.hypot(xs[:, 0] + vs[:, 0] * tof, xs[:, 1] + vs[:, 1] * tof)
        r90 = wq(r, 0.9)
        footprint.append({"gap_m": gap, "r90_m": r90, "areal_kg_m2": 0.9 * float(m.sum()) / (np.pi * r90**2)})
    return out, footprint


def film_case(s, materials, seed):
    """Particles, smoothing lengths and material names of one perforation case, the projectile on a trajectory through the disc centre."""
    rng = np.random.default_rng(seed)
    fx, fy, fz, fvol, fsp = film_disc(s["dx"], s["thickness"], s["radius"], rng)
    qx, qy, qz, qvol, qsp = sc.shell_projectile(s["diameter"], s["dx"], s["gap"], rng)
    angle = np.deg2rad(s.get("angle_deg", 0.0))
    qx = qx - np.average(qz, weights=qvol) * np.tan(angle)
    names = [s["film"], s["projectile"]]
    rho0 = np.array([materials[k]["rho0_kgm3"] for k in names])
    mat = np.concatenate([np.zeros(fx.shape, dtype=np.int32), np.ones(qx.shape, dtype=np.int32)])
    vol = np.concatenate([fvol, qvol])
    vz = np.concatenate([np.zeros(fx.shape), np.full(qx.shape, -s["speed"] * np.cos(angle))])
    vx = np.concatenate([np.zeros(fx.shape), np.full(qx.shape, s["speed"] * np.sin(angle))])
    sml = s["sml_factor"] * np.concatenate([fsp, np.full(qx.shape, qsp)])
    particles = (np.concatenate([fx, qx]), np.concatenate([fy, qy]), np.concatenate([fz, qz]), vz, rho0[mat] * vol, rho0[mat], mat, vx)
    return particles, sml, names, len(qx)


def film_dicts(names, materials, film_cutoff_pa):
    """Material dictionaries of a perforation case: the film with its constant yield and a tension cutoff at its failure stress, the strengthless projectile without tension."""
    film = sc.table_material(names[0], materials[names[0]], materials[names[0]]["eos_table"])
    film["eos"]["tension_cutoff"] = f"{film_cutoff_pa:.6e}"
    projectile = sc.table_material(names[1], materials[names[1]], materials[names[1]]["eos_table"])
    if materials[names[1]].get("yield_pa") == 0.0:
        projectile["eos"]["no_tension"] = "1.0"
    return [film, projectile]


def hole_diameter(x1, film_mask, dx, thickness, radius, knobs, xp=np):
    """Equivalent-circle diameter of the hole the main film sheet encloses around the impact point in projection, the margin Neish and Kibe traced; also returns the projected sheet map."""
    import cupyx.scipy.ndimage as cnd
    vox = knobs["voxel_frac"] * dx
    half = knobs["band_t"] * thickness
    keep = film_mask & (np.abs(x1[:, 2] + thickness / 2) < half)
    p = xp.asarray(x1[keep])
    n, nz = int(np.ceil(2 * radius / vox)), int(np.ceil(2 * half / vox))
    ijk = xp.stack([xp.floor((p[:, 0] + radius) / vox), xp.floor((p[:, 1] + radius) / vox), xp.floor((p[:, 2] + thickness / 2 + half) / vox)], axis=1).astype(xp.int64)
    ok = ((ijk >= 0) & (ijk < xp.asarray([n, n, nz]))).all(axis=1)
    occupied = xp.zeros((n, n, nz), dtype=bool)
    occupied[ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]] = True
    # the sheet is the largest 26-connected body; debris parted from it by an empty voxel cannot close the hole in projection
    labels, count = cnd.label(occupied, structure=xp.ones((3, 3, 3), dtype=bool))
    if int(count) == 0:
        return 0.0, occupied.any(axis=2)
    sizes = xp.bincount(labels.ravel())
    sizes[0] = 0
    sheet = (labels == int(xp.argmax(sizes))).any(axis=2)
    enclosed, _ = cnd.label(cnd.binary_fill_holes(sheet) & ~sheet)
    centre = int(enclosed[n // 2, n // 2])
    if centre == 0:
        return 0.0, sheet
    area = float((enclosed == centre).sum()) * vox**2
    return float(2 * np.sqrt(area / np.pi)), sheet
