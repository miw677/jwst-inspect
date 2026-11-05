#!/usr/bin/env python3
"""Check the CP1b C3 crater shape and its segment wavefront against public hypervelocity cratering references, and write the readings, quotes and cross-checks as tables."""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtlib import damage_sources as ds  # noqa: E402  fetch, page text and fact matching

IN_M, FT_M, PSI_PA = 0.0254, 0.3048, 6894.757293168  # unit definitions
REFS = [
    {"id": "nasa_tn_be_1965", "url": "https://ntrs.nasa.gov/api/citations/19650024237/downloads/19650024237.pdf", "landing": "https://ntrs.nasa.gov/citations/19650024237",
     "citation": "Hypervelocity impact damage characteristics in beryllium and graphite plates and tubes, NASA Lewis Research Center (1965), NTRS 19650024237"},
    {"id": "bernhard_1994", "url": "https://ntrs.nasa.gov/api/citations/19940030901/downloads/19940030901.pdf", "landing": "https://ntrs.nasa.gov/citations/19940030901",
     "citation": "Bernhard, R. P., See, T. H., Hoerz, F., Cintala, M. J. (1994), Craters in aluminum 1100 targets using glass projectiles at 1-7 km/s, LPSC XXV 107-108, NTRS 19940030901"},
]
QUOTES = {
    "nasa_tn_be_1965": [
        ("depth_reference", r"crater depths were defined with respect to the original target surfaces\. Crater diameters were also measured and recorded"),
        ("brittle_spall", r"The front surface spalled region surrounding the hemispherical crater is typical of im\S* ?pact craters in brittle materials"),
        ("spall_origin", r"confirm that the front spall fracture originates beneath the surface and that the spalled material is removed as fragments"),
        ("gamma_be", r"average \S+ values calculated for beryllium, ([\d.]+) for \S+ = 1/2 and ([\d.]+) for \S+ = 2/3"),
        ("be_samples", r"crater depths in beryllium plate and tube targets \((\d+) samples\)"),
        ("pyrex_sg", r"specific gravity, (\d\. ?\d+) f ?o ?r 3/32"),
        ("target_sg", r"larget specific gravity\. (\d\. ?\d+)"),
        ("fig4_target1_speed", r"target I, .{0,60}?Impact velocity, (\d+ ?\d{3}) feet per second"),
    ],
    "bernhard_1994": [
        ("al_glass_5_7", r"Craters in aluminum resulting from 5-7 km/s impacts typically yield an average of P/De = (\d+\.\d+)"),
        ("ldef_6061", r"Average values for P/De of ([\d.]+), ([\d.]+) and ([\d.]+) were observed on surfaces from the trailing, leading and space-facing directions that have mean encounter velocities of-?(\d+), (\d+), and (\d+) krn/s"),
        ("hemisphere_caveat", r"suggest that the relationship of P = 0\.5 Dc is only approximately correct"),
        ("projectile_molten", r"the projectile is completely molten at V >(\d+) km/s"),
    ],
}
TABLE_V_CAPTION = "TABLE V."
# OCR substitutions on Table V tokens: '%' stands for the footnote-a mark fused to a leading 2, a comma for a decimal point, and a bare three-digit depth lost its point
TOKEN_FIXES = [("%", "2"), (",", ".")]


def clean_number(token: str) -> float:
    """A Table V numeric token after the documented OCR substitutions; NaN when the cell is blank or dashed."""
    t = token
    for old, new in TOKEN_FIXES:
        t = t.replace(old, new)
    t = re.sub(r"OX1O6$", "", t.strip())
    t = re.sub(r"^[^\d.]+", "", t).replace(" ", "")
    t = t.rstrip(".")
    if not re.fullmatch(r"\d*\.?\d+", t):
        return float("nan")
    return float("." + t) if re.fullmatch(r"\d{3}", t) else float(t)


def table_v_rows(pdf: Path, page: int) -> pd.DataFrame:
    """Beryllium Table V rows (impact speed, angle, crater depth, depth over thickness, crater diameter, modulus) read from the layout text of its page."""
    text = subprocess.run(["pdftotext", "-layout", "-f", str(page), "-l", str(page), str(pdf), "-"], capture_output=True, text=True, check=True).stdout
    rows = []
    for line in text.splitlines():
        if "3/32" not in line:
            continue
        head, tail = line.split("3/32", 1)
        cells = [c for c in re.split(r"\s{2,}", tail.strip()) if c]
        # the speed cell is five digits, fused with the mass cell in one row and blank in another (that speed is read from its figure caption)
        hit = next((j for j in range(1, len(cells)) if cells[j] in ("0", "8", "55") and (len(re.sub(r"\D", "", cells[j - 1])) >= 5 or not re.search(r"\d", cells[j - 1]))), None)
        if hit is None or len(cells) < hit + 5:
            continue
        speed = re.sub(r"\D", "", cells[hit - 1])[-5:]
        rows.append({"row_in_table": len(rows) + 1, "line": line.strip(), "speed_fts": float(speed) if speed else float("nan"), "angle_deg": float(cells[hit]),
                     "depth_in": clean_number(cells[hit + 1]), "depth_over_thickness": clean_number(cells[hit + 2]), "crater_diameter_in": clean_number(cells[hit + 3]),
                     "modulus_mpsi": clean_number(cells[hit + 4]), "round": (re.findall(r"D-\d+", head) or [""])[0]})
    return pd.DataFrame(rows)


def eq1_depth_over_d(gamma, phi, rho_p, rho_t, speed_ms, angle_deg, modulus_pa):
    """Equation (1) of the NASA beryllium report in SI form: P/d = gamma (rho_p/rho_t)^phi (rho_t (v cos lambda)^2 / E)^(1/3)."""
    v = speed_ms * np.cos(np.radians(angle_deg))
    return gamma * (rho_p / rho_t) ** phi * (rho_t * v**2 / modulus_pa) ** (1 / 3)


def axisymmetric_profile(csv_path: Path) -> pd.DataFrame:
    """Mean height against radius from the four half-profiles of a cross-section table (position_m, height_x_m, height_y_m)."""
    xs = pd.read_csv(csv_path)
    r = xs.position_m.abs().to_numpy()
    h = xs[["height_x_m", "height_y_m"]].mean(axis=1).to_numpy()
    step = float(np.median(np.diff(np.sort(np.unique(r)))))
    out = pd.DataFrame({"r_m": r, "h_m": h}).assign(bin=np.round(r / step).astype(int)).groupby("bin", as_index=False).mean()
    return out.sort_values("r_m").reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cp1b-attempt", type=Path, required=True)
    ap.add_argument("--cp4-cross-section", type=Path, required=True)
    ap.add_argument("--sources-attempt", type=Path, required=True)
    ap.add_argument("--materials-attempt", type=Path, required=True)
    ap.add_argument("--run", default=os.environ.get("DT_CRATER_CHECK_RUN", "c3_a20"))
    a = ap.parse_args()
    out = a.out
    (out / "raw").mkdir(parents=True, exist_ok=True)
    print(f"[shape check] out={out} cp1b={a.cp1b_attempt.name} run={a.run} cp4={a.cp4_cross_section} sources={a.sources_attempt.name}", flush=True)

    # Fetch each reference through the ingest helper, reusing a matching earlier download.
    cache_path = out / "manifest.csv"
    cache = pd.read_csv(cache_path) if cache_path.exists() else None
    manifest = []
    for ref in REFS:
        row = ds.fetch_or_reuse(ref["url"], out / "raw" / f"{ref['id']}.pdf", cache)
        manifest.append({"id": ref["id"], "citation": ref["citation"], "landing": ref["landing"], **row})
    pd.DataFrame(manifest).to_csv(cache_path, index=False)
    print(f"[shape check] manifest {cache_path} rows={len(manifest)}", flush=True)

    # Match every quoted fact in its document's own text.
    quotes, facts = [], {}
    for ref in REFS:
        pages = ds.pdf_pages(out / "raw" / f"{ref['id']}.pdf")
        for fid, pattern in QUOTES[ref["id"]]:
            f = ds.find_fact(pages, pattern)
            facts[(ref["id"], fid)] = [g.replace(" ", "") for g in f["groups"]]
            quotes.append({"source_id": ref["id"], "fact": fid, "values": facts[(ref["id"], fid)], "page": f["page"], "snippet": f["snippet"]})
            print(f"[shape check] {ref['id']}.{fid} page {f['page']} values={facts[(ref['id'], fid)]}", flush=True)
        if ref["id"] == "nasa_tn_be_1965":
            table_page = ds.caption_page(pages, TABLE_V_CAPTION)
    heaney = pd.read_csv(a.sources_attempt / "outputs/tables/facts.csv")
    hrow = heaney[(heaney.source_id == "heaney_2010") & (heaney.fact == "typical_iron_crater")].iloc[0]
    damage_d, pit_d, pit_depth = [float(v) for v in ast.literal_eval(hrow["values"])]
    quotes.append({"source_id": "heaney_2010", "fact": "typical_iron_crater", "values": [damage_d, pit_d, pit_depth], "page": int(hrow["page"]), "snippet": hrow["snippet"]})
    pd.DataFrame(quotes).to_csv(out / "quotes.csv", index=False)

    # Read beryllium Table V and recover the report's average materials coefficient as a check on the reading.
    be = table_v_rows(out / "raw/nasa_tn_be_1965.pdf", table_page)
    gamma_half, gamma_two_thirds = [float(v) for v in facts[("nasa_tn_be_1965", "gamma_be")]]
    n_tests = float(facts[("nasa_tn_be_1965", "be_samples")][0])
    sg_p, sg_t = float(facts[("nasa_tn_be_1965", "pyrex_sg")][0]), float(facts[("nasa_tn_be_1965", "target_sg")][0])
    blank = be.speed_fts.isna()
    if blank.sum() > 1 or (blank.any() and be.index[blank][0] != 0):
        raise RuntimeError(f"Table V speed cells blank in rows {be.row_in_table[blank].tolist()}; only target 1 has a caption speed")
    be.loc[blank, "speed_fts"] = float(facts[("nasa_tn_be_1965", "fig4_target1_speed")][0])
    d_in = 3 / 32
    be["depth_over_diameter"] = be.depth_in / be.crater_diameter_in
    be["gamma_half"] = be.depth_in / d_in / eq1_depth_over_d(1.0, 0.5, sg_p * 1000, sg_t * 1000, be.speed_fts * FT_M, be.angle_deg, be.modulus_mpsi * 1e6 * PSI_PA)
    be.to_csv(out / "be_table_v.csv", index=False)
    print(f"[shape check] Table V page {table_page}: {len(be)} rows read of {n_tests:.0f}; recomputed mean gamma (phi 1/2) {be.gamma_half.mean():.3f} vs printed {gamma_half}", flush=True)
    if len(be) != int(n_tests) or abs(be.gamma_half.mean() - gamma_half) > float(os.environ.get("DT_CRATER_CHECK_GAMMA_TOL", "0.05")):
        raise RuntimeError(f"Table V reading does not reproduce the report: rows {len(be)} vs {n_tests:.0f}, gamma {be.gamma_half.mean():.3f} vs {gamma_half}")
    normal = be[(be.angle_deg == 0) & be.depth_over_diameter.notna()]

    # The CP1b crater and its scenario.
    t = a.cp1b_attempt / "outputs/tables"
    m = pd.read_csv(t / "c3_crater_metrics.csv").set_index("name").loc[a.run]
    s = pd.read_csv(t / "scenarios.csv").set_index("name").loc[a.run]
    mats = json.loads((a.materials_attempt / "outputs/materials.json").read_text())
    bem, prj = mats["beryllium"], mats[s.projectile]
    e_model = 9 * bem["bulk_pa"] * bem["shear_pa"] / (3 * bem["bulk_pa"] + bem["shear_pa"])
    eq_rows = []
    for phi, gamma in ((0.5, gamma_half), (2 / 3, gamma_two_thirds)):
        for label, modulus in (("model_E", e_model), ("table_room_E", float(be.modulus_mpsi.max()) * 1e6 * PSI_PA)):
            p = s.diameter * eq1_depth_over_d(gamma, phi, prj["rho0_kgm3"], bem["rho0_kgm3"], s.speed, 0.0, modulus)
            eq_rows.append({"phi": phi, "gamma": gamma, "modulus": label, "modulus_gpa": modulus / 1e9, "depth_m": p,
                            "diameter_lo_m": p / normal.depth_over_diameter.max(), "diameter_hi_m": p / normal.depth_over_diameter.min(), "sph_depth_over_eq": m.depth / p})
    eq = pd.DataFrame(eq_rows)
    eq.to_csv(out / "eq1_c3_depth.csv", index=False)

    # Wavefront contributions of bowl and rim from the CP4 cross-section, assuming axial symmetry, against the run's full-map value.
    prof = axisymmetric_profile(a.cp4_cross_section)
    dr = float(np.diff(prof.r_m).mean())
    deepest = int(prof.h_m.idxmin())
    up = prof.index[(prof.index > deepest) & (prof.h_m >= 0)]
    r_level = float(prof.r_m[up[0]]) if len(up) else float("nan")
    w = 2 * np.pi * prof.r_m * dr * prof.h_m**2
    bowl, rim = float(w[prof.r_m < r_level].sum()), float(w[prof.r_m >= r_level].sum())
    # the segment area cancels in the fractions; the absolute value uses the run's own full-map number
    contrib = {"depth_m": float(-prof.h_m.min()), "diameter_at_level_m": 2 * r_level, "rim_height_m": float(prof.h_m.max()), "edge_height_m": float(prof.h_m.iloc[-1]),
               "map_radius_m": float(prof.r_m.max()), "bowl_h2_frac": bowl / (bowl + rim), "rim_h2_frac": rim / (bowl + rim), "wfe_run_nm": float(m.wfe_rms_nm),
               "wfe_bowl_nm": float(m.wfe_rms_nm) * np.sqrt(bowl / (bowl + rim)), "wfe_rim_nm": float(m.wfe_rms_nm) * np.sqrt(rim / (bowl + rim)), "c3_local_nm": float(m.c3_local_nm)}
    contrib["depth_over_diameter"] = contrib["depth_m"] / contrib["diameter_at_level_m"]
    # with the bowl scaled to the equation (1) depth and the Table V diameter range, its h^2 scales as depth^2 times radius^2
    contrib["wfe_bowl_eq1_lo_nm"] = contrib["wfe_bowl_nm"] * float(eq.depth_m.min() / m.depth) * float(eq.diameter_lo_m.min() / m.diameter_at_level)
    contrib["wfe_bowl_eq1_hi_nm"] = contrib["wfe_bowl_nm"] * float(eq.depth_m.max() / m.depth) * float(eq.diameter_hi_m.max() / m.diameter_at_level)
    # a self-similar crater's segment rms scales as its size squared; equation (1) at fixed speed makes size scale as energy^(1/3)
    contrib["size_factor_for_local"] = float(np.sqrt(contrib["c3_local_nm"] / contrib["wfe_run_nm"]))
    contrib["energy_factor_for_local"] = contrib["size_factor_for_local"] ** 3
    contrib["energy_for_local_j"] = float(s.mass * s.speed**2 / 2) * contrib["energy_factor_for_local"]
    pd.DataFrame([contrib]).to_csv(out / "wfe_contributions.csv", index=False)

    ref_ratios = pd.DataFrame([
        {"reference": "nasa_tn_be_1965 Table V", "target": "hot-pressed Be (normal incidence)", "projectile": "Pyrex", "ratio": "crater depth / crater diameter", "n": len(normal),
         "min": normal.depth_over_diameter.min(), "mean": normal.depth_over_diameter.mean(), "max": normal.depth_over_diameter.max(), "speed_kms_min": normal.speed_fts.min() * FT_M / 1e3, "speed_kms_max": normal.speed_fts.max() * FT_M / 1e3},
        {"reference": "bernhard_1994", "target": "Al 1100", "projectile": "soda-lime glass", "ratio": "P/Dc", "n": float("nan"), "min": float("nan"),
         "mean": float(facts[("bernhard_1994", "al_glass_5_7")][0]), "max": float("nan"), "speed_kms_min": 5.0, "speed_kms_max": 7.0},
        {"reference": "bernhard_1994 (LDEF)", "target": "Al 6061-T6", "projectile": "natural", "ratio": "P/Dc", "n": float("nan"),
         "min": min(float(v) for v in facts[("bernhard_1994", "ldef_6061")][:3]), "mean": float("nan"), "max": max(float(v) for v in facts[("bernhard_1994", "ldef_6061")][:3]),
         "speed_kms_min": min(float(v) for v in facts[("bernhard_1994", "ldef_6061")][3:]), "speed_kms_max": max(float(v) for v in facts[("bernhard_1994", "ldef_6061")][3:])},
        {"reference": "heaney_2010 (one SPM crater)", "target": "Au/oxide on Be mirror", "projectile": "iron", "ratio": "pit depth / pit diameter", "n": 1,
         "min": pit_depth / pit_d, "mean": pit_depth / pit_d, "max": pit_depth / pit_d, "speed_kms_min": float("nan"), "speed_kms_max": float("nan")},
        {"reference": "heaney_2010 (one SPM crater)", "target": "Au/oxide on Be mirror", "projectile": "iron", "ratio": "pit depth / damage diameter", "n": 1,
         "min": pit_depth / damage_d, "mean": pit_depth / damage_d, "max": pit_depth / damage_d, "speed_kms_min": float("nan"), "speed_kms_max": float("nan")},
        {"reference": f"CP1b {a.run} (radial mean)", "target": "Be half-space", "projectile": s.projectile, "ratio": "depth / diameter at level", "n": 1,
         "min": m.depth / m.diameter_at_level, "mean": m.depth / m.diameter_at_level, "max": m.depth / m.diameter_at_level, "speed_kms_min": s.speed / 1e3, "speed_kms_max": s.speed / 1e3},
    ])
    ref_ratios.to_csv(out / "reference_ratios.csv", index=False)
    print(ref_ratios.to_string(index=False), flush=True)
    print(eq.to_string(index=False), flush=True)
    print(json.dumps(contrib, indent=1), flush=True)
    summary = {"tables": sorted(p.name for p in out.glob("*.csv")), "sha256": {p.name: ds.sha256_file(p) for p in sorted(out.glob("*.csv"))}}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"[shape check done] {out}", flush=True)


if __name__ == "__main__":
    main()
