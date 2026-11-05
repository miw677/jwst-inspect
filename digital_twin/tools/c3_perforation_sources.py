#!/usr/bin/env python3
"""Fetch and quote the public sources on the JWST PMSA facesheet and rib thickness, the O-30 density, the beryllium plate impact tests and the single-wall perforation criterion, through dtlib.damage_sources, and derive the facesheet bracket and the perforation energies from the quoted numbers alone."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtlib import damage_sources as ds  # noqa: E402  fetch, page text and fact matching

NTRS = "https://ntrs.nasa.gov/api/citations"
REFS = [
    {"id": "ctemag_2018", "kind": "html", "url": "https://www.ctemag.com/articles/telescope-look-earliest-light",
     "citation": "Cutting Tool Engineering, Telescope to look for earliest light (Axsys machining of the JWST segments on Mitsui Seiki machines)"},
    {"id": "engsubcon_mitsui", "kind": "html", "url": "https://rbpublishing.co.uk/engsubcon/wp/mitsui-seiki-reflects-on-major-investment/",
     "citation": "Engineering Subcontractor, Mitsui Seiki reflects on major investment (Axsys JWST beryllium segment machining)"},
    {"id": "mmsonline_axsys", "kind": "html", "url": "https://www.mmsonline.com/articles/volumetric-accuracy-is-key-to-machining-james-webb-telescope",
     "citation": "Modern Machine Shop, Volumetric Accuracy Is Key to Machining James Webb Telescope"},
    {"id": "nasa_mirror_2008", "kind": "html", "url": "https://web.archive.org/web/20080529052057/http://www.jwst.nasa.gov/mirror.html",
     "citation": "NASA JWST web page The Mirror, Internet Archive capture of 2008-05-29"},
    {"id": "coyle_tutorial", "url": "https://wp.optics.arizona.edu/optomech/wp-content/uploads/sites/53/2016/10/L.-Coyle-Tutorial.pdf",
     "citation": "Coyle, L., beryllium mirror tutorial, University of Arizona OPTI 521 optomechanics tutorials"},
    {"id": "materion_space", "url": "https://hkvxni.files.cmp.optimizely.com/download/fe1d26fca03f11ee95d02a9d39cb20af",
     "citation": "Materion Brush Beryllium, Space Telescopes (beryllium for space telescope mirrors), property table"},
    {"id": "stahl_2010", "url": f"{NTRS}/20100035687/downloads/20100035687.pdf", "citation": "Stahl, H. P., JWST Primary Mirror Technology Development, NTRS 20100035687"},
    {"id": "cohen_2015", "url": f"{NTRS}/20150019873/downloads/20150019873.pdf",
     "citation": "Cohen, L. M., NASA James Webb Space Telescope Engineering of the Primary Mirror Segment Assemblies (PMSA) and the Primary Mirror Backplane Support Structure (PMBSS), NTRS 20150019873"},
    {"id": "menzel_2023", "url": f"{NTRS}/20230009106/downloads/Design%20of%20JWST%20Final%20in%20Publication.pdf",
     "citation": "Menzel, M. et al. (2023), The Design, Verification, and Performance of the James Webb Space Telescope, PASP 135, 058002, NTRS 20230009106"},
    {"id": "moorhead_2023", "url": f"{NTRS}/20230008990/downloads/ACM_slides_no3rdparty.pdf",
     "citation": "Moorhead, A. et al., The Meteoroid Environment Encountered By the James Webb Space Telescope, NTRS 20230008990"},
    {"id": "nasa_tn_be_1965", "url": f"{NTRS}/19650024237/downloads/19650024237.pdf",
     "citation": "Hypervelocity impact damage characteristics in beryllium and graphite plates and tubes, NASA Lewis Research Center (1965), NTRS 19650024237"},
    {"id": "christiansen_2003", "url": f"{NTRS}/20030068423/downloads/20030068423.pdf",
     "citation": "Christiansen, E. L. (2003), Meteoroid/Debris Shielding, NASA TP-2003-210788, NTRS 20030068423"},
    {"id": "ryan_ble_2009", "url": "https://www.lpi.usra.edu/lpi/contribution_docs/LPI-001804.pdf",
     "citation": "Ryan, S. et al., Micrometeoroid and Orbital Debris (MMOD) Shield Ballistic Limit Analysis Program, LPI contribution 1804 (NTRS N20090016726)"},
]
# key -> regex; with capture groups the groups are the numbers the derivation reads, without them the whole match is the quote
QUOTES: dict[str, list[tuple[str, str]]] = {
    "ctemag_2018": [
        ("pockets", r"The reverse side of each mirror segment has (600) 2\.5.{1,3}-square \(63\.5mm\) pockets"),
        ("pocket_wall", r"the pocket wall measures from 0\.020.{1,3} to 0\.299.{1,3} \(([\d.]+)mm to ([\d.]+)mm\) thick"),
        ("facesheet_spec", r"The mirror surface itself has a specified thickness of 0\.098.{1,3} \(([\d.]+)mm\)"),
    ],
    "engsubcon_mitsui": [
        ("facesheet_tol", r"a mirror finish on the surface with a dimensional thickness of just ([\d.]+) mm that had to be maintained with a profile tolerance of \+/- ([\d.]+) mm"),
        ("rib_min", r"rib thicknesses as fine as ([\d.]+) mm"),
    ],
    "mmsonline_axsys": [("rib_range", r"600 pockets with eight different rib structures ranging in thickness from ([\d.]+) to ([\d.]+) inches")],
    "nasa_mirror_2008": [("rib_1mm", r"The ribs are only about (1) millimeter")],
    "coyle_tutorial": [("amsd_blank", r"The ribs averaged ([\d.]+) mm thick and the face plate was ([\d.]+) mm thick")],
    "materion_space": [("o30_density", r"Units g/cm3 GPa .{0,40}?O-30 Be ([\d.]+) ([\d.]+)")],
    "stahl_2010": [("design_table", r"1\.52 m (600) (59) mm 260 Hz ([\d.]+) kg/m ?2")],
    "cohen_2015": [("area", r"over the 1\.5m \(point to point\), ([\d.]+)m2 surface area"),
                   ("facesheet_optimized", r"The thickness of the face sheet was also optimized for these e\S*ects as well as e\S*ects of polishing")],
    "menzel_2023": [("cause_whiffletree", r"su\S*ciently high energy to penetrate the Be PMSA and strike the whi\S*etree support structure behind it")],
    "moorhead_2023": [("energy_estimate", r"We estimate it at (\d+) J but the 95% con\S*dence interval ranges from (\d+) J to (\d+) J"),
                      ("hydrocode_energy", r"Hydrocode simulations of the impact suggest an energy around (\d+) J")],
    "nasa_tn_be_1965": [
        ("thin_disk_rear_spall", r"The r ?e ?a ?r target surface \(fig\. 5\) showed spall damage"),
        ("thick_disk_no_spall", r"The r ?e ?a ?r surface of the target \(not shown\) was not spalled by the impact of the projectile"),
        ("semi_infinite_rear", r"r ?e ?a ?r surface of this beryllium target had no observable deformation o ?r damage"),
        ("gamma_be", r"The average y values calculated for beryllium, ([\d.]+) for cp = 1/2 and ([\d.]+) for cp = 2/3"),
        ("target2_caption", r"6\.0-inch-diameter by O\.5O-inch~thickberyllium disk target \(target 2\)\. Impact velocity, 23 800 feet per second"),
        # table V columns as the text layer orders them: penetration depths of targets 1 to 4 in inches, then the depth over thickness of targets 1 and 2
        ("table_v_target2", r"0\.190 (197) 185 ,219 0\.0475 ,(394)"),
    ],
    "christiansen_2003": [("k_perforation", r"minimum rear wall thickness to prevent perforation is given by the following equation, ,t = ([\d.]+) P"),
                          ("k_detached", r"to prevent detached spall: ,t = ([\d.]+) P")],
    "ryan_ble_2009": [("k_single_wall", r"k = ([\d.]+); ([\d.]+); ([\d.]+) for incipient spallation, detached spallation, and perforation, respectively")],
}
RENDER = {"nasa_tn_be_1965": [12, 24]}  # table V and equation (1) are a table and an image the text layer garbles; the renders are the visual check
RENDER_DPI = int(os.environ.get("DT_C3PERF_RENDER_DPI", "110"))
IN_M = 0.0254


def groups(quotes: list[dict], rid: str, key: str) -> list[float]:
    """Numbers a quote captured, by source id and key."""
    row = next(q for q in quotes if q["id"] == rid and q["key"] == key)
    return [float(g) for g in json.loads(row["groups"])]


def bracket(quotes: list[dict]) -> tuple[pd.DataFrame, dict]:
    """Facesheet bracket rows: the stated machined values, the AMSD heritage face plate, and the mass-budget limits from the areal density with the rib share as the unknown."""
    pockets, depth_mm, sigma = groups(quotes, "stahl_2010", "design_table")
    rho_gcc, young_gpa = groups(quotes, "materion_space", "o30_density")
    (area_m2,) = groups(quotes, "cohen_2015", "area")
    rho = rho_gcc * 1e3
    (spec_mm,) = groups(quotes, "ctemag_2018", "facesheet_spec")
    nominal_mm, tol_mm = groups(quotes, "engsubcon_mitsui", "facesheet_tol")
    wall_lo, wall_hi = groups(quotes, "ctemag_2018", "pocket_wall")
    amsd_rib, amsd_face = groups(quotes, "coyle_tutorial", "amsd_blank")
    rows = [
        {"row": "stated_machined_spec", "t_mm": spec_mm, "basis": "Axsys machining specification of the mirror surface thickness, before Tinsley grinding and polishing", "source": "ctemag_2018.facesheet_spec"},
        {"row": "stated_machined_low", "t_mm": nominal_mm - tol_mm, "basis": "2.5 mm minus its profile tolerance", "source": "engsubcon_mitsui.facesheet_tol"},
        {"row": "stated_machined_high", "t_mm": nominal_mm + tol_mm, "basis": "2.5 mm plus its profile tolerance", "source": "engsubcon_mitsui.facesheet_tol"},
        {"row": "amsd_heritage_face", "t_mm": amsd_face, "basis": "AMSD O-30 blank face plate, the lower-areal-density precursor; not a statement about the flight segments", "source": "coyle_tutorial.amsd_blank"},
        {"row": "mass_ceiling", "t_mm": sigma / rho * 1e3, "basis": "all substrate areal density in the facesheet, no ribs", "source": "stahl_2010.design_table, materion_space.o30_density"},
    ]
    cell = area_m2 / pockets
    # rib length per unit mirror area for a tiling of equal cells, each rib shared by two cells; the pocket shape is not sourced
    shapes = {"triangle": 6 / (np.sqrt(3) * np.sqrt(4 * cell / np.sqrt(3))), "square": 2 / np.sqrt(cell), "hexagon": 2 / (np.sqrt(3) * np.sqrt(2 * cell / (3 * np.sqrt(3))))}
    for shape, length in shapes.items():
        for wall in (wall_lo, wall_hi):
            # uniform ribs of one wall thickness through the substrate depth below the facesheet: sigma = rho (t + w (H - t) L)
            w, depth = wall * 1e-3, depth_mm * 1e-3
            t = (sigma / rho - w * depth * length) / (1 - w * length)
            rows.append({"row": f"uniform_ribs_{shape}_w{wall:g}mm", "t_mm": t * 1e3, "basis": f"{shape} cells of the mean pocket area {cell * 1e6:.0f} mm2, every rib {wall:g} mm thick over the {depth_mm:g} mm substrate, no pads or edge rib",
                         "source": "stahl_2010.design_table, cohen_2015.area, ctemag_2018.pocket_wall, materion_space.o30_density"})
    frame = pd.DataFrame(rows)
    frame["facesheet_mass_frac"] = rho * frame.t_mm * 1e-3 / sigma
    facts = {"sigma_kg_m2": sigma, "rho_kg_m3": rho, "young_pa": young_gpa * 1e9, "pockets": pockets, "depth_mm": depth_mm, "area_m2": area_m2, "cell_mm2": cell * 1e6, "amsd_rib_mm": amsd_rib,
             "bracket_mm": [amsd_face, nominal_mm + tol_mm], "stated_mm": spec_mm}
    return frame, facts


def be_penetration_mm(energy_j, speed_ms, rho_p, rho_t, young_pa, gamma, phi):
    """Semi-infinite beryllium crater depth from equation (1) of NTRS 19650024237, in its units (inch, ft/s, psi, specific gravity), for a sphere of the given energy and speed."""
    mass = 2 * energy_j / speed_ms**2
    d_m = (6 * mass / (np.pi * rho_p)) ** (1 / 3)
    v_fts, e_psi = speed_ms / 0.3048, young_pa / 6894.757
    p_over_d = gamma / 4.21 * (rho_p / rho_t) ** phi * v_fts ** (2 / 3) / (e_psi / (rho_t / 1e3)) ** (1 / 3)
    return p_over_d * d_m * 1e3, d_m * 1e3


def perforation_table(facts: dict, quotes: list[dict], sph_depth_mm: float, sph_energy_j: float, sph_speed_ms: float, rho_p: float, young_pa: float, energies, multipliers) -> pd.DataFrame:
    """Crater depth and plate-thickness-to-depth ratio at each energy and each bracket thickness, from the SPH half-space depth scaled as energy to the one third and from the beryllium correlation."""
    g_half, g_two = groups(quotes, "nasa_tn_be_1965", "gamma_be")
    rows = []
    for e in energies:
        p_sph = sph_depth_mm * (e / sph_energy_j) ** (1 / 3)
        p_half, d_mm = be_penetration_mm(e, sph_speed_ms, rho_p, facts["rho_kg_m3"], young_pa, g_half, 0.5)
        p_two, _ = be_penetration_mm(e, sph_speed_ms, rho_p, facts["rho_kg_m3"], young_pa, g_two, 2 / 3)
        for t in (facts["bracket_mm"][0], facts["stated_mm"], facts["bracket_mm"][1]):
            row = {"energy_j": e, "diameter_mm": d_mm, "t_mm": t, "p_sph_mm": p_sph, "p_be65_phi_half_mm": p_half, "p_be65_phi_two_thirds_mm": p_two}
            for label, p in (("sph", p_sph), ("be65_half", p_half), ("be65_two", p_two)):
                row[f"t_over_p_{label}"] = t / p
                row[f"verdict_{label}"] = next((name for name, k in multipliers if t < k * p), "no_spall")
            rows.append(row)
    return pd.DataFrame(rows)


def threshold_energies(facts, sph_depth_mm, sph_energy_j, be65_depths_mm, multipliers, be_spall_ratio):
    """Energy at which each damage threshold reaches each bracket thickness, P(E) = P_anchor (E / E_sph)^(1/3) and t = k P, for the SPH depth and the two correlation depths at the same energy."""
    out = []
    for t in (facts["bracket_mm"][0], facts["stated_mm"], facts["bracket_mm"][1]):
        for name, k in [*multipliers, ("be65_detached_rear_spall", be_spall_ratio)]:
            row = {"t_mm": t, "threshold": name, "k": k, "energy_j_sph_scaled": sph_energy_j * (t / k / sph_depth_mm) ** 3}
            for label, p in be65_depths_mm.items():
                row[f"energy_j_{label}_scaled"] = sph_energy_j * (t / k / p) ** 3
            out.append(row)
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache-manifest", type=Path, action="append", default=[], help="prior manifest.csv whose downloads are reused when their sha256 still verifies")
    ap.add_argument("--dump-text", action="store_true", help="write each source's normalised page text for reading")
    ap.add_argument("--discover", action="store_true", help="report every pattern that fails instead of stopping at the first, and write no quote table")
    ap.add_argument("--c3-summary", type=Path, help="c3_crater_metrics.csv of the half-space C3 case whose depth anchors the energy scaling")
    ap.add_argument("--materials", type=Path, help="materials.json of the sph_materials attempt the C3 case used (projectile density, beryllium modulus)")
    args = ap.parse_args()
    out = args.out
    (out / "raw").mkdir(parents=True, exist_ok=True)
    cache = pd.concat([pd.read_csv(p) for p in args.cache_manifest], ignore_index=True) if args.cache_manifest else None
    print(f"[c3 perforation sources] out={out} refs={len(REFS)} cache manifests={[str(p) for p in args.cache_manifest]} at {ds.utc_now()}", flush=True)
    rows, quotes, missing = [], [], []
    for ref in REFS:
        kind = ref.get("kind", "pdf")
        row = {"id": ref["id"], "citation": ref["citation"], **ds.fetch_or_reuse(ref["url"], out / "raw" / f"{ref['id']}.{kind}", cache)}
        rows.append(row)
        pages = ds.document_pages(Path(row["path"]), kind)
        print(f"[c3 perforation sources] {ref['id']} pages={len(pages)} bytes={row['bytes']} sha256={row['sha256'][:12]} cache={row['cache']}", flush=True)
        if args.dump_text:
            (out / "text").mkdir(exist_ok=True)
            (out / "text" / f"{ref['id']}.txt").write_text("\n\f\n".join(f"[page {i}] " + ds.normalise(p) for i, p in enumerate(pages, start=1)))
        for key, pattern in QUOTES.get(ref["id"], []):
            try:
                fact = ds.find_fact(pages, pattern)
            except LookupError as err:
                if not args.discover:
                    raise
                missing.append(f"{ref['id']}.{key}")
                print(f"[c3 perforation sources] MISSING {ref['id']}.{key}: {err}", flush=True)
                continue
            text = ds.normalise(pages[fact["page"] - 1])
            whole = re.search(pattern, text, re.S).group(0)
            has_groups = re.compile(pattern).groups > 0
            quotes.append({"id": ref["id"], "key": key, "page": fact["page"], "quote": whole, "groups": json.dumps(fact["groups"] if has_groups else []),
                           "snippet": fact["snippet"], "url": row["url"], "sha256": row["sha256"], "retrieved_at_utc": row["retrieved_at_utc"]})
            print(f"[c3 perforation sources] {ref['id']}.{key} page {fact['page']}: {whole[:180]} groups={quotes[-1]['groups']}", flush=True)
        for page in RENDER.get(ref["id"], []):
            png = ds.render_page(Path(row["path"]), page, out / "pages" / f"{ref['id']}_p{page}.png", RENDER_DPI)
            rows.append({"id": f"{ref['id']}_p{page}_render", "citation": f"{ref['citation']}, page {page} rendered at {RENDER_DPI} dpi", "url": None, "derived_from_url": row["url"], "path": str(png),
                         "bytes": png.stat().st_size, "sha256": ds.sha256_file(png), "retrieved_at_utc": row["retrieved_at_utc"], "cache": "derived", "cached_from": row["path"]})
            print(f"[c3 perforation sources] rendered {ref['id']} page {page} to {png} sha256={rows[-1]['sha256'][:12]}", flush=True)
    pd.DataFrame(rows).to_csv(out / "manifest.csv", index=False)
    if missing:
        print(f"[c3 perforation sources] discover run: {len(missing)} patterns missing {missing}; no quote table written", flush=True)
        return
    pd.DataFrame(quotes).to_csv(out / "quotes.csv", index=False)
    print(f"[c3 perforation sources] wrote {out / 'manifest.csv'} ({len(rows)} sources) and {out / 'quotes.csv'} ({len(quotes)} quotes)", flush=True)
    frame, facts = bracket(quotes)
    frame.to_csv(out / "facesheet_bracket.csv", index=False)
    (out / "facts.json").write_text(json.dumps(facts, indent=2))
    print(f"[c3 perforation sources] facesheet bracket rows={len(frame)} facts={facts}", flush=True)
    for r in frame.itertuples():
        print(f"[c3 perforation sources] bracket {r.row}: t={r.t_mm:.4f} mm facesheet share of substrate mass={r.facesheet_mass_frac:.3f} ({r.source})", flush=True)
    if not (args.c3_summary and args.materials):
        return
    c3 = pd.read_csv(args.c3_summary).iloc[0]
    materials = json.loads(args.materials.read_text())
    rho_p, young = materials["fused_silica"]["rho0_kgm3"], facts["young_pa"]
    k_incipient, k_detached_ryan, k_perf_ryan = groups(quotes, "ryan_ble_2009", "k_single_wall")
    (k_perf,), (k_detached,) = groups(quotes, "christiansen_2003", "k_perforation"), groups(quotes, "christiansen_2003", "k_detached")
    if (k_perf, k_detached) != (k_perf_ryan, k_detached_ryan):
        raise ValueError(f"single-wall multipliers disagree: Christiansen {k_perf}, {k_detached} against Ryan {k_perf_ryan}, {k_detached_ryan}")
    multipliers = [("perforation", k_perf), ("detached_spall", k_detached), ("incipient_spall", k_incipient)]
    energies = [float(v) for v in os.environ.get("DT_C3PERF_ENERGIES_J", "3,7,20,26,340").split(",")]  # Moorhead 95% bounds and estimate, the hydrocode energy, and 26 J the upper end of the D-apmc5-443 range
    table = perforation_table(facts, quotes, float(c3.depth) * 1e3, float(c3.energy_j), float(c3.speed_kms) * 1e3, rho_p, young, energies, multipliers)
    table.to_csv(out / "perforation_estimate.csv", index=False)
    p_milli_in, ratio_milli = groups(quotes, "nasa_tn_be_1965", "table_v_target2")
    be_spall_ratio = 1000 / ratio_milli
    print(f"[c3 perforation sources] Be 1965 target 2: P = {p_milli_in / 1000:.3f} in, P/t = {ratio_milli / 1000:.3f}, so detached rear spall at t/P = {be_spall_ratio:.3f}", flush=True)
    anchor = table[np.isclose(table.energy_j, float(c3.energy_j))].iloc[0] if np.isclose(table.energy_j, float(c3.energy_j)).any() else None
    if anchor is None:
        raise ValueError(f"DT_C3PERF_ENERGIES_J must include the anchor energy {c3.energy_j:g} J")
    thresholds = threshold_energies(facts, float(c3.depth) * 1e3, float(c3.energy_j), {"be65_half": anchor.p_be65_phi_half_mm, "be65_two": anchor.p_be65_phi_two_thirds_mm},
                                    multipliers, be_spall_ratio)
    thresholds.to_csv(out / "threshold_energies.csv", index=False)
    print(f"[c3 perforation sources] anchor c3 depth={c3.depth * 1e3:.4f} mm at {c3.energy_j:g} J {c3.speed_kms:g} km/s; fused silica rho={rho_p:g}; O-30 Young={young:.4g} Pa (Materion); multipliers={multipliers}", flush=True)
    for r in table.itertuples():
        print(f"[c3 perforation sources] E={r.energy_j:g} J t={r.t_mm:.3f} mm P_sph={r.p_sph_mm:.3f} P_be65={r.p_be65_phi_half_mm:.3f}/{r.p_be65_phi_two_thirds_mm:.3f} mm "
              f"t/P={r.t_over_p_sph:.2f}/{r.t_over_p_be65_half:.2f}/{r.t_over_p_be65_two:.2f} verdict={r.verdict_sph}/{r.verdict_be65_half}/{r.verdict_be65_two}", flush=True)
    for r in thresholds.itertuples():
        print(f"[c3 perforation sources] threshold t={r.t_mm:.3f} mm {r.threshold} k={r.k:.3f}: E={r.energy_j_sph_scaled:.3f} J (SPH anchor), "
              f"{r.energy_j_be65_half_scaled:.3f}/{r.energy_j_be65_two_scaled:.3f} J (Be correlation)", flush=True)


if __name__ == "__main__":
    main()
