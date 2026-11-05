#!/usr/bin/env python
"""Compare the Heliospace damage diameter like with like (D-apmc5-413): read what the pinned source copy states about the test, measure every candidate damage feature (pit, ejected spall, fully damaged surface, lateral D = 1 reach, damage-level surface diameters) from the saved dumps of finished fracture crater runs without rerunning SPH, and write the ratios of each to the profile's damage diameter."""

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "src"))

from dtlib import damage_profile as dp  # noqa: E402
from dtlib import damage_sources as ds  # noqa: E402
from dtlib import sph_crater as sc  # noqa: E402

CONVERTER = PACKAGE / "tools/miluph_h5_to_npz.py"
SURFACE_DEPTH = float(os.environ.get("DT_CRATER_SURFACE_DEPTH_SPACINGS", "1.0"))  # substrate particles within this many local spacings of the original surface count as the surface
SURFACE_PCT = float(os.environ.get("DT_CRATER_DAMAGE_PERCENTILE", "95"))  # a diameter encloses this percentile of the selected surface particles
EJECTA_FRAC = float(os.environ.get("DT_SPH_EJECTA_SPEED_FRAC", "0.02"))  # a particle rising faster than this fraction of the impact speed is leaving the surface
PIT_DISP = float(os.environ.get("DT_HELIO_PIT_DISPLACEMENT_SPACINGS", "1.0"))  # a substrate particle moved farther than this many local spacings belongs to the pit
LEVELS = [float(v) for v in os.environ.get("DT_HELIO_DAMAGE_LEVELS", "0,0.5,0.9,1.0").split(",")]  # unsourced damage-level sweep; level 0 selects D > 0, others D >= level
TERM = os.environ.get("DT_HELIO_SOURCE_TERM", "Heliospace")  # every sentence of the source naming this term is recorded
CONTEXT = int(os.environ.get("DT_HELIO_QUOTE_CONTEXT", "160"))  # characters of source text kept on each side of a matched fact
# the dump field lists are those tools/measure_fracture_case.py cached, so every read is a cache hit beside the dump
FIELDS0 = ("x", "material_type", "sml")
FIELDS = ("x", "v", "material_type", "time", "DIM_root_of_damage_tensile", "number_of_activated_flaws")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def source_record(catalog, source_id, raw_root, extra):
    """Every catalog fact and extra pattern matched in the pinned copy, and every sentence naming the term, with page and digest."""
    entry = next(s for s in yaml.safe_load(Path(catalog).read_text())["sources"] if s["id"] == source_id)
    manifest = pd.read_csv(Path(raw_root) / "manifest.csv")
    row = manifest[manifest.iloc[:, 1].astype(str).str.endswith(f"/{source_id}.pdf")].iloc[-1]
    pdf = Path(raw_root) / row.iloc[1]
    digest = sha256_file(pdf)
    if digest != row.iloc[3]:
        raise SystemExit(f"[helio source] {pdf} sha256 {digest} does not match the raw manifest {row.iloc[3]}")
    print(f"[helio source] {source_id} {pdf} sha256={digest[:12]} bytes={row.iloc[2]} url={row.iloc[4]} retrieved={row.iloc[5]} (manifest match)", flush=True)
    pages = ds.pdf_pages(pdf)
    facts = []
    for fid, pattern in [(f["id"], f["pattern"]) for f in entry["facts"]] + [tuple(e.split("=", 1)) for e in extra]:
        hit = ds.find_fact(pages, pattern, entry.get("ocr_fixes"), CONTEXT)
        facts.append({"id": fid, "pattern": pattern, **hit})
        print(f"[helio source] fact {fid} page {hit['page']} groups={hit['groups']}", flush=True)
    sentences = []
    for number, page in enumerate(pages, start=1):
        for sent in re.split(r"(?<=[.!?])\s+", ds.normalise(page)):
            if TERM.lower() in sent.lower():
                sentences.append({"page": number, "sentence": sent})
    print(f"[helio source] {len(sentences)} sentences name {TERM} across {len(pages)} pages", flush=True)
    return {"id": source_id, "title": entry["title"], "citation": entry["citation"], "url": row.iloc[4], "retrieved_utc": row.iloc[5], "path": str(pdf), "sha256": digest,
            "bytes": int(row.iloc[2]), "pages": len(pages), "facts": facts, "term": TERM, "term_sentences": sentences}


def diam(cp, r0, mask):
    """Percentile and farthest diameter of the masked original radii, and their count."""
    n = int(mask.sum())
    if n < 3:
        return 0.0, 0.0, n
    r = r0[mask]
    return float(2 * cp.percentile(r, SURFACE_PCT)), float(2 * r.max()), n


def measure_run(cp, rdir, ref_m):
    """Per dump, every candidate feature of one run; the last dump is the run's value."""
    case = json.loads((rdir / "case_inputs.json").read_text())
    s, w = case["scenario"], case["weibull"]
    dumps = sorted(rdir.glob("impact.0*.h5"))
    c_long = 2 * s["radius"] / s["t_return"]
    energy = 0.5 * s["mass"] * s["speed"] ** 2
    d0 = sc.read_h5(dumps[0], CONVERTER, fields=FIELDS0)
    x0 = cp.asarray(d0["x"])
    sub = cp.asarray(d0["material_type"] == 0)
    spacing = cp.asarray(d0["sml"]) / s["sml_factor"]
    r0, depth0 = cp.hypot(x0[:, 0], x0[:, 1]), -x0[:, 2]
    surface = sub & (x0[:, 2] > -SURFACE_DEPTH * spacing)
    # one case name can recur across attempts, so a run is keyed by its attempt suffix and case directory
    key = f"{rdir.parents[2].name.rsplit('__', 1)[-1]}/{rdir.name}"
    print(f"[helio measure] {key} dumps={len(dumps)} particles={x0.shape[0]} E={energy:.3f} J v={s['speed']:.1f} m/s {s['projectile']} V_eff={w['veff_m3']:.2e} "
          f"device={os.environ.get('CUDA_VISIBLE_DEVICES')} job={os.environ.get('SLURM_JOB_ID')}", flush=True)
    rows = []
    for dump in dumps[1:]:
        d = sc.read_h5(dump, CONVERTER, fields=FIELDS)
        x, v = cp.asarray(d["x"]), cp.asarray(d["v"])
        dmg = cp.asarray(d["DIM_root_of_damage_tensile"]) ** 3
        t = float(np.ravel(d["time"])[0])
        moved = sub & (cp.linalg.norm(x - x0, axis=1) > PIT_DISP * spacing)
        rising = sub & (v[:, 2] > EJECTA_FRAC * s["speed"])
        row = {"run": key, "dump": dump.name, "time_s": t, "front_radius_m": c_long * max(t - s["t_contact"], 0.0)}
        for name, mask in (("pit", surface & moved), ("ejected", surface & rising), ("spall", surface & rising & (dmg >= 1.0))):
            row[f"{name}_surface_diameter_m"], row[f"{name}_surface_max_diameter_m"], row[f"{name}_surface_count"] = diam(cp, r0, mask)
        for name, mask in (("pit", moved), ("ejected", rising)):
            row[f"{name}_depth_max_m"] = float(depth0[mask].max()) if bool(mask.any()) else 0.0
        for lv in LEVELS:
            sel = sub & ((dmg > 0) if lv == 0 else (dmg >= lv))
            tag = f"d{lv:g}"
            row[f"{tag}_surface_diameter_m"], row[f"{tag}_surface_max_diameter_m"], row[f"{tag}_surface_count"] = diam(cp, r0, surface & sel)
            row[f"{tag}_lateral_diameter_m"], row[f"{tag}_lateral_max_diameter_m"], row[f"{tag}_count"] = diam(cp, r0, sel)
            row[f"{tag}_depth_max_m"] = float(depth0[sel].max()) if bool(sel.any()) else 0.0
        rows.append(row)
        print(f"[helio measure] {key} {dump.name} t={t * 1e6:.3f} us front={row['front_radius_m'] * 1e3:.2f} mm pit={row['pit_surface_diameter_m'] * 1e3:.3f} "
              f"ejected={row['ejected_surface_diameter_m'] * 1e3:.3f} D=1 surf={row['d1_surface_diameter_m'] * 1e3:.3f} lateral={row['d1_lateral_diameter_m'] * 1e3:.3f} "
              f"D>0 surf={row['d0_surface_diameter_m'] * 1e3:.3f} mm", flush=True)
    info = {"run": key, "case": s["name"], "veff_m3": w["veff_m3"], "veff_point": w.get("veff_point"), "flaws_per_particle": w.get("flaws_per_particle"), "energy_j": energy,
            "speed_m_s": s["speed"], "projectile": s["projectile"], "projectile_diameter_m": s["diameter"], "target_material": case["names"][0], "domain_radius_m": s["radius"],
            "t_end_s": s["t_end"], "t_return_s": s["t_return"], "reference_diameter_m": ref_m}
    return info, rows


FEATURES = (  # candidate meaning of the source's damage diameter, and the dump observable that matches it
    ("crater pit", "pit_surface_diameter_m"), ("crater pit, farthest", "pit_surface_max_diameter_m"),
    ("ejected surface (material loss)", "ejected_surface_diameter_m"), ("ejected surface, farthest", "ejected_surface_max_diameter_m"),
    ("spall (D = 1 and ejected)", "spall_surface_diameter_m"),
    ("fully damaged surface D = 1", "d1_surface_diameter_m"), ("fully damaged surface D = 1, farthest", "d1_surface_max_diameter_m"),
    ("lateral D = 1 reach at any depth (conchoidal zone if it surfaces)", "d1_lateral_diameter_m"), ("lateral D = 1 reach, farthest", "d1_lateral_max_diameter_m"),
    ("cracked surface D >= 0.9", "d0.9_surface_diameter_m"), ("cracked surface D >= 0.5", "d0.5_surface_diameter_m"),
    ("any damage surface D > 0 (radial cracks, visible damage)", "d0_surface_diameter_m"), ("any damage surface D > 0, farthest", "d0_surface_max_diameter_m"),
    ("lateral D > 0 reach at any depth", "d0_lateral_max_diameter_m"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dirs", nargs="+", required=True)
    parser.add_argument("--primary", required=True, help="run key (attempt suffix/case directory) the headline ratios are read from")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--catalog", default=str(PACKAGE / "config/damage/sources_v9.yaml"))
    parser.add_argument("--source-id", default="stray_light_2025")
    parser.add_argument("--raw-root", default="/data/shared/raw", help="raw tree whose manifest.csv pins the source copy")
    parser.add_argument("--extra-pattern", action="append", default=[], help="id=regex matched in the pinned copy beside the catalog facts")
    args = parser.parse_args()
    import cupy as cp
    started = time.perf_counter()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    src = source_record(args.catalog, args.source_id, args.raw_root, args.extra_pattern)
    infos, rows = [], []
    for rd in map(Path, args.run_dirs):
        case = json.loads((rd / "case_inputs.json").read_text())
        ref_m = case["flight"][next(k for k in case["flight"] if k.endswith("_damage_mm"))] * dp.SI["mm"]
        info, r = measure_run(cp, rd, ref_m)
        infos.append(info)
        rows += r
    growth = pd.DataFrame(rows)
    last = growth.groupby("run").tail(1).set_index("run")
    runs = pd.DataFrame(infos).set_index("run")
    table = []
    for label, col in FEATURES:
        vals = last[col]
        ref = runs["reference_diameter_m"]
        table.append({"feature": label, "observable": col, "primary_m": float(vals[args.primary]), "bracket_min_m": float(vals.min()), "bracket_max_m": float(vals.max()),
                      "reference_m": float(ref[args.primary]), "ratio_primary": float(vals[args.primary] / ref[args.primary]),
                      "ratio_min": float((vals / ref).min()), "ratio_max": float((vals / ref).max())})
    comp = pd.DataFrame(table)
    tail = growth.groupby("run").tail(3).groupby("run")
    trend = pd.DataFrame({c: tail[c].apply(lambda s: float(s.iloc[-1] - s.iloc[0])) for c in ("d1_surface_diameter_m", "d0_surface_diameter_m", "d1_lateral_max_diameter_m", "pit_surface_diameter_m")})
    trend["window_s"] = tail["time_s"].apply(lambda s: float(s.iloc[-1] - s.iloc[0]))
    for name, df in (("growth.csv", growth), ("comparison.csv", comp), ("runs.csv", runs.reset_index()), ("end_trend.csv", trend.reset_index())):
        tmp = out / f"{name}.part"
        df.to_csv(tmp, index=False)
        tmp.replace(out / name)
    record = {"decision": "D-apmc5-413", "source": src, "primary": args.primary, "runs": runs.reset_index().to_dict("records"), "comparison": table,
              "knobs": {"surface_depth_spacings": SURFACE_DEPTH, "surface_percentile": SURFACE_PCT, "ejecta_speed_frac": EJECTA_FRAC, "pit_displacement_spacings": PIT_DISP,
                        "damage_levels": LEVELS, "damage_levels_basis": "unsourced sweep"},
              "job": os.environ.get("SLURM_JOB_ID"), "device": os.environ.get("CUDA_VISIBLE_DEVICES"), "elapsed_s": round(time.perf_counter() - started, 1)}
    tmp = out / "heliospace_compare.json.part"
    tmp.write_text(json.dumps(record, indent=2, default=float))
    tmp.replace(out / "heliospace_compare.json")
    for t in table:
        print(f"[helio compare] {t['feature']}: {t['primary_m'] * 1e3:.3f} mm (bracket {t['bracket_min_m'] * 1e3:.3f} to {t['bracket_max_m'] * 1e3:.3f}) "
              f"ratio {t['ratio_primary']:.3f} ({t['ratio_min']:.3f} to {t['ratio_max']:.3f}) against {t['reference_m'] * 1e3:.2f} mm", flush=True)
    print(f"[helio compare done] runs={len(infos)} dumps={len(growth)} out={out} elapsed={record['elapsed_s']} s", flush=True)


if __name__ == "__main__":
    main()
