#!/usr/bin/env python
"""Measure one finished or partial sph_c3_perforation_v1 plate case: whether the facesheet is perforated, the through-hole and rear-face damage, and the debris leaving the rear face toward the pocket floor and the whiffletree, with a cross-section figure and its sidecar."""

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

from dtlib import sph_crater as sc  # noqa: E402
from dtlib import sph_film as sf  # noqa: E402

CONVERTER = PACKAGE / "tools/miluph_h5_to_npz.py"
REAR_BAND_DX = float(os.environ.get("DT_PLATE_REAR_BAND_DX", "2.0"))  # material more than this many fine spacings below the rear face counts as having left it
VOXEL_FRAC = float(os.environ.get("DT_PLATE_VOXEL_FRAC", "1.0"))  # hole voxel edge over the fine spacing, as in sph_perforation_v1
HOLE_BAND_T = float(os.environ.get("DT_PLATE_HOLE_BAND_T", "0.5"))  # plate material within this many thicknesses of the mid-plane counts as the sheet; 0.5 is the original slab
QUANTILES = [float(q) for q in os.environ.get("DT_PLATE_DEBRIS_QUANTILES", "0.5,0.9").split(",")]  # mass quantiles of debris speed and cone angle
SECTION_HALF_DX = float(os.environ.get("DT_PLATE_SECTION_HALF_DX", "0.6"))  # cross-section slab half-width in fine spacings
SECTION_DPI = int(os.environ.get("DT_PLATE_SECTION_DPI", "150"))


def wq(values, weights, q):
    """Mass-weighted quantile."""
    order = np.argsort(values)
    cum = np.cumsum(weights[order]) / weights.sum()
    return float(values[order][min(np.searchsorted(cum, q), len(order) - 1)])


def pocket_inradius(cell_m2):
    """Inscribed radius of a triangular, square and hexagonal cell of the mean pocket area; the pocket shape is not sourced."""
    tri = np.sqrt(4 * cell_m2 / np.sqrt(3))
    hexagon = np.sqrt(2 * cell_m2 / (3 * np.sqrt(3)))
    return {"triangle": tri / (2 * np.sqrt(3)), "square": np.sqrt(cell_m2) / 2, "hexagon": hexagon * np.sqrt(3) / 2}


def dump_metrics(d, s, t, proj_id, gaps, cp):
    """Perforation flag, through-hole, rear bulge and debris cloud of one dump."""
    x, v, m, mat = d["x"], d["v"], d["m"], d["material_type"]
    rear, band = -t, REAR_BAND_DX * s["dx"]
    target = mat != proj_id
    below = x[:, 2] < rear - band
    debris = below & (v[:, 2] < 0)
    knobs = {"voxel_frac": VOXEL_FRAC, "band_t": HOLE_BAND_T}
    hole, _ = sf.hole_diameter(x, target, s["dx"], t, s["r_fine"], knobs, xp=cp)
    row = {"time_s": float(np.ravel(d["time"])[0]), "through_hole_m": hole, "perforated": bool(hole > 0), "below_rear_mass_kg": float(m[below].sum()),
           "projectile_below_rear": bool((below & ~target).any()), "debris_mass_kg": float(m[debris].sum()), "debris_target_mass_kg": float(m[debris & target].sum()),
           "debris_projectile_mass_kg": float(m[debris & ~target].sum()), "rear_lowest_target_m": float(x[target, 2].min() - rear)}
    if debris.any():
        vs, xs, ms = v[debris], x[debris], m[debris]
        speed = np.linalg.norm(vs, axis=1)
        angle = np.degrees(np.arccos(np.clip(-vs[:, 2] / speed, -1.0, 1.0)))
        row["debris_ke_j"] = float(0.5 * (ms * speed**2).sum())
        row["debris_speed_max_ms"] = float(speed.max())
        for q in QUANTILES:
            row[f"debris_speed_p{int(q * 100)}_ms"], row[f"debris_angle_p{int(q * 100)}_deg"] = wq(speed, ms, q), wq(angle, ms, q)
        for name, gap in gaps.items():
            # straight flight from the current position to the plane one gap below the rear face
            tof = (xs[:, 2] - (rear - gap)) / -vs[:, 2]
            r = np.hypot(xs[:, 0] + vs[:, 0] * tof, xs[:, 1] + vs[:, 1] * tof)
            row[f"footprint_r90_{name}_m"] = wq(r, ms, 0.9)
            row[f"footprint_areal_{name}_kg_m2"] = 0.9 * float(ms.sum()) / (np.pi * row[f"footprint_r90_{name}_m"] ** 2)
    return row


def section_figure(d, s, t, proj_id, out_png):
    """Cross-section of the last dump in a thin y slab, coloured by speed, with the original plate outline; returns the sidecar dictionary."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x, v, mat = d["x"], d["v"], d["material_type"]
    slab = np.abs(x[:, 1]) < SECTION_HALF_DX * s["dx"]
    speed = np.linalg.norm(v[slab], axis=1)
    fig, ax = plt.subplots(figsize=(9, 6))
    for mid, marker, label in ((0, ".", "beryllium"), (proj_id, "x", "projectile")):
        sel = mat[slab] == mid
        sca = ax.scatter(x[slab][sel, 0] * 1e3, x[slab][sel, 2] * 1e3, c=speed[sel], s=1.0, marker=marker, cmap="viridis", vmin=0, vmax=float(np.percentile(speed, 99.5)), label=label)
    ax.axhline(0, color="0.5", lw=0.6)
    ax.axhline(-t * 1e3, color="0.5", lw=0.6)
    ax.set_aspect("equal")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("z (mm)")
    t_ns = float(np.ravel(d["time"])[0]) * 1e9
    ax.set_title(f"{s['name']} facesheet {t * 1e3:.3f} mm at {t_ns:.0f} ns, |y| < {SECTION_HALF_DX:g} dx")
    fig.colorbar(sca, ax=ax, label="speed (m/s)")
    ax.legend(loc="upper right", markerscale=8)
    fig.savefig(out_png, dpi=SECTION_DPI, bbox_inches="tight")
    plt.close(fig)
    return {"figure": out_png.name, "time_s": t_ns * 1e-9, "plate_thickness_m": t, "slab_half_width_m": SECTION_HALF_DX * s["dx"], "particles_in_slab": int(slab.sum()),
            "speed_colour_max_ms": float(np.percentile(speed, 99.5)), "dpi": SECTION_DPI}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--bracket-attempt", required=True, help="c3 perforation sources directory (facts.json: substrate depth and pocket cell area)")
    parser.add_argument("--out", help="metrics JSON, default <run-dir>/plate_metrics.json")
    args = parser.parse_args()
    import cupy as cp
    started = time.perf_counter()
    rdir = Path(args.run_dir)
    case = json.loads((rdir / "case_inputs.json").read_text())
    s, names, plate = case["scenario"], case["names"], case["plate"]
    t, proj_id = plate["plate_thickness"], len(names) - 1
    facts = json.loads((Path(args.bracket_attempt) / "facts.json").read_text())
    gaps = {"substrate_back": facts["depth_mm"] * 1e-3 - t}
    inradius = pocket_inradius(facts["cell_mm2"] * 1e-6)
    dumps = sorted(p for p in rdir.glob("impact.0*.h5") if sc.h5_complete(p))
    print(f"[plate measure] {rdir.name} t={t * 1e3:.4f} mm dx={s['dx']:.4e} r_fine={s['r_fine']:.4e} dumps={len(dumps)} gaps={gaps} pocket inradius by shape={inradius} job={os.environ.get('SLURM_JOB_ID')}", flush=True)
    rows = []
    for dump in dumps:
        d = sc.read_h5(dump, CONVERTER, fields=("x", "v", "m", "material_type", "time"))
        rows.append({"dump": dump.name, **dump_metrics(d, s, t, proj_id, gaps, cp)})
        r = rows[-1]
        print(f"[plate measure] {dump.name} t={r['time_s'] * 1e9:.1f} ns hole={r['through_hole_m'] * 1e3:.4f} mm below_rear={r['below_rear_mass_kg']:.3e} kg debris={r['debris_mass_kg']:.3e} kg "
              f"(projectile {r['debris_projectile_mass_kg']:.3e}) speed_p50={r.get('debris_speed_p50_ms', float('nan')):.0f} m/s angle_p90={r.get('debris_angle_p90_deg', float('nan')):.1f} deg "
              f"r90@{gaps['substrate_back'] * 1e3:.1f}mm={r.get('footprint_r90_substrate_back_m', float('nan')) * 1e3:.2f} mm", flush=True)
    series = pd.DataFrame(rows)
    series.to_csv(rdir / "plate_series.csv", index=False)
    if rows[0]["perforated"]:
        raise RuntimeError(f"{rdir.name}: the hole measure reports a through-hole in the initial state; the voxel or band knobs do not resolve this plate")
    last = rows[-1]
    sidecar = section_figure(d, s, t, proj_id, rdir / "plate_section.png")
    (rdir / "plate_section.sidecar.json").write_text(json.dumps({**sidecar, "run": rdir.name, "facesheet_row": plate["facesheet_row"], "job": os.environ.get("SLURM_JOB_ID")}, indent=2))
    out = {"run": rdir.name, "facesheet_row": plate["facesheet_row"], "plate_thickness_m": t, "particles": int(len(d["x"])), "dumps_measured": len(dumps), "t_end_s": s["t_end"],
           "time_reached_s": last["time_s"], "perforated": last["perforated"], "first_perforated_dump": next((r["dump"] for r in rows if r["perforated"]), None),
           "pocket_inradius_m": inradius, "gaps_m": gaps, "last": last, "elapsed_measure_s": time.perf_counter() - started}
    # a run stopped at the probe bound has no heartbeats.csv; its solver log and segment record still give the steps and the wall
    segments = json.loads((rdir / "segments.json").read_text())
    wall = steps = 0.0
    for seg in segments:
        acc, rej = sc.last_steps(rdir / seg["output"])
        begun = pd.Timestamp(seg["started_utc"]).timestamp()
        wall += (os.path.getmtime(rdir / seg["output"]) - begun)
        steps += (acc or 0) + (rej or 0)
    out.update(solver_wall_s=wall, solver_steps=steps, wall_per_step_s=wall / max(1.0, steps), segments=len(segments))
    Path(args.out or rdir / "plate_metrics.json").write_text(json.dumps(out, indent=2, default=float))
    print(f"[plate measure] done {rdir.name} perforated={out['perforated']} first={out['first_perforated_dump']} hole={last['through_hole_m'] * 1e3:.4f} mm debris={last['debris_mass_kg']:.3e} kg "
          f"ke={last.get('debris_ke_j', 0.0):.4g} J elapsed={out['elapsed_measure_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
