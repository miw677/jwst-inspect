#!/usr/bin/env python3
"""Build the demo overview stages (per craft and dual) and the camera preset catalogue from the published flight-stage asset and the physics-validation interface."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dtlib import demoscene, demotelemetry  # noqa: E402


def knob(name: str, default: str) -> str:
    """Read one environment knob with a documented default."""
    return os.environ.get(name, default)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-root", default=knob("DT_FLIGHT_STAGE_ROOT", "/data/shared/assets/digital_twin/flight_stages/versions/v6"))
    parser.add_argument("--validation-interface", default=knob("DT_PV_INTERFACE", ""), help="interface dir of a green flight_physics_validation attempt (ephemeris_roman.parquet, moon_states.parquet)")
    parser.add_argument("--out", default=knob("DT_DEMO_STAGES_OUT", ""), help="output directory; default under the scratch demo_stages root")
    parser.add_argument("--fov-deg", type=float, default=float(knob("DT_DEMO_FOV_DEG", "40")))
    parser.add_argument("--occupancy", type=float, default=float(knob("DT_DEMO_OCCUPANCY", "0.7")))
    parser.add_argument("--alpha-deg", type=float, default=float(knob("DT_DEMO_SUNWARD_ALPHA_DEG", "45")))
    args = parser.parse_args()
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out = Path(args.out) if args.out else Path(knob("DT_SCRATCH_ROOT", f"{os.environ.get('JWST_SCRATCH_ROOT') or '/data/scratch2'}/{os.environ.get('USER', 'apmc5')}/digital_twin")) / "demo_stages" / stamp
    out.mkdir(parents=True, exist_ok=True)
    stage_root = Path(args.stage_root)
    interface = Path(args.validation_interface)
    constants = demotelemetry.Constants.from_env()
    # the validation interface carries the JWST table it scored (ephemeris_jwst.parquet, launch to arc end on the demo
    # fetch); older interfaces carry only Roman and the Moon, and then the published asset's JWST table is the source
    jwst_parquet = interface / "ephemeris_jwst.parquet"
    jwst = pd.read_parquet(jwst_parquet if jwst_parquet.exists() else stage_root / "ephemeris_states.parquet")
    roman = pd.read_parquet(interface / "ephemeris_roman.parquet")
    moon = pd.read_parquet(interface / "moon_states.parquet")
    planets_parquet = interface / "planet_states.parquet"
    planets_all = pd.read_parquet(planets_parquet) if planets_parquet.exists() else None
    # heliocentric planet states on the JWST grid (the widest one the validation fetched)
    planets = planets_all[planets_all["craft"] == "JWST"].reset_index(drop=True) if planets_all is not None and len(planets_all) else None
    jwst_stage = json.loads((stage_root / "flight_state_jwst.json").read_text(encoding="utf-8"))
    window = jwst[(jwst["jd_tdb"] >= moon["jd_tdb"].min()) & (jwst["jd_tdb"] <= moon["jd_tdb"].max())].reset_index(drop=True)
    print(f"[DEMO STAGES] asset={stage_root} jwst_source={'interface' if jwst_parquet.exists() else 'asset'} jwst_rows={len(jwst)} jwst_window_rows={len(window)} roman_rows={len(roman)} moon_rows={len(moon)} planet_rows={0 if planets is None else len(planets)} out={out}", flush=True)
    spec = demoscene.OverviewSpec(timecodes_per_second=float(jwst_stage["timecodes_per_second"]))
    results = {}
    for name, crafts, title in (("overview_jwst", {"JWST": window}, "JWST flight replay context"), ("overview_roman", {"Roman": roman}, "Roman transfer context"), ("overview_dual", {"JWST": window, "Roman": roman}, "Dual observatory context on the shared grid")):
        t0 = time.time()
        result = demoscene.build_overview_stage(out / f"{name}.usda", crafts, moon, constants, spec, title=title)
        results[name] = {k: v for k, v in result.items() if k != "markers"}
        print(f"[DEMO STAGE built] {name} samples={result['samples']} jd={result['jd_first']:.2f}..{result['jd_last']:.2f} map_extent_km={result['map_extent_m'] / 1e3:,.0f} elapsed_s={time.time() - t0:.1f}", flush=True)
    # true-scale unified scenes (2026-09-16): one stage per demo with physical radii and positions, the telescopes'
    # calibrated models referenced from the flight stages, thin physical paths, and constant-pixel markers
    roman_stage = json.loads((stage_root / "flight_state_roman.json").read_text(encoding="utf-8"))
    # presentation knobs: DT_DEMO_PATH_COLORS is a JSON map of owner name to rgb (0..1); the physical constants stay in the spec
    ts_kwargs = {"timecodes_per_second": float(jwst_stage["timecodes_per_second"]), "sun_base_intensity_lux": float(jwst_stage.get("sun_base_intensity_lux", 132100.05)), "heliocentric": knob("DT_DEMO_HELIOCENTRIC", "1") == "1", "helio_path_width_base_m": float(knob("DT_DEMO_HELIO_PATH_WIDTH_BASE_M", "1.0e5")), "helio_path_width_count": int(knob("DT_DEMO_HELIO_PATH_WIDTH_COUNT", "17")), "path_width_base_m": float(knob("DT_DEMO_PATH_WIDTH_BASE_M", "2.0e3")), "path_width_count": int(knob("DT_DEMO_PATH_WIDTH_COUNT", "18")), "target_ra_deg": float(knob("DT_TARGET_RA_DEG", "270.0")), "target_dec_deg": float(knob("DT_TARGET_DEC_DEG", "66.5607206")), "roll_deg": float(knob("DT_ROLL_DEG", "0.0")), "obliquity_deg": float(knob("DT_OBLIQUITY_J2000_DEG", "23.4392794444"))}
    if knob("DT_DEMO_PATH_COLORS", ""):
        colors = dict(demoscene.TrueScaleSpec().path_colors)
        colors.update({k: tuple(float(c) for c in v) for k, v in json.loads(knob("DT_DEMO_PATH_COLORS", "")).items()})
        ts_kwargs["path_colors"] = colors
    ts_spec = demoscene.TrueScaleSpec(**ts_kwargs)
    flight_paths = {"JWST": stage_root / "flight_stage_jwst.usda", "Roman": stage_root / "flight_stage_roman.usda"}
    sidecars = {"JWST": jwst_stage, "Roman": roman_stage}
    for name, crafts, title in (("truescale_jwst", {"JWST": window}, "JWST from launch to L2, true scale"), ("truescale_roman", {"Roman": roman}, "Roman transfer to L2, true scale"), ("truescale_dual", {"JWST": window, "Roman": roman}, "JWST and Roman, true scale on the union grid")):
        t0 = time.time()
        result = demoscene.build_truescale_stage(out / f"{name}.usdc", crafts, moon, constants, ts_spec, flight_stages=flight_paths, environment_layer=Path(jwst_stage["environment_layer"]), sidecars=sidecars, title=title, planets=planets)
        results[name] = result
        print(f"[DEMO STAGE built] {name} samples={result['samples']} jd={result['jd_first']:.2f}..{result['jd_last']:.2f} l2_mean_km={result['l2_distance_mean_km']:,.0f} crafts={ {k: (v['first_code'], v['last_code'], round(v['earth_distance_first_km'])) for k, v in result['crafts'].items()} } planets={list((result.get('heliocentric') or {}).get('planets', {}))} elapsed_s={time.time() - t0:.1f}", flush=True)
    presets = demoscene.write_camera_presets(out / "camera_presets.json", fov_deg=args.fov_deg, occupancy=args.occupancy, alpha_deg=args.alpha_deg)
    # the director runs inside Kit's python, which has no pandas: every table it reads is a csv, and each craft's
    # state table carries the unit directions the overlays draw (sun, earth, velocity) in the ecliptic frame
    for craft, states in (("jwst", jwst), ("roman", roman)):
        table = pd.read_parquet(interface / f"telemetry_{craft}.parquet")
        table.to_csv(out / f"telemetry_{craft}.csv", index=False)
        sc = states[[f"sc_sun_{a}_m" for a in "xyz"]].to_numpy()
        earth = states[[f"sc_earth_{a}_m" for a in "xyz"]].to_numpy()
        vel = states[[f"sc_sun_v{a}_m_s" for a in "xyz"]].to_numpy()
        def unit_rows(v):
            return v / (pd.Series((v**2).sum(axis=1) ** 0.5).to_numpy()[:, None])
        sun_dir, earth_dir, vel_dir = unit_rows(-sc), unit_rows(-earth), unit_rows(vel)
        frame = pd.DataFrame({"jd_tdb": states["jd_tdb"], "datetime_tdb": states["datetime_tdb"], "sc_sun_x_km": sc[:, 0] / 1e3, "sc_sun_y_km": sc[:, 1] / 1e3, "sc_sun_z_km": sc[:, 2] / 1e3, "v_sun_x_km_s": vel[:, 0] / 1e3, "v_sun_y_km_s": vel[:, 1] / 1e3, "v_sun_z_km_s": vel[:, 2] / 1e3, "sun_dir_x": sun_dir[:, 0], "sun_dir_y": sun_dir[:, 1], "sun_dir_z": sun_dir[:, 2], "earth_dir_x": earth_dir[:, 0], "earth_dir_y": earth_dir[:, 1], "earth_dir_z": earth_dir[:, 2], "vel_dir_x": vel_dir[:, 0], "vel_dir_y": vel_dir[:, 1], "vel_dir_z": vel_dir[:, 2]})
        frame.to_csv(out / f"states_{craft}.csv", index=False)
    # the forward-dynamics branch in the director integrates against these bodies: Earth (with velocity, so the rotating
    # frame can be rebuilt), the Moon, and every planet the validation fetched, all Sun-centred J2000 ecliptic metres
    bodies = pd.DataFrame({"jd_tdb": window["jd_tdb"].to_numpy()})
    for axis in "xyz":
        bodies[f"earth_{axis}_m"] = window[f"earth_sun_{axis}_m"].to_numpy()
        bodies[f"earth_v{axis}_m_s"] = window[f"earth_sun_v{axis}_m_s"].to_numpy()
    moon_on_grid = demotelemetry.align_on_grid(window[["jd_tdb"]], moon)
    for axis in "xyz":
        bodies[f"moon_{axis}_m"] = bodies[f"earth_{axis}_m"].to_numpy() + moon_on_grid[f"moon_earth_{axis}_m"].to_numpy()
    if planets is not None:
        for body_id, table in planets.groupby("body"):
            table = table.set_index(np.round(table["jd_tdb"].to_numpy(), 8)).reindex(np.round(bodies["jd_tdb"].to_numpy(), 8))
            for axis in "xyz":
                bodies[f"planet_{body_id}_{axis}_m"] = table[f"{axis}_m"].to_numpy()
    bodies.to_csv(out / "bodies_heliocentric.csv", index=False)
    print(f"[DEMO DATA] bodies_heliocentric.csv rows={len(bodies)} columns={len(bodies.columns)} (Earth with velocity, Moon, {0 if planets is None else planets['body'].nunique()} planets)", flush=True)
    pd.read_parquet(interface / "dual_geometry.parquet").to_csv(out / "dual_geometry.csv", index=False)
    (out / "maneuver_events.csv").write_bytes((interface / "maneuver_events.csv").read_bytes())
    for name in ("flight_state_jwst.json", "flight_state_roman.json"):
        (out / name).write_bytes((stage_root / name).read_bytes())
    acceptance = json.loads((interface / "acceptance.json").read_text(encoding="utf-8"))
    (out / "validation.json").write_text(json.dumps({"run_id": acceptance.get("run_id"), "green": acceptance.get("green"), "counts": acceptance.get("counts"), "interface": str(interface)}, indent=1))
    current = Path(knob("DT_DEMO_DATA_CURRENT", "/data/scratch/ov-pool/demo_data"))
    current.mkdir(parents=True, exist_ok=True)
    for path in sorted(out.glob("*")):
        (current / path.name).write_bytes(path.read_bytes())
    (current / "current.json").write_text(json.dumps({"source": str(out), "built_utc": stamp}, indent=1))
    print(f"[DEMO DATA] mirrored {len(list(out.glob('*')))} files to {current} (the director's data dir)", flush=True)
    manifest = {"schema": "digital-twin-demo-stages-v1", "built_utc": stamp, "stage_root": str(stage_root), "validation_interface": str(interface), "constants": constants.__dict__, "spec": {k: (v if not isinstance(v, dict) else v) for k, v in spec.__dict__.items()}, "stages": results, "presets": len(presets["close"]), "files": {}}
    for path in sorted(out.glob("*")):
        if path.name == "demo_stages.json":
            continue
        manifest["files"][path.name] = {"bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (out / "demo_stages.json").write_text(json.dumps(manifest, indent=1, default=str))
    print(f"[DEMO STAGES done] files={len(manifest['files'])} manifest={out / 'demo_stages.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
