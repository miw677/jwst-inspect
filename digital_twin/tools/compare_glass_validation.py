#!/usr/bin/env python
"""Compare finished glass-validation fracture runs with the public shots they reproduce (D-apmc5-435): measure every candidate feature from the saved dumps with the Heliospace comparison's measurement, and write the ratio of each to the shot's printed damage diameter, total damage depth and pit depth."""

import argparse
import importlib.util
import json
import os
import time
from pathlib import Path

import pandas as pd

PACKAGE = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("compare_heliospace_features", PACKAGE / "tools/compare_heliospace_features.py")
helio = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(helio)

# what the source measured, and the dump observables that are candidates for it; the diameter typically corresponds to the internal (lateral) fracture dimension per the source
TARGETS = {
    "figure_diameter_m": ["d0_lateral_max_diameter_m", "d0_lateral_diameter_m", "d0.5_lateral_diameter_m", "d1_lateral_diameter_m", "d0_surface_diameter_m", "d0.5_surface_diameter_m",
                          "d1_surface_diameter_m", "pit_surface_diameter_m", "spall_surface_diameter_m", "ejected_surface_diameter_m"],
    "table_diameter_m": ["d0_lateral_max_diameter_m", "d0_lateral_diameter_m", "d0.5_lateral_diameter_m", "d0_surface_diameter_m"],
    "damage_depth_m": ["d0_depth_max_m", "d0.5_depth_max_m", "d0.9_depth_max_m", "d1_depth_max_m", "pit_depth_max_m", "ejected_depth_max_m"],
    "pit_depth_m": ["pit_depth_max_m", "ejected_depth_max_m", "d1_depth_max_m"],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dirs", nargs="+", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    import cupy as cp
    started = time.perf_counter()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    infos, rows, table = [], [], []
    for rd in map(Path, args.run_dirs):
        shot = json.loads((rd / "case_inputs.json").read_text())["shot"]
        info, r = helio.measure_run(cp, rd, shot["figure_diameter_m"])
        info.update({f"shot_{k}": v for k, v in shot.items()})
        infos.append(info)
        rows += r
        last = r[-1]
        for ref, cols in TARGETS.items():
            if ref == "pit_depth_m" and shot["pit_depth_m"] > shot["damage_depth_m"]:
                print(f"[glass compare] {info['run']} pit depth {shot['pit_depth_m'] * 1e3:.2f} mm exceeds the damage depth {shot['damage_depth_m'] * 1e3:.2f} mm in Table I; not compared", flush=True)
                continue
            for col in cols:
                table.append({"run": info["run"], "case": shot["case"], "veff_m3": info["veff_m3"], "veff_point": info["veff_point"], "reference": ref, "reference_m": shot[ref],
                              "observable": col, "model_m": last[col], "ratio": last[col] / shot[ref], "time_s": last["time_s"]})
                print(f"[glass compare] {info['run']} HITF {shot['case']} V_eff={info['veff_m3']:.2e} {col}={last[col] * 1e3:.3f} mm against {ref}={shot[ref] * 1e3:.2f} mm "
                      f"ratio={last[col] / shot[ref]:.3f}", flush=True)
    growth, comp, runs = pd.DataFrame(rows), pd.DataFrame(table), pd.DataFrame(infos)
    tail = growth.groupby("run").tail(3).groupby("run")
    trend = pd.DataFrame({c: tail[c].apply(lambda s: float(s.iloc[-1] - s.iloc[0])) for c in ("d0_lateral_max_diameter_m", "d0_surface_diameter_m", "d1_surface_diameter_m", "d0_depth_max_m")})
    trend["window_s"] = tail["time_s"].apply(lambda s: float(s.iloc[-1] - s.iloc[0]))
    for name, df in (("growth.csv", growth), ("comparison.csv", comp), ("runs.csv", runs), ("end_trend.csv", trend.reset_index())):
        tmp = out / f"{name}.part"
        df.to_csv(tmp, index=False)
        tmp.replace(out / name)
    record = {"decision": "D-apmc5-435", "runs": runs.to_dict("records"), "comparison": table,
              "knobs": {"surface_depth_spacings": helio.SURFACE_DEPTH, "surface_percentile": helio.SURFACE_PCT, "ejecta_speed_frac": helio.EJECTA_FRAC,
                        "pit_displacement_spacings": helio.PIT_DISP, "damage_levels": helio.LEVELS, "damage_levels_basis": "unsourced sweep"},
              "job": os.environ.get("SLURM_JOB_ID"), "device": os.environ.get("CUDA_VISIBLE_DEVICES"), "elapsed_s": round(time.perf_counter() - started, 1)}
    tmp = out / "glass_compare.json.part"
    tmp.write_text(json.dumps(record, indent=2, default=float))
    tmp.replace(out / "glass_compare.json")
    print(f"[glass compare done] runs={len(infos)} dumps={len(growth)} rows={len(table)} out={out} elapsed={record['elapsed_s']} s", flush=True)


if __name__ == "__main__":
    main()
