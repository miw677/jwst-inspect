#!/usr/bin/env python3
"""Bounded stage probe of the free-jet DSMC deck: the full base-grid fill, then every refinement stage, the final settle and the sample window capped at a few hundred steps, so each grid level's seconds per step, cell count and device memory are measured and the full case is re-estimated stage by stage."""
from __future__ import annotations

import ast
import json
import os
import subprocess
import threading
import time
from pathlib import Path

import pandas as pd
import yaml

from dtlib import damage_sources as ds
from dtlib import leak_plume as lp


def child_vram(sample_s, stop, rows):
    """Poll the device memory of this process's child SPARTA processes until stopped."""
    me = str(os.getpid())
    while not stop.is_set():
        kids = set(subprocess.run(["pgrep", "-P", me], capture_output=True, text=True).stdout.split())
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip().splitlines()
        mine = sum(float(a.split(",")[1]) for a in apps if a.split(",")[0].strip() in kids)
        rows.append({"t": time.time(), "vram_mib": mine, "apps": len(apps)})
        stop.wait(sample_s)


def probe_case(case, cap, timed_fill, fill_cap, deep_cap, deep_level):
    """Deck text of a case with the fill capped and split into a timed window and its remainder, and every later stage capped, stages at or below the deep level to a longer window."""
    s = dict(case["steps"])
    ev = case["sample_every"]
    fill = min(s["settle_coarse"], fill_cap)
    deep = deep_cap if case["levels"] >= deep_level else cap
    probe = {**case, "steps": {"settle_coarse": fill, "adapt": [min(n, deep_cap if k >= deep_level else cap) for k, n in enumerate(s["adapt"])],
                               "settle": min(s["settle"], deep), "sample": max(ev, min(s["sample"], deep) // ev * ev)}}
    lines = lp.deck_text(probe).splitlines()
    i = lines.index(f"run {fill}")
    head = min(timed_fill, fill)
    lines[i:i + 1] = [f"run {head}"] + ([f"run {fill - head}"] if fill > head else [])
    labels = ["fill_timed"] + (["fill_rest"] if fill > head else []) + [f"adapt_{k}" for k in range(1, len(s["adapt"]) + 1)] + ["settle", "sample"]
    return probe, "\n".join(lines) + "\n", labels


def calibrate(out, reference_path, calibration_m):
    """Rescale every probe estimate to the device conditions of a measured full run, by the per-level ratio of the calibration diameter's probe rate to its full-run rate in the same probe job."""
    rates, est, ref = pd.read_csv(out / "probe_stage_rates.csv"), pd.read_csv(out / "probe_estimate.csv"), pd.read_csv(reference_path)
    ref = ref[ref.d_m == calibration_m]
    cal = rates[rates.d_m == calibration_m].replace({"stage": {"fill_timed": "settle_coarse", "fill_rest": "settle_coarse"}}).drop_duplicates("stage", keep="last")
    ratio = cal.merge(ref[["stage", "s_per_step"]], on="stage", suffixes=("_probe", "_full"))
    ratio["contention_ratio"] = ratio.s_per_step_probe / ratio.s_per_step_full
    ratio[["stage", "level", "s_per_step_probe", "s_per_step_full", "contention_ratio"]].to_csv(out / "probe_contention_ratio.csv", index=False)
    by_level = ratio[~ratio.stage.isin(["sample"])].groupby("level").contention_ratio.last()
    sample_ratio = float(ratio[ratio.stage == "sample"].contention_ratio.iloc[0])
    deepest = int(by_level.index.max())

    def pick(row):
        if row.stage == "sample":
            return sample_ratio, "calibration sample stage"
        if row.stage in set(ratio.stage):
            return float(ratio[ratio.stage == row.stage].contention_ratio.iloc[0]), "calibration stage of the same name"
        lv = min(int(row.level), deepest)
        return float(by_level.loc[lv]), f"calibration level {lv}" + (" (deepest measured level stands in)" if row.level > deepest else "")

    picks = est.apply(pick, axis=1, result_type="expand")
    est["contention_ratio"], est["ratio_basis"] = picks[0], picks[1]
    est["estimate_calibrated_s"] = est.estimate_s / est.contention_ratio
    est.to_csv(out / "probe_estimate_calibrated.csv", index=False)
    for d, g in est.groupby("d_m"):
        print(f"[probe calibrate] D {d * 1e3:g} mm: probe-condition estimate {g.estimate_s.sum() / 3600:.3f} GPU-hours, calibrated to the reference run {g.estimate_calibrated_s.sum() / 3600:.3f} GPU-hours", flush=True)


def main():
    """Run the probe for each orifice diameter and write the per-stage rates and the full-case re-estimate."""
    out = Path(os.environ["DT_PROBE_ROOT"])
    if os.environ.get("DT_PROBE_REFERENCE_STAGE_COSTS") and os.environ.get("DT_PROBE_CALIBRATE_ONLY") == "1":
        calibrate(out, Path(os.environ["DT_PROBE_REFERENCE_STAGE_COSTS"]), float(os.environ.get("DT_PROBE_CALIBRATION_MM", "1")) * 1e-3)
        return
    out.mkdir(parents=True, exist_ok=True)
    package = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((package / os.environ.get("DT_LEAK_CONFIG", "config/damage/leak_plume_v2.yaml")).read_text())
    facts = pd.read_csv(Path(os.environ["DT_DAMAGE_SOURCES_ATTEMPT"]) / "outputs/tables/facts.csv")

    def fact(ref):
        return [ds.number(v) for v in ast.literal_eval(facts[(facts.source_id == ref["source"]) & (facts.fact == ref["fact"])]["values"].iloc[0])]

    jg = config["jet_gas"]
    gas = lp.gas_record(fact(jg["species"]), fact(jg["vss"]), jg["species_id"])
    starling = next(f for f in config["flight_leaks"] if f["id"] == "starling_sv1")
    mdot = fact(starling["mass_rate"])[0] * 1e-3 / 3600.0
    t0 = fact(config["stagnation_bracket"][config["stagnation_bracket"]["jet_run"]])[0] + 273.15
    cap = int(os.environ.get("DT_PROBE_STAGE_STEPS", "300"))  # steps per capped stage
    deep_cap = int(os.environ.get("DT_PROBE_DEEP_STAGE_STEPS", "1000"))  # steps per capped stage on the cheap fine levels, long enough to average out the transient after each refinement
    deep_level = int(os.environ.get("DT_PROBE_DEEP_LEVEL", "3"))  # first grid level that takes the longer window
    timed_fill = int(os.environ.get("DT_PROBE_TIMED_FILL_STEPS", "300"))  # first fill steps timed on their own
    fill_cap = int(os.environ.get("DT_PROBE_FILL_STEPS", "0")) or 10**12  # base-grid fill steps; 0 runs the full fill so the domain holds its steady particle count
    steady = float(os.environ.get("DT_PROBE_STEADY_PARTICLES", "0"))  # measured steady particle count of the full deck, used to scale rates of a part-filled domain; 0 skips the scaling
    sample_s = float(os.environ.get("DT_PROBE_VRAM_SAMPLE_S", "1"))  # device memory poll cadence
    seed = int(os.environ.get("DT_SEED", "50"))
    binary = Path(os.environ.get("DT_SPARTA_BIN", str(Path(os.environ.get("DT_SPARTA_ROOT", f"/data/scratch/{os.environ['USER']}/g1_24_fault_pack_v2/codes/sparta-build")) / "kokkos_cuda/build/src/spa_kokkos_cuda")))
    knobs = lp.leak_knobs("full")
    rates, estimates = [], []
    for d_mm in [float(v) for v in os.environ.get("DT_PROBE_ORIFICE_MM", "0.25:1").split(":") if v]:
        case = lp.jet_case(gas, mdot, t0, d_mm * 1e-3, knobs, seed)
        probe, text, labels = probe_case(case, cap, timed_fill, fill_cap, deep_cap, deep_level)
        run = out / f"d{d_mm:g}mm"
        lp.write_deck(probe, gas, run)
        (run / "in.jet").write_text(text)
        (run / "case_full.json").write_text(json.dumps(case, indent=2))
        print(f"[probe] D {d_mm:g} mm: {case['levels']} levels, fnum {case['fnum']:.3g}, full steps {case['steps']}, probe stages {labels} capped at {cap}", flush=True)
        stop, vram = threading.Event(), []
        sampler = threading.Thread(target=child_vram, args=(sample_s, stop, vram), daemon=True)
        sampler.start()
        try:
            wall = lp.run_sparta(binary, run / "in.jet", knobs["stall_s"], knobs["poll_s"], echo=lambda s: print(s, flush=True))
        finally:
            stop.set()
            sampler.join()
        pd.DataFrame(vram).to_csv(run / "vram.csv", index=False)
        log = (run / "log.sparta").read_text().splitlines()
        loops = [(float(line.split()[3]), int(line.split()[8]), int(line.split()[-2])) for line in log if line.startswith("Loop time of")]
        loops = [lp_ for lp_ in loops if lp_[1] > 0]
        stats = lp.read_stats(run / "log.sparta")
        last = stats.groupby("run").tail(1).reset_index(drop=True)
        if len(loops) != len(labels):
            raise RuntimeError(f"{run}: {len(loops)} timed runs, {len(labels)} probe stages")
        levels = [0] * (2 if "fill_rest" in labels else 1) + list(range(len(case["steps"]["adapt"]))) + [case["levels"], case["levels"]]
        peak = max((r["vram_mib"] for r in vram), default=float("nan"))
        for j, (label, lv, (t, n, p)) in enumerate(zip(labels, levels, loops, strict=True)):
            rates.append({"d_m": case["d_m"], "stage": label, "level": lv, "probe_steps": n, "loop_s": t, "s_per_step": t / n, "particles": p,
                          "ngrid": float(last.ngrid.iloc[j]) if "ngrid" in last and j < len(last) else float("nan"),
                          "maxlevel": float(last.maxlevel.iloc[j]) if "maxlevel" in last and j < len(last) else float("nan")})
            print(f"[probe] D {d_mm:g} mm {label}: level {lv}, {n} steps in {t:.2f} s = {t / n:.4e} s/step, {p} particles, ngrid {rates[-1]['ngrid']:.0f}, maxlevel {rates[-1]['maxlevel']:.0f}", flush=True)
        r = pd.DataFrame([x for x in rates if x["d_m"] == case["d_m"]]).set_index("stage")
        fill_rows = r.loc[[k for k in ("fill_timed", "fill_rest") if k in r.index]]
        fill_full = int(fill_rows.probe_steps.sum()) == case["steps"]["settle_coarse"]
        full_steps = {"settle_coarse": case["steps"]["settle_coarse"], **{f"adapt_{k}": n for k, n in enumerate(case["steps"]["adapt"], start=1)}, "settle": case["steps"]["settle"], "sample": case["steps"]["sample"]}
        for stage, n in full_steps.items():
            row = fill_rows.iloc[-1] if stage == "settle_coarse" else r.loc[stage]
            if stage == "settle_coarse" and fill_full:
                est, basis = float(fill_rows.loop_s.sum()), "measured in full"
            else:
                est, basis = float(row.s_per_step) * n, f"probe rate over {int(row.probe_steps)} steps"
            scale = max(1.0, steady / float(row.particles)) if steady and row.particles else 1.0
            estimates.append({"d_m": case["d_m"], "stage": stage, "level": int(row.level), "full_steps": n, "probe_particles": int(row.particles), "s_per_step": est / n,
                              "estimate_s": est, "particle_scale": scale, "estimate_scaled_s": est * scale, "basis": basis})
        mine = [e for e in estimates if e["d_m"] == case["d_m"]]
        total, total_scaled = sum(e["estimate_s"] for e in mine), sum(e["estimate_scaled_s"] for e in mine)
        print(f"[probe] D {d_mm:g} mm: wall {wall:.0f} s, peak child VRAM {peak:.0f} MiB, full-case re-estimate {total:.0f} s = {total / 3600:.3f} GPU-hours, particle-scaled {total_scaled / 3600:.3f} GPU-hours", flush=True)
        (run / "probe.json").write_text(json.dumps({"job": os.environ.get("SLURM_JOB_ID"), "wall_s": wall, "peak_vram_mib": peak, "estimate_s": total, "estimate_scaled_s": total_scaled,
                                                    "cap": cap, "timed_fill": timed_fill, "fill_cap": fill_cap if fill_cap < 10**12 else None, "steady_particles": steady}, indent=2))
    pd.DataFrame(rates).to_csv(out / "probe_stage_rates.csv", index=False)
    pd.DataFrame(estimates).to_csv(out / "probe_estimate.csv", index=False)
    print(f"[probe] wrote {out / 'probe_stage_rates.csv'} and {out / 'probe_estimate.csv'}", flush=True)


if __name__ == "__main__":
    main()
