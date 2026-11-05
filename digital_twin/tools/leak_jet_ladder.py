#!/usr/bin/env python3
"""Particle-count ladder for the free-jet DSMC deck: run the same jet case at each target particle count for a fixed number of base-grid steps inside the allocation, and record step time, particle moves per second, device memory and co-tenants."""
from __future__ import annotations

import ast
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from dtlib import damage_sources as ds
from dtlib import leak_plume as lp


def main():
    """Run the ladder and write ladder.csv beside the run directories."""
    out = Path(os.environ["DT_LADDER_ROOT"])
    out.mkdir(parents=True, exist_ok=True)
    package = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((package / os.environ.get("DT_LEAK_CONFIG", "config/damage/leak_plume_v1.yaml")).read_text())
    facts = pd.read_csv(Path(os.environ["DT_DAMAGE_SOURCES_ATTEMPT"]) / "outputs/tables/facts.csv")

    def fact(ref):
        return [ds.number(v) for v in ast.literal_eval(facts[(facts.source_id == ref["source"]) & (facts.fact == ref["fact"])]["values"].iloc[0])]

    jg = config["jet_gas"]
    gas = lp.gas_record(fact(jg["species"]), fact(jg["vss"]), jg["species_id"])
    starling = next(f for f in config["flight_leaks"] if f["id"] == "starling_sv1")
    mdot = fact(starling["mass_rate"])[0] * 1e-3 / 3600.0
    t0 = fact(config["stagnation_bracket"][config["stagnation_bracket"]["jet_run"]])[0] + 273.15
    d_m = float(os.environ.get("DT_LADDER_ORIFICE_MM", "4")) * 1e-3  # the cheapest bracket diameter
    steps = int(os.environ.get("DT_LADDER_STEPS", "600"))  # base-grid steps per ladder point after the fill
    binary = Path(os.environ.get("DT_SPARTA_BIN", str(Path(os.environ.get("DT_SPARTA_ROOT", f"/data/scratch/{os.environ['USER']}/g1_24_fault_pack_v2/codes/sparta-build")) / "kokkos_cuda/build/src/spa_kokkos_cuda")))
    knobs = lp.leak_knobs("full")
    rows = []
    for particles in [float(v) for v in os.environ.get("DT_LADDER_PARTICLES", "3e5:1e6:3e6").split(":") if v]:
        case = lp.jet_case(gas, mdot, t0, d_m, {**knobs, "particles": particles}, int(os.environ.get("DT_SEED", "50")))
        run = out / f"particles_{particles:.0e}"
        lp.write_deck(case, gas, run)
        # the ladder fills the base grid for one transit, then times a fixed window at the full particle count
        fill = case["steps"]["settle_coarse"]
        (run / "in.jet").write_text(lp.deck_text(case).split("reset_timestep 0")[0].replace(f"run {fill}", f"run {fill}\nrun {steps}"))
        smi0 = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
        print(f"[ladder] particles {particles:.0e}: fnum {case['fnum']:.3g}, fill {fill} steps then {steps} timed steps; co-tenants before: {smi0.replace(chr(10), ' | ')}", flush=True)
        started = time.perf_counter()
        wall = lp.run_sparta(binary, run / "in.jet", knobs["stall_s"], knobs["poll_s"], echo=lambda s: print(s, flush=True))
        stats = lp.read_stats(run / "log.sparta")
        timed = stats[stats.run == stats.run.max()]
        loop = [float(line.split()[3]) for line in (run / "log.sparta").read_text().splitlines() if line.startswith("Loop time of")]
        moves = [float(line.split("=")[1].split()[0]) for line in (run / "log.sparta").read_text().splitlines() if line.startswith("Particle moves")]
        smi = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
        rows.append({"particles_target": particles, "particles_final": float(timed.np.iloc[-1]), "timed_steps": steps, "timed_loop_s": loop[-1], "step_s": loop[-1] / steps,
                     "moves_per_s": moves[-1] / loop[-1], "wall_s": wall, "fnum": case["fnum"], "co_tenants_before": smi0, "co_tenants_after": smi, "elapsed_s": time.perf_counter() - started})
        print(f"[ladder] particles {particles:.0e}: {rows[-1]['particles_final']:.0f} particles, {rows[-1]['step_s'] * 1e3:.1f} ms per step, {rows[-1]['moves_per_s']:.3g} moves/s", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(out / "ladder.csv", index=False)
    (out / "ladder.json").write_text(json.dumps({"job": os.environ.get("SLURM_JOB_ID"), "orifice_m": d_m, "mass_rate_kg_s": mdot, "t0_k": t0, "rows": rows}, indent=2))
    print(f"[ladder] wrote {out / 'ladder.csv'}", flush=True)
    # worker ladder: W concurrent SPARTA processes on disjoint seeds at one particle count, aggregate particle moves per second
    workers = [int(v) for v in os.environ.get("DT_LADDER_WORKERS", "").split(":") if v]
    wp_particles = float(os.environ.get("DT_LADDER_WORKER_PARTICLES", "1e6"))
    wrows = []
    for w in workers:
        procs = []
        for i in range(w):
            case = lp.jet_case(gas, mdot, t0, d_m, {**knobs, "particles": wp_particles}, int(os.environ.get("DT_SEED", "50")) + i)
            run = out / f"workers_{w}" / f"worker_{i}"
            lp.write_deck(case, gas, run)
            fill = case["steps"]["settle_coarse"]
            (run / "in.jet").write_text(lp.deck_text(case).split("reset_timestep 0")[0].replace(f"run {fill}", f"run {fill}\nrun {steps}"))
            procs.append((run, subprocess.Popen(lp.sparta_command(binary, run / "in.jet"), cwd=run, stdout=(run / "stdout.txt").open("w"), stderr=subprocess.STDOUT)))
        started_utc = time.time()
        print(f"[ladder] {w} concurrent workers at {wp_particles:.0e} particles started at unix {started_utc:.0f}", flush=True)
        started = time.perf_counter()
        for run, p in procs:
            if p.wait() != 0:
                raise RuntimeError(f"worker in {run} exited {p.returncode}")
        per = []
        for run, _ in procs:
            log = (run / "log.sparta").read_text().splitlines()
            loop = [float(line.split()[3]) for line in log if line.startswith("Loop time of")][-1]
            moves = [float(line.split("=")[1].split()[0]) for line in log if line.startswith("Particle moves")][-1]
            per.append({"step_s": loop / steps, "moves_per_s": moves / loop})
        smi = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
        wrows.append({"workers": w, "particles_each": wp_particles, "timed_steps": steps, "step_s_mean": float(np.mean([p["step_s"] for p in per])), "moves_per_s_total": float(sum(p["moves_per_s"] for p in per)),
                      "timed_window_steps_per_hour_total": float(sum(3600.0 / p["step_s"] for p in per)), "wall_s": time.perf_counter() - started, "started_unix": started_utc, "ended_unix": time.time(), "co_tenants": smi})
        print(f"[ladder] {w} workers: {wrows[-1]['step_s_mean'] * 1e3:.1f} ms per step each, {wrows[-1]['moves_per_s_total']:.3g} moves/s total", flush=True)
    if wrows:
        pd.DataFrame(wrows).to_csv(out / "worker_ladder.csv", index=False)
        print(f"[ladder] wrote {out / 'worker_ladder.csv'}", flush=True)


if __name__ == "__main__":
    main()
