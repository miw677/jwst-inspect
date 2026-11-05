#!/usr/bin/env python
"""Reduce the severity probe to its sizing numbers: per-worker and total solver throughput over each worker-ladder window, peak VRAM and SM share per solver process, and the one-worker unit wall."""

import argparse
import ast
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

HB = re.compile(r"\[crater heartbeat\] (\S+) (\{.*\})")


def heartbeats(log):
    """Heartbeat rows of one case log, with np.float64 wrappers removed."""
    rows = []
    for line in Path(log).read_text().splitlines():
        m = HB.search(line)
        if m and "elapsed_s" in m.group(2):
            rows.append(ast.literal_eval(re.sub(r"np\.float64\(([^)]*)\)", r"\1", m.group(2))))
    return pd.DataFrame(rows)


def particles(log):
    """Particle count from the case's build line."""
    m = re.search(r"\[film case\] \S+ roles=\S+ particles=(\d+)", Path(log).read_text())
    return int(m.group(1)) if m else None


def at(hb, elapsed, col):
    """Linear interpolation of a heartbeat column at a process elapsed time."""
    return float(np.interp(elapsed, hb.elapsed_s, hb[col]))


def main():
    """Write probe.json and ladder.csv beside the probe logs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", required=True, help="outputs/probe of the attempt")
    parser.add_argument("--job-log", required=True)
    parser.add_argument("--samples", help="gpu sample file of the job, default outputs/probe/gpu_samples.csv")
    parser.add_argument("--pids", required=True, help="csv of solver pid, run log name and snapshot time taken during the windows")
    args = parser.parse_args()
    probe = Path(args.probe)
    text = Path(args.job_log).read_text()
    main_start = float(re.search(r"main pid=\d+ .* start=(\d+)", text).group(1))
    windows = [dict(workers=int(w), copies=c, warmup=float(a), start=float(b), end=float(e))
               for w, c, a, b, e in re.findall(r"ladder workers=(\d+) copies=(.*?) warmup_start=(\d+) window_start=(\d+) window_end=(\d+)", text)]
    pids = pd.read_csv(args.pids)
    samples = pd.read_csv(Path(args.samples) if args.samples else probe / "gpu_samples.csv", names=["ts", "kind", "pid", "value"], skipinitialspace=True)
    samples["value"] = pd.to_numeric(samples.value, errors="coerce")
    main_hb, n_main = heartbeats(probe / "logs/main.log"), particles(probe / "logs/main.log")
    rows = []
    for w in windows:
        logs = [("main", probe / "logs/main.log", main_start)] + [(f"ladder_w{w['workers']}_k{k}", probe / f"logs/ladder_w{w['workers']}_k{k}.log", w["warmup"]) for k in range(2, w["workers"] + 1)]
        rates = []
        for name, log, start in logs:
            hb = heartbeats(log)
            # a copy stopped at the window end heartbeats a poll before it; the window closes at its last heartbeat
            lo, hi = w["start"] - start, min(w["end"] - start, float(hb.elapsed_s.max()) if len(hb) else 0.0)
            if len(hb) < 2 or hi - lo < 0.5 * (w["end"] - w["start"]):
                rates.append(np.nan)
                continue
            rates.append((at(hb, hi, "accepted") - at(hb, lo, "accepted")) / (hi - lo))
        mine = pids[pids.workers == w["workers"]].pid.tolist()
        win = samples[(samples.ts >= w["start"]) & (samples.ts <= w["end"]) & samples.pid.isin(mine)]
        sm = win[win.kind == "sm"].groupby("ts").value.sum()
        rows.append({"workers": w["workers"], "window_s": w["end"] - w["start"], "steps_per_s_each": [round(r, 4) for r in rates], "steps_per_s_total": float(np.nansum(rates)),
                     "particle_steps_per_s_total": float(np.nansum(rates) * n_main), "sm_pct_ours_median": float(sm.median()) if len(sm) else None,
                     "sm_pct_ours_p95": float(sm.quantile(0.95)) if len(sm) else None, "vram_mib_per_worker_peak": float(win[win.kind == "mem"].groupby("pid").value.max().max()) if len(win) else None,
                     "card_vram_mib_all_tenants_median": float(samples[(samples.ts >= w["start"]) & (samples.ts <= w["end"]) & (samples.kind == "mem")].groupby("ts").value.sum().median())})
    ladder = pd.DataFrame(rows)
    ladder.to_csv(probe / "ladder.csv", index=False)
    out = {"main_particles": n_main, "main_start_epoch": main_start, "main_last_heartbeat": main_hb.iloc[-1].to_dict() if len(main_hb) else None, "ladder": rows}
    (probe / "probe.json.part").write_text(json.dumps(out, indent=1, default=float))
    (probe / "probe.json.part").replace(probe / "probe.json")
    print(ladder.to_string(), flush=True)


if __name__ == "__main__":
    main()
