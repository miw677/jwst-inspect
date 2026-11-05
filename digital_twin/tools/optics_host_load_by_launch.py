"""Line up each launch of one measured_optics_v2 run with its container step, the other jobs the scheduler ran beside it and, when given, the run's own device and node telemetry, so per-launch cost can be read against the host and card it shared."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import optics_cost_by_launch as cost  # noqa: E402

from dtlib import figures, run  # noqa: E402

# a capture report is written as its launch ends; its mtime may trail the step's recorded end by at most this much
MTIME_SLACK_S = float(os.environ.get("OPTICS_HOST_LOAD_MTIME_SLACK_S", "5"))
SACCT_FIELDS = ("JobID", "User", "JobName", "Partition", "AllocCPUS", "Start", "End", "AllocTRES")
# the telemetry phase the notebook sets around its captures; a launch window whose samples carry another phase means the telemetry zero is misplaced
CAPTURE_PHASE = os.environ.get("OPTICS_HOST_LOAD_CAPTURE_PHASE", "capture")
# a telemetry sample this far above the launch's highest per-frame device reading is a transient the frames did not see
EXCESS_MIB = float(os.environ.get("OPTICS_HOST_LOAD_EXCESS_MIB", "300"))


def stamp(text: str) -> float | None:
    """Seconds since the epoch of a sacct time in the host's zone, None when unknown."""
    if text in ("", "Unknown", "None"):
        return None
    return dt.datetime.fromisoformat(text).timestamp()


def parse(text: str) -> list[dict]:
    """Rows of `sacct -P` output with SACCT_FIELDS, times as epoch seconds."""
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        values = dict(zip(SACCT_FIELDS, line.split("|"), strict=True))
        team = re.search(r"gres/shard:user=(\d+)", values["AllocTRES"])
        admin = re.search(r"gres/shard:admin=(\d+)", values["AllocTRES"])
        rows.append({"job": values["JobID"], "user": values["User"], "name": values["JobName"], "partition": values["Partition"], "cpus": int(values["AllocCPUS"] or 0),
                     "team_shards": int(team.group(1)) if team else 0, "admin_shards": int(admin.group(1)) if admin else 0, "start": stamp(values["Start"]), "end": stamp(values["End"])})
    return rows


def overlap_s(a0: float, a1: float, b0: float, b1: float) -> float:
    """Seconds two intervals share."""
    return max(0.0, min(a1, b1) - max(a0, b0))


def load(start: float, end: float, jobs: list[dict]) -> dict:
    """Mean concurrent CPUs, team-card slices and administrative-card slices of the given jobs over one window, and the jobs that overlapped it."""
    span = end - start
    if span <= 0:
        raise ValueError(f"window of {span} s")
    # a job with a start and no end is still running, so it held its allocation to the end of the window
    shared = [(job, overlap_s(start, end, job["start"], end if job["end"] is None else job["end"])) for job in jobs if job["start"] is not None]
    shared = [(job, seconds) for job, seconds in shared if seconds > 0]
    return {"other_cpus_mean": sum(job["cpus"] * s for job, s in shared) / span, "other_team_shards_mean": sum(job["team_shards"] * s for job, s in shared) / span, "other_admin_shards_mean": sum(job["admin_shards"] * s for job, s in shared) / span,
            "other_jobs": ";".join(f"{job['job']}:{job['name']}:{job['cpus']}cpu:{job['team_shards']}team:{job['admin_shards']}admin" for job, _ in shared),
            "running_jobs": ";".join(job["job"] for job, _ in shared if job["end"] is None)}


def pair(launch_rows: list[dict], steps: list[dict]) -> list[dict]:
    """Each launch with the container step whose window holds its report's mtime, in time order."""
    if len(launch_rows) != len(steps):
        raise ValueError(f"{len(launch_rows)} launches against {len(steps)} container steps")
    ordered = sorted(steps, key=lambda s: s["start"])
    for earlier, later in zip(ordered, ordered[1:], strict=False):
        if later["start"] < earlier["end"]:
            raise ValueError(f"container steps {earlier['job']} and {later['job']} overlap; pairing launches with steps by time order needs a one-owner run")
    paired = []
    for launch, step in zip(sorted(launch_rows, key=lambda r: r["report_mtime"]), sorted(steps, key=lambda s: s["start"]), strict=True):
        if not step["start"] - MTIME_SLACK_S <= launch["report_mtime"] <= step["end"] + MTIME_SLACK_S:
            raise ValueError(f"{launch['arm']}__{launch['preset']} report at {launch['report_mtime']} lies outside step {step['job']} ({step['start']} to {step['end']})")
        paired.append({**launch, "step": step["job"], "step_start": step["start"], "step_end": step["end"]})
    return paired


def census(report: dict) -> dict:
    """The compute processes NVML listed across one launch's frames: the capture's own pid, every other pid, the most at one frame, and the device memory no listed process held."""
    readings = [c["device_memory"] for c in report.get("captures", []) if (c.get("device_memory") or {}).get("measured")]
    if not readings:
        raise ValueError("no measured device reading in the launch's captures")
    own = {p["pid"] for r in readings for p in r.get("processes", []) if r.get("attribution") == "pid" and abs(p["used_mib"] - r["process_mib"]) < 1e-6}
    pids = {p["pid"] for r in readings for p in r.get("processes", [])}
    unattributed = [r["device_used_mib"] - sum(p["used_mib"] for p in r.get("processes", [])) for r in readings]
    return {"frames_read": len(readings), "own_pids": sorted(own), "other_pids": sorted(pids - own), "max_processes": max(len(r.get("processes", [])) for r in readings),
            "unattributed_mib_min": min(unattributed), "unattributed_mib_max": max(unattributed)}


def frame_times(report: dict, report_mtime: float) -> list[float]:
    """Epoch seconds of a launch's device readings: the report is written as the launch ends, its elapsed_s runs from the script's start, and the frames' clock starts once Kit is up."""
    started = report_mtime - float(report["elapsed_s"])
    return [started + float(report["kit"]["startup_s"]) + float(c["device_memory"]["elapsed_s"]) for c in report["captures"] if (c.get("device_memory") or {}).get("measured")]


def transients(samples: list[dict], zero: float, start: float, end: float, frames: list[float], frame_max_mib: float) -> dict:
    """Telemetry samples in a launch window that exceed its highest frame reading by EXCESS_MIB, split into those before its first frame (its own start-up), between its frames, and after its last."""
    over = [(zero + s["elapsed_s"], s["gpu_mem_mib"] - frame_max_mib) for s in samples if start - zero <= s["elapsed_s"] <= end - zero and s["gpu_mem_mib"] - frame_max_mib > EXCESS_MIB]
    first, last = min(frames), max(frames)
    return {"transient_samples_startup": sum(ts < first for ts, _ in over), "transient_samples_frames": sum(first <= ts <= last for ts, _ in over),
            "transient_samples_after": sum(ts > last for ts, _ in over), "transient_excess_mib_max": max((e for _, e in over), default=0.0), "first_frame_s": first - start, "last_frame_s": last - start}


def foreign(censuses: list[dict]) -> list[list[int]]:
    """Per launch, the pids other than its own that are absent from some launch of the run: a process the job itself holds throughout appears beside every launch, a co-tenant does not."""
    constant = set.intersection(*(set(c["other_pids"]) for c in censuses)) if censuses else set()
    return [sorted(set(c["other_pids"]) - constant) for c in censuses]


def telemetry_window(samples: list[dict], zero: float, start: float, end: float) -> dict:
    """The run's telemetry samples inside one launch window: device memory and utilization, and the node's disk rates from its cumulative counters."""
    window = [s for s in samples if start - zero <= s["elapsed_s"] <= end - zero]
    if len(window) < 2:
        raise ValueError(f"{len(window)} telemetry samples inside the window {start} to {end}; a rate needs two")
    phases = {s["phase"] for s in window}
    if phases != {CAPTURE_PHASE}:
        raise ValueError(f"telemetry samples inside the window {start} to {end} carry phases {sorted(phases)}, not only {CAPTURE_PHASE!r}; the telemetry zero is misplaced")
    span = window[-1]["elapsed_s"] - window[0]["elapsed_s"]
    return {"telemetry_samples": len(window), "device_mem_mib_median": statistics.median(s["gpu_mem_mib"] for s in window), "device_mem_mib_max": max(s["gpu_mem_mib"] for s in window),
            "gpu_util_pct_median": statistics.median(s["gpu_util_pct"] for s in window), "node_disk_write_mib_s": (window[-1]["disk_write_mib"] - window[0]["disk_write_mib"]) / span,
            "node_disk_read_mib_s": (window[-1]["disk_read_mib"] - window[0]["disk_read_mib"]) / span}


def run_zero(run_dir: Path) -> float:
    """Seconds since the epoch of the UTC stamp that names a run directory, which Run.open sets a few seconds after the telemetry sampler starts."""
    return dt.datetime.strptime(run_dir.name[:16], "%Y%m%dT%H%M%SZ").replace(tzinfo=dt.UTC).timestamp()


def iso(seconds: float) -> str:
    """A sacct time, in the host's zone as sacct reads and prints it."""
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(seconds))


def sacct(*args: str) -> str:
    """The scheduler's accounting rows, pipe-separated with SACCT_FIELDS."""
    return subprocess.run(["sacct", "-n", "-P", "-o", ",".join(SACCT_FIELDS), *args], capture_output=True, text=True, check=True).stdout


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="a measured_optics_v2 run directory holding renders/launches/*/capture_report.json")
    parser.add_argument("--job", required=True, help="the Slurm job that ran the launches, one container step each")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--telemetry", type=Path, default=None, help="the run's telemetry table (parquet, reports/telemetry.csv in a run) to read beside each launch")
    parser.add_argument("--telemetry-zero", default=None, help="the sampler's start in the host's zone as sacct prints it; defaults to the run directory's UTC stamp")
    args = parser.parse_args()
    print(f"[HOST start] run={args.run} job={args.job} out={args.out_dir} mtime_slack_s={MTIME_SLACK_S} telemetry={args.telemetry}", flush=True)
    launch_rows = [{k: v for k, v in row.items() if not k.startswith("_")} for row in cost.launches(args.run)]
    for row in launch_rows:
        row["report_mtime"] = (cost.launch_root(args.run) / f"{row['arm']}__{row['preset']}" / "capture_report.json").stat().st_mtime
    steps = [row for row in parse(sacct("-j", args.job)) if re.fullmatch(rf"{re.escape(args.job)}\.\d+", row["job"])]
    paired = pair(launch_rows, steps)
    window = (min(r["step_start"] for r in paired), max(r["step_end"] for r in paired))
    # -D returns every attempt of a requeued job; without it sacct keeps only the latest attempt, which may miss the one that overlapped
    others = [row for row in parse(sacct("-a", "-X", "-D", "-S", iso(window[0]), "-E", iso(window[1]))) if row["job"] != args.job]
    running = [row for row in others if row["start"] is not None and row["end"] is None]
    print(f"[HOST sacct] steps={len(steps)} other_jobs={len(others)} still_running={len(running)} window={iso(window[0])} to {iso(window[1])}", flush=True)
    for row in running:
        print(f"[HOST running] {row['job']} {row['name']} cpus={row['cpus']} team_shards={row['team_shards']} admin_shards={row['admin_shards']} start={iso(row['start'])}: counted to the end of each window it overlaps", flush=True)
    samples, zero = [], None
    if args.telemetry is not None:
        import pandas as pd

        samples = pd.read_parquet(args.telemetry).to_dict("records")
        zero = stamp(args.telemetry_zero) if args.telemetry_zero else run_zero(args.run)
        print(f"[HOST telemetry] samples={len(samples)} zero={iso(zero)} from={'--telemetry-zero' if args.telemetry_zero else 'the run directory stamp'} capture_phase={CAPTURE_PHASE}", flush=True)
    root = cost.launch_root(args.run)
    reports = [json.loads((root / f"{row['arm']}__{row['preset']}" / "capture_report.json").read_text(encoding="utf-8")) for row in paired]
    censuses = [census(report) for report in reports]
    table = []
    for row, report, seen_pids, strangers in zip(paired, reports, censuses, foreign(censuses), strict=True):
        frame_max = max(c["device_memory"]["device_used_mib"] for c in report["captures"] if (c.get("device_memory") or {}).get("measured"))
        table.append({"arm": row["arm"], "preset": row["preset"], "step": row["step"], "step_start": iso(row["step_start"]), "step_end": iso(row["step_end"]),
                      "render_s_median": row["render_s_median"], "write_s_median": row["write_s_median"], "other_s_median": row["other_s_median"], "view_total_s_median": row["view_total_s_median"],
                      "own_peak_mib": row["own_peak_mib"], "others_at_peak_mib": row["others_at_peak_mib"], **load(row["step_start"], row["step_end"], others),
                      "frames_read": seen_pids["frames_read"], "own_pids": " ".join(map(str, seen_pids["own_pids"])), "other_pids": " ".join(map(str, seen_pids["other_pids"])),
                      "foreign_pids": " ".join(map(str, strangers)), "max_processes": seen_pids["max_processes"],
                      "unattributed_mib_min": seen_pids["unattributed_mib_min"], "unattributed_mib_max": seen_pids["unattributed_mib_max"],
                      **(telemetry_window(samples, zero, row["step_start"], row["step_end"]) if samples else {}),
                      **(transients(samples, zero, row["step_start"], row["step_end"], frame_times(report, row["report_mtime"]), frame_max) if samples else {}), "frame_device_max_mib": frame_max})
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / "host_load_by_launch.csv"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(cost.csv_text(table), encoding="utf-8")
    temporary.replace(path)
    print(f"[HOST wrote] {path} rows={len(table)} sha256={run.sha256_file(path)[:16]}", flush=True)
    for row in table:
        seen = f" others_at_peak_mib={row['others_at_peak_mib']:.0f}" if row["others_at_peak_mib"] is not None else ""
        tele = f" device_mem_max_mib={row['device_mem_mib_max']:.0f} node_write_mib_s={row['node_disk_write_mib_s']:.1f} node_read_mib_s={row['node_disk_read_mib_s']:.1f}" if "device_mem_mib_max" in row else ""
        print(f"[HOST launch] {row['step']} {row['arm']}__{row['preset']} other_s={row['other_s_median']:.3f} write_s={row['write_s_median']:.3f} other_cpus_mean={row['other_cpus_mean']:.1f} team_shards_mean={row['other_team_shards_mean']:.2f} admin_shards_mean={row['other_admin_shards_mean']:.2f}{seen}{tele} max_processes={row['max_processes']} foreign_pids={row['foreign_pids'] or 'none'} unattributed_mib={row['unattributed_mib_min']:.0f}..{row['unattributed_mib_max']:.0f}", flush=True)
    flagged = [row for row in table if row["foreign_pids"]]
    print(f"[HOST census] launches={len(table)} with_foreign_process={len(flagged)} {' '.join(row['step'] for row in flagged) or 'none'}", flush=True)
    if samples:
        spiky = [row for row in table if row["transient_excess_mib_max"] > 0]
        print(f"[HOST transients] excess_mib>{EXCESS_MIB:.0f} launches={len(spiky)} " + " ".join(f"{row['step']}:startup={row['transient_samples_startup']},frames={row['transient_samples_frames']},after={row['transient_samples_after']},max={row['transient_excess_mib_max']:.0f}" for row in spiky) + " (the telemetry zero is the run directory stamp, set within one sampling interval after the sampler starts)", flush=True)
    fig, axes = plt.subplots(1, 3 if samples else 2, figsize=(21 if samples else 14, 5))
    for panel, name, title in ((axes[0], "other_s_median", "frame work outside the renderer and the writes"), (axes[1], "write_s_median", "buffer writes")):
        panel.scatter([row["other_cpus_mean"] for row in table], [row[name] for row in table], color=figures.ACCENT, s=26)
        panel.set_xlabel("mean CPUs of other jobs during the launch")
        panel.set_ylabel("median seconds per frame")
        panel.set_title(title, fontsize=10)
    if samples:
        axes[2].scatter([row["node_disk_read_mib_s"] for row in table], [row["other_s_median"] for row in table], color=figures.ACCENT, s=26, label="disk reads")
        axes[2].scatter([row["node_disk_write_mib_s"] for row in table], [row["other_s_median"] for row in table], color="#9a9a9a", s=26, label="disk writes")
        axes[2].set_xlabel("node disk MiB/s during the launch (telemetry, node-wide)")
        axes[2].set_ylabel("median remainder seconds per frame")
        axes[2].set_title("remainder against the node's disk traffic", fontsize=10)
        axes[2].legend()
    fig.tight_layout()
    figure = figures.publish(fig, args.out_dir / "host_load_by_launch.png", subject="per-launch remainder and write time of one measured_optics_v2 run against the other jobs the scheduler ran beside each launch", sidecar={"run": str(args.run), "job": args.job, "launches": table})
    print(f"[HOST done] launches={len(table)} figure={figure}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
