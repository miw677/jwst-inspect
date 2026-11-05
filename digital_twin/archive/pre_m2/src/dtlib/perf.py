"""Per-stage performance evidence: phase tables from telemetry samples, NVTX range tables from container reports, Nsight Systems stats export."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import pandas as pd

from dtlib import container

# Report filenames the container programs write; each carries an "nvtx" list when the instrumented program ran.
NVTX_REPORT_NAMES = ("capture_report.json", "lod_sweep_report.json", "render_baseline.json")
# nsys stats reports exported per profile; each name verified to carry rows for the RTX capture workload, which submits GPU work via Vulkan so CUPTI kernel reports stay empty.
NSYS_STATS_REPORTS = tuple(r for r in os.environ.get("DT_NSYS_STATS_REPORTS", "nvtx_pushpop_sum,cuda_api_sum,osrt_sum").split(",") if r)
NSYS_STATS_TIMEOUT_S = float(os.environ.get("DT_NSYS_STATS_TIMEOUT_S", "600"))


def phase_table(samples: pd.DataFrame) -> pd.DataFrame:
    """Aggregate telemetry samples into one row per phase: duration, CPU, GPU utilization, VRAM, RAM, ordered by first appearance."""
    if samples.empty or "phase" not in samples.columns:
        raise ValueError("telemetry samples are empty or unlabeled; the sampler did not run, so there is no phase table to build")
    rows = []
    for phase, group in samples.groupby("phase", sort=False):
        rows.append({
            "phase": phase,
            "started_s": round(float(group["elapsed_s"].min()), 1),
            "duration_s": round(float(group["elapsed_s"].max() - group["elapsed_s"].min()), 1),
            "samples": int(len(group)),
            "cpu_mean_pct": round(float(group["cpu_pct"].mean()), 1),
            "cpu_peak_pct": round(float(group["cpu_pct"].max()), 1),
            "gpu_util_mean_pct": round(float(group["gpu_util_pct"].mean()), 1),
            "gpu_util_peak_pct": round(float(group["gpu_util_pct"].max()), 1),
            "gpu_mem_peak_mib": round(float(group["gpu_mem_mib"].max()), 1),
            "ram_peak_gib": round(float(group["ram_used_gib"].max()), 2),
        })
    return pd.DataFrame(rows).sort_values("started_s").reset_index(drop=True)


def find_nvtx_reports(run_root: Path) -> list[Path]:
    """Locate every container report under the run that carries NVTX range statistics."""
    found = [p for name in NVTX_REPORT_NAMES for p in sorted(run_root.rglob(name))]
    print(f"[PERF nvtx] run_root={run_root} reports_found={len(found)}")
    return found


def nvtx_table(report_paths: list[Path], *, run_root: Path | None = None) -> pd.DataFrame:
    """Combine the per-range wall-clock statistics from container reports into one table, one row per report and range."""
    rows = []
    for path in report_paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        producer = path.parent.name if run_root is None else str(path.parent.relative_to(run_root))
        for entry in payload.get("nvtx", []):
            rows.append({"producer": producer, "report": path.name, **entry})
    if not rows:
        raise ValueError(f"none of the {len(report_paths)} reports carry an nvtx section; the instrumented programs did not run in this chain")
    frame = pd.DataFrame(rows)
    print(f"[PERF nvtx] rows={len(frame)} producers={frame['producer'].nunique()} ranges={sorted(frame['range'].unique())}")
    return frame.sort_values(["producer", "total_s"], ascending=[True, False]).reset_index(drop=True)


def nvtx_rollup(table: pd.DataFrame) -> pd.DataFrame:
    """Collapse the per-report NVTX table into one row per range name across the whole run."""
    grouped = table.groupby("range", sort=False).agg(count=("count", "sum"), total_s=("total_s", "sum"), max_s=("max_s", "max"), reports=("report", "size")).reset_index()
    grouped["mean_s"] = (grouped["total_s"] / grouped["count"]).round(6)
    return grouped.sort_values("total_s", ascending=False).reset_index(drop=True)


def export_nsys_stats(rep_path: Path, out_dir: Path, *, reports: tuple[str, ...] = NSYS_STATS_REPORTS) -> list[Path]:
    """Export the requested nsys stats reports from a .nsys-rep to CSV files next to the run's other tables."""
    binary = container.NSYS_HOST_ROOT / container.NSYS_TARGET_BIN
    if not binary.exists():
        raise FileNotFoundError(f"nsys binary absent at {binary}; set DT_NSYS_HOST_ROOT to the host Nsight Systems installation root")
    if not rep_path.exists():
        raise FileNotFoundError(f"nsys report absent at {rep_path}; the profiled capture step did not write it")
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / rep_path.stem
    argv = [str(binary), "stats", "--force-export=true", "--force-overwrite=true", "--format", "csv", "--output", str(base)]
    for name in reports:
        argv.extend(["--report", name])
    argv.append(str(rep_path))
    print(f"[PERF nsys-stats] rep={rep_path} reports={','.join(reports)} out_base={base}")
    started = time.perf_counter()
    result = subprocess.run(argv, capture_output=True, text=True, timeout=NSYS_STATS_TIMEOUT_S, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"nsys stats failed with returncode={result.returncode}: {result.stderr.strip()}")
    written = sorted(out_dir.glob(f"{base.name}_*.csv"))
    if not written:
        raise RuntimeError(f"nsys stats returned 0 but wrote no {base.name}_*.csv under {out_dir}; stdout tail: {result.stdout[-500:]}")
    empty = [p.name for p in written if p.stat().st_size == 0]
    if empty:
        skipped = "; ".join(line.strip() for line in result.stdout.splitlines() if line.strip().startswith("SKIPPED"))
        raise RuntimeError(f"nsys stats wrote empty reports {empty}; the profile lacks the data these reports summarise, so drop them from DT_NSYS_STATS_REPORTS or widen DT_NSYS_TRACE: {skipped or 'nsys emitted no SKIPPED notice'}")
    print(f"[PERF nsys-stats] wrote={len(written)} files elapsed_s={time.perf_counter() - started:.1f} first={written[0].name}")
    return written
