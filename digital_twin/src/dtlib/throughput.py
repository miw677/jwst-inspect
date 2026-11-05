"""Read retained render evidence into the throughput envelope a compute plan is sized from: valid frames per GPU-hour, peak device memory, startup overhead and bytes per complete sensor sample, per declared configuration.

Nothing here renders. Every number comes from a capture report or render-baseline sidecar a job already wrote, so a
row can be traced to the file it was read from; a report that did not reach MEASURED, or that carries no timing,
contributes its reason instead of a number.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

# Report filenames the capture and baseline programs write; both carry the kit startup block and a device memory peak.
REPORT_NAMES = tuple(part for part in os.environ.get("DT_THROUGHPUT_REPORT_NAMES", "capture_report.json,render_baseline.json").split(",") if part)
# Frame counts the job envelope is reported at; a booking window is read off these rather than interpolated by the reader.
ENVELOPE_FRAMES = tuple(int(part) for part in os.environ.get("DT_THROUGHPUT_ENVELOPE_FRAMES", "12,36,120,600").split(",") if part)
SECONDS_PER_HOUR = 3600.0
MIB = 1024.0 * 1024.0


@dataclass(frozen=True)
class Configuration:
    """The declared settings that make two frames comparable: renderer lane, frame size, sample count and the annotator bundle."""

    renderer: str
    width: int
    height: int
    total_spp: int
    annotators: tuple[str, ...]

    @property
    def key(self) -> str:
        return f"{self.renderer}_{self.width}x{self.height}_spp{self.total_spp}_{'+'.join(self.annotators) or 'none'}"

    @property
    def megapixels(self) -> float:
        return self.width * self.height / 1e6


def discover(roots: Sequence[Path], *, names: Sequence[str] = REPORT_NAMES) -> list[Path]:
    """Return every retained report under the given roots, in a stable order."""
    found: list[Path] = []
    for root in roots:
        if not Path(root).exists():
            print(f"[THROUGHPUT discover] root={root} state=absent")
            continue
        for name in names:
            found.extend(sorted(Path(root).rglob(name)))
    unique = sorted(dict.fromkeys(found))
    print(f"[THROUGHPUT discover] roots={len(roots)} names={','.join(names)} reports={len(unique)}")
    return unique


def _renderer_of(report: dict[str, Any], captures: Sequence[dict[str, Any]]) -> str:
    """Read the render mode back from the report, preferring the startup readback over what a caller asked for."""
    readback = ((report.get("kit") or {}).get("settings_readback") or {}).get("/rtx/rendermode")
    if readback:
        return str(readback)
    for capture in captures:
        if capture.get("renderer"):
            return str(capture["renderer"])
    return "undeclared"


def _sample_bytes(capture: dict[str, Any], directory: Path) -> tuple[int, int]:
    """Return the declared array bytes of one complete sample and the bytes its files occupy on disk where they survive."""
    declared = 0
    on_disk = 0
    for buffer in (capture.get("buffers") or {}).values():
        declared += int(buffer.get("bytes") or 0)
        for key in ("path", "png"):
            name = buffer.get(key)
            if name and (directory / str(name)).exists():
                on_disk += (directory / str(name)).stat().st_size
    labels = capture.get("labels_json")
    if isinstance(labels, str) and (directory / labels).exists():
        on_disk += (directory / labels).stat().st_size
    return declared, on_disk


def read_report(path: Path) -> dict[str, Any]:
    """Parse one retained report into a record: its configuration, per-frame timing, memory peak, startup and sample size."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    kit = payload.get("kit") or {}
    memory = payload.get("memory_peak") or payload.get("memory") or {}
    captures = payload.get("captures") or []
    schema = str(payload.get("schema") or "render_baseline")
    status = str(payload.get("status") or ("MEASURED" if payload.get("frames_measured") else "UNKNOWN"))

    annotators = tuple(payload.get("annotators") or (("rgb",) if payload.get("frames_measured") else ()))
    width = payload.get("width")
    height = payload.get("height")
    spp = payload.get("total_spp")
    if not (width and height and spp):
        return {"path": str(path), "usable": False, "reason": "report declares no frame size or sample count", "schema": schema, "status": status}

    configuration = Configuration(_renderer_of(payload, captures), int(width), int(height), int(spp), annotators)
    directory = Path(path).parent
    frames: list[dict[str, Any]] = []
    for capture in captures:
        timing = capture.get("timing") or {}
        if not timing.get("view_total_s"):
            continue
        declared, on_disk = _sample_bytes(capture, directory)
        frames.append({
            "frame": str(capture.get("view") or capture.get("tag") or "unnamed"),
            "view_total_s": float(timing["view_total_s"]),
            "render_s": float(timing.get("render_s") or 0.0),
            "write_s": float(timing.get("write_s") or 0.0),
            "sample_bytes_declared": declared,
            "sample_bytes_on_disk": on_disk,
        })
    for index, seconds in enumerate(payload.get("per_frame_s") or []):
        frames.append({
            "frame": f"baseline_{index + 1:03d}",
            "view_total_s": float(seconds),
            "render_s": float(seconds),
            "write_s": 0.0,
            "sample_bytes_declared": configuration.width * configuration.height * 4,
            "sample_bytes_on_disk": 0,
        })
    if not frames:
        return {"path": str(path), "usable": False, "reason": "report carries no per-frame timing", "schema": schema, "status": status}

    ranges = {entry["range"]: entry for entry in payload.get("nvtx") or [] if "range" in entry}
    startup_s = float(kit.get("startup_s") or ranges.get("kit_startup", {}).get("total_s") or 0.0)
    stage_load_s = float(ranges.get("stage_load", {}).get("total_s") or 0.0)
    warmup_s = float((payload.get("warmup") or {}).get("elapsed_s") or ranges.get("shader_warmup", {}).get("total_s") or 0.0)
    return {
        "path": str(path),
        "usable": True,
        "reason": "",
        "schema": schema,
        "status": status,
        "configuration": configuration,
        "stage": str(payload.get("stage") or ""),
        "frames": frames,
        "frames_declared": int(payload.get("views_requested") or payload.get("views") or payload.get("frames_measured") or len(frames)),
        "startup_s": startup_s,
        "stage_load_s": stage_load_s,
        "warmup_s": warmup_s,
        "elapsed_s": float(payload.get("elapsed_s") or 0.0),
        "peak_device_used_mib": float(memory.get("peak_device_used_mib") or 0.0) if memory.get("measured") else None,
        "peak_delta_mib": float(memory.get("peak_delta_since_start_mib") or 0.0) if memory.get("measured") else None,
        "device_total_mib": float(memory.get("device_total_mib") or 0.0) if memory.get("measured") else None,
        "memory_measured": bool(memory.get("measured")),
        "experience": str(kit.get("experience") or ""),
    }


def frame_table(records: Iterable[dict[str, Any]]) -> pd.DataFrame:
    """Return one row per retained frame, carrying the configuration it was rendered under and the report it came from."""
    rows = []
    for record in records:
        if not record.get("usable"):
            continue
        configuration: Configuration = record["configuration"]
        for frame in record["frames"]:
            rows.append({
                "configuration": configuration.key,
                "renderer": configuration.renderer,
                "width": configuration.width,
                "height": configuration.height,
                "total_spp": configuration.total_spp,
                "annotators": "+".join(configuration.annotators),
                "megapixels": configuration.megapixels,
                "report": record["path"],
                "status": record["status"],
                **frame,
            })
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError("no retained report carried a timed frame; the roots hold no measured render evidence")
    print(f"[THROUGHPUT frames] rows={len(frame)} configurations={frame['configuration'].nunique()} reports={frame['report'].nunique()}")
    return frame


def configuration_table(records: Iterable[dict[str, Any]], frames: pd.DataFrame) -> pd.DataFrame:
    """Aggregate frames and their reports into one row per configuration: steady-state throughput, memory, startup and sample size."""
    usable = [record for record in records if record.get("usable")]
    rows = []
    for key, group in frames.groupby("configuration", sort=False):
        reports = [record for record in usable if record["configuration"].key == key]
        startups = [record["startup_s"] + record["stage_load_s"] + record["warmup_s"] for record in reports if record["startup_s"]]
        peaks = [record["peak_device_used_mib"] for record in reports if record["peak_device_used_mib"]]
        deltas = [record["peak_delta_mib"] for record in reports if record["peak_delta_mib"]]
        declared = group.loc[group["sample_bytes_declared"] > 0, "sample_bytes_declared"]
        on_disk = group.loc[group["sample_bytes_on_disk"] > 0, "sample_bytes_on_disk"]
        median_s = float(group["view_total_s"].median())
        rows.append({
            "configuration": key,
            "renderer": group["renderer"].iloc[0],
            "width": int(group["width"].iloc[0]),
            "height": int(group["height"].iloc[0]),
            "total_spp": int(group["total_spp"].iloc[0]),
            "annotators": group["annotators"].iloc[0],
            "reports": int(group["report"].nunique()),
            "valid_frames": int(len(group)),
            "s_per_frame_median": round(median_s, 3),
            "s_per_frame_p95": round(float(group["view_total_s"].quantile(0.95)), 3),
            "render_s_median": round(float(group["render_s"].median()), 3),
            "write_s_median": round(float(group["write_s"].median()), 3),
            "frames_per_gpu_hour_steady": round(SECONDS_PER_HOUR / median_s, 1) if median_s > 0 else 0.0,
            "startup_overhead_s_median": round(float(pd.Series(startups).median()), 1) if startups else None,
            "peak_device_used_mib_max": round(max(peaks), 1) if peaks else None,
            "peak_delta_mib_max": round(max(deltas), 1) if deltas else None,
            "sample_bytes_declared_median": int(declared.median()) if not declared.empty else 0,
            "sample_bytes_on_disk_median": int(on_disk.median()) if not on_disk.empty else 0,
        })
    table = pd.DataFrame(rows).sort_values(["valid_frames", "configuration"], ascending=[False, True]).reset_index(drop=True)
    print(f"[THROUGHPUT configurations] rows={len(table)} widest={table['valid_frames'].max()} frames on {table['configuration'].iloc[0]}")
    return table


def job_envelope(configurations: pd.DataFrame, *, frame_counts: Sequence[int] = ENVELOPE_FRAMES) -> pd.DataFrame:
    """Return the GPU-hours and delivered-frame rate a job of each declared size costs, startup amortised across its frames."""
    rows = []
    for _, configuration in configurations.iterrows():
        startup = float(configuration["startup_overhead_s_median"] or 0.0)
        per_frame = float(configuration["s_per_frame_median"])
        for frames in frame_counts:
            seconds = startup + per_frame * frames
            rows.append({
                "configuration": configuration["configuration"],
                "frames": int(frames),
                "startup_s": round(startup, 1),
                "render_s": round(per_frame * frames, 1),
                "gpu_hours": round(seconds / SECONDS_PER_HOUR, 3),
                "frames_per_gpu_hour": round(frames / (seconds / SECONDS_PER_HOUR), 1) if seconds > 0 else 0.0,
                "startup_share": round(startup / seconds, 3) if seconds > 0 else 0.0,
                "bytes_total": int(configuration["sample_bytes_declared_median"]) * int(frames),
                "gib_total": round(int(configuration["sample_bytes_declared_median"]) * int(frames) / (MIB * 1024), 2),
            })
    table = pd.DataFrame(rows)
    print(f"[THROUGHPUT envelope] configurations={table['configuration'].nunique()} sizes={sorted(set(table['frames']))}")
    return table


def unusable_table(records: Iterable[dict[str, Any]]) -> pd.DataFrame:
    """Return the reports that carried no usable measurement, with the reason each was set aside."""
    rows = [{"path": record["path"], "schema": record.get("schema", ""), "status": record.get("status", ""), "reason": record["reason"]} for record in records if not record.get("usable")]
    table = pd.DataFrame(rows, columns=["path", "schema", "status", "reason"])
    print(f"[THROUGHPUT unusable] reports={len(table)} reasons={sorted(table['reason'].unique()) if not table.empty else []}")
    return table
