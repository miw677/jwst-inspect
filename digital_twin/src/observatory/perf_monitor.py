"""Live performance monitor of a native session: app frame rate and frame time from the update loop, the time of each frame phase, and the granted GPU's utilization, power, memory, clocks and ECC counters from one nvidia-smi stream read on a background thread; a heartbeat row is appended to a CSV on a cadence for the run record."""

from __future__ import annotations

import csv
import shutil
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from .common import knob, utc

QUERY = (
    "uuid,name,utilization.gpu,utilization.memory,power.draw,power.limit,memory.used,memory.total,temperature.gpu,clocks.sm,"
    "ecc.errors.corrected.volatile.total,ecc.errors.uncorrected.volatile.total"
)
FIELDS = ("uuid", "name", "gpu_util_pct", "memory_util_pct", "power_w", "power_limit_w", "memory_used_mib", "memory_total_mib", "temperature_c", "sm_clock_mhz", "ecc_corrected", "ecc_uncorrected")


def number(text: str):
    try:
        return float(text)
    except ValueError:
        return None


class PerfMonitor:
    """Frame timing from the app loop and device telemetry from nvidia-smi, both summarised over a sliding window."""

    def __init__(self, runtime):
        self.runtime = runtime
        self.window = int(knob("OBS_PERF_WINDOW_FRAMES", 240))
        self.frames: deque = deque(maxlen=self.window)
        self.phases: deque = deque(maxlen=self.window)
        self.device: dict[str, Any] = {}
        self.device_samples: deque = deque(maxlen=int(knob("OBS_PERF_DEVICE_WINDOW", 60)))
        self.ecc_start = None
        self.last = None
        self.process = None
        self.thread = None
        self.reason = None
        self.heartbeat_due = 0.0
        self.path = Path(runtime.root) / "outputs/performance" / str(getattr(runtime, "session", "local")) / "heartbeat.csv"
        self.start()

    def start(self):
        if not knob("OBS_PERF_MONITOR", 1):
            self.reason = "OBS_PERF_MONITOR=0"
            return
        binary = shutil.which("nvidia-smi")
        if binary is None:
            self.reason = "nvidia-smi is not on the session's PATH; device telemetry unavailable"
            self.runtime.activity.emit("perf.device_unavailable", reason=self.reason)
            return
        period = int(knob("OBS_PERF_SAMPLE_MS", 1000))
        self.process = subprocess.Popen([binary, f"--query-gpu={QUERY}", "--format=csv,noheader,nounits", f"-lms={period}"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
        self.thread = threading.Thread(target=self.read, name="observatory-perf-monitor", daemon=True)
        self.thread.start()
        self.runtime.activity.emit("perf.started", command=f"nvidia-smi --query-gpu={QUERY} -lms={period}", heartbeat=str(self.path))

    def read(self):
        for line in self.process.stdout:
            parts = [part.strip() for part in line.strip().split(",")]
            if len(parts) != len(FIELDS):
                continue
            row = {key: (value if key in ("uuid", "name") else number(value)) for key, value in zip(FIELDS, parts, strict=True)}
            row["monotonic"] = time.perf_counter()
            if self.ecc_start is None:
                self.ecc_start = {"corrected": row["ecc_corrected"], "uncorrected": row["ecc_uncorrected"]}
            self.device = row
            self.device_samples.append(row)

    def tick(self, phases: dict[str, float] | None):
        """One app frame: its interval and phase times."""
        now = time.perf_counter()
        if self.last is not None:
            self.frames.append(now - self.last)
        self.last = now
        if phases:
            self.phases.append(dict(phases))
        if now >= self.heartbeat_due:
            self.heartbeat_due = now + float(knob("OBS_PERF_HEARTBEAT_S", 5.0))
            self.heartbeat()

    def summary(self) -> dict[str, Any]:
        intervals = np.asarray(self.frames, dtype=float)
        result: dict[str, Any] = {"frames": int(intervals.size)}
        if intervals.size:
            result.update(fps_median=float(1.0 / np.median(intervals)), frame_ms_median=float(np.median(intervals) * 1e3), frame_ms_p95=float(np.percentile(intervals, 95) * 1e3))
        if self.phases:
            names = sorted({name for row in self.phases for name in row})
            result["phase_ms_median"] = {name: float(np.median([row.get(name, 0.0) for row in self.phases]) * 1e3) for name in names}
        samples = list(self.device_samples)
        if samples:
            util = [row["gpu_util_pct"] for row in samples if row["gpu_util_pct"] is not None]
            result["device"] = {**{key: self.device.get(key) for key in FIELDS}, "gpu_util_median_pct": float(np.median(util)) if util else None, "ecc_start": self.ecc_start}
        elif self.reason:
            result["device_unavailable"] = self.reason
        return result

    def heartbeat(self):
        import carb.settings

        from .render_receipt import heartbeat_columns

        summary = self.summary()
        device = summary.get("device", {})
        row = {"utc": utc(), "frames": summary["frames"], "fps_median": summary.get("fps_median"), "frame_ms_median": summary.get("frame_ms_median"), "frame_ms_p95": summary.get("frame_ms_p95"),
               "sensor_wall_ms": (summary.get("phase_ms_median") or {}).get("sensor_wall"), "scene_ms": (summary.get("phase_ms_median") or {}).get("scene"),
               "wall_rgb_ms": (summary.get("phase_ms_median") or {}).get("wall_rgb"), "wall_lwir_ms": (summary.get("phase_ms_median") or {}).get("wall_lwir"),
               **{key: device.get(key) for key in FIELDS}, **heartbeat_columns(carb.settings.get_settings())}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fresh = not self.path.exists()
        with self.path.open("a", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            if fresh:
                writer.writeheader()
            writer.writerow(row)

    def text(self) -> str:
        summary = self.summary()
        if not summary["frames"]:
            return ""
        line = f"Performance: {summary['fps_median']:.1f} fps (frame {summary['frame_ms_median']:.1f} ms, p95 {summary['frame_ms_p95']:.1f} ms)"
        phases = summary.get("phase_ms_median") or {}
        if phases:
            line += " | " + ", ".join(f"{name} {ms:.1f} ms" for name, ms in sorted(phases.items(), key=lambda item: -item[1])[:4])
        device = summary.get("device")
        if device:
            line += (f"\n{device['name']}: GPU {device['gpu_util_pct']:.0f}% (card-wide), {device['power_w']:.0f} of {device['power_limit_w']:.0f} W, "
                     f"VRAM {device['memory_used_mib'] / 1024:.1f} of {device['memory_total_mib'] / 1024:.1f} GiB, SM {device['sm_clock_mhz']:.0f} MHz, {device['temperature_c']:.0f} C, "
                     f"ECC corrected {device['ecc_corrected']:.0f} uncorrected {device['ecc_uncorrected']:.0f}")
        elif summary.get("device_unavailable"):
            line += "\nDevice telemetry unavailable: " + summary["device_unavailable"]
        return line

    def close(self):
        if self.process is not None:
            self.process.terminate()
            self.process = None
