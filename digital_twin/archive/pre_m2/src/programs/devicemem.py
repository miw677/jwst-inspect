"""Device memory readings that are measured or declared unmeasured, never fabricated: NVML by device UUID, else nvidia-smi."""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import time
from typing import Any

NVIDIA_SMI_TIMEOUT_S = float(os.environ.get("DT_NVIDIA_SMI_TIMEOUT_S", "20"))
NVIDIA_SMI = os.environ.get("DT_NVIDIA_SMI", "nvidia-smi")


def _unmeasured(source: str, error: str) -> dict[str, Any]:
    return {
        "source": source,
        "measured": False,
        "device_used_mib": None,
        "device_total_mib": None,
        "processes": [],
        "attribution": "unmeasured",
        "process_mib": None,
        "error": error,
    }


def _visible_device_uuid() -> str:
    first = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    return first if first.startswith("GPU-") else ""


def _attribution(processes: list[dict[str, Any]]) -> tuple[str, float | None]:
    """Name how the process figure was attributed: this pid, or unattributed when the driver hides per-process use."""
    pid = os.getpid()
    mine = [p for p in processes if p.get("pid") == pid and p.get("used_mib") is not None]
    if mine:
        return "pid", float(sum(p["used_mib"] for p in mine))
    return ("device_only" if not processes else "pid_absent"), None


def _read_pynvml() -> dict[str, Any]:
    try:
        import pynvml
    except ImportError as exc:
        return _unmeasured("pynvml", f"import failed: {exc}")
    try:
        pynvml.nvmlInit()
    except pynvml.NVMLError as exc:
        return _unmeasured("pynvml", f"nvmlInit failed: {exc}")
    try:
        uuid = _visible_device_uuid()
        handle = pynvml.nvmlDeviceGetHandleByUUID(uuid.encode()) if uuid else pynvml.nvmlDeviceGetHandleByIndex(0)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        processes = []
        for proc in pynvml.nvmlDeviceGetComputeRunningProcesses(handle):
            used = proc.usedGpuMemory
            processes.append({"pid": int(proc.pid), "used_mib": (used / 2**20) if isinstance(used, int) and used >= 0 else None})
        attribution, process_mib = _attribution(processes)
        return {
            "source": "pynvml",
            "measured": True,
            "device_used_mib": info.used / 2**20,
            "device_total_mib": info.total / 2**20,
            "processes": processes,
            "attribution": attribution,
            "process_mib": process_mib,
            "error": None,
        }
    except pynvml.NVMLError as exc:
        return _unmeasured("pynvml", f"{type(exc).__name__}: {exc}")
    finally:
        # Shutdown failing after a successful read does not invalidate the reading already taken.
        with contextlib.suppress(pynvml.NVMLError):
            pynvml.nvmlShutdown()


def _query_smi(args: list[str]) -> str:
    completed = subprocess.run([NVIDIA_SMI, *args], capture_output=True, text=True, timeout=NVIDIA_SMI_TIMEOUT_S, check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"nvidia-smi {' '.join(args)} returned {completed.returncode}: {completed.stderr.strip()}")
    return completed.stdout


def _read_nvidia_smi() -> dict[str, Any]:
    if shutil.which(NVIDIA_SMI) is None:
        return _unmeasured("nvidia-smi", f"{NVIDIA_SMI} not on PATH")
    uuid = _visible_device_uuid()
    selector = ["--id=" + uuid] if uuid else ["--id=0"]
    try:
        memory_text = _query_smi(["--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits", *selector])
        apps_text = _query_smi(["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits", *selector])
    except (RuntimeError, subprocess.TimeoutExpired, OSError) as exc:
        return _unmeasured("nvidia-smi", f"{type(exc).__name__}: {exc}")
    lines = [line.strip() for line in memory_text.splitlines() if line.strip()]
    if not lines:
        return _unmeasured("nvidia-smi", "empty memory query")
    used_text, total_text = (part.strip() for part in lines[0].split(",")[:2])
    try:
        used_mib = float(used_text)
        total_mib = float(total_text)
    except ValueError:
        return _unmeasured("nvidia-smi", f"unparseable memory query {lines[0]!r}")
    processes = []
    for line in apps_text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2 or not parts[0].isdigit():
            continue
        try:
            used = float(parts[1])
        except ValueError:
            used = None
        processes.append({"pid": int(parts[0]), "used_mib": used})
    attribution, process_mib = _attribution(processes)
    return {
        "source": "nvidia-smi",
        "measured": True,
        "device_used_mib": used_mib,
        "device_total_mib": total_mib,
        "processes": processes,
        "attribution": attribution,
        "process_mib": process_mib,
        "error": None,
    }


def read_device_memory(prefer: str = "auto") -> dict[str, Any]:
    """Read device memory through the preferred backend; 'auto' tries NVML then nvidia-smi, 'none' records unmeasured."""
    if prefer == "none":
        return _unmeasured("none", "memory probe disabled")
    if prefer == "pynvml":
        return _read_pynvml()
    if prefer == "nvidia-smi":
        return _read_nvidia_smi()
    if prefer != "auto":
        raise ValueError(f"unknown memory probe {prefer!r}; expected auto, pynvml, nvidia-smi or none")
    reading = _read_pynvml()
    if reading["measured"]:
        return reading
    fallback = _read_nvidia_smi()
    if not fallback["measured"]:
        fallback["error"] = f"pynvml: {reading['error']}; nvidia-smi: {fallback['error']}"
    return fallback


class MemoryTracker:
    """Samples device memory over a run and reports the peak with its provenance."""

    def __init__(self, prefer: str = "auto") -> None:
        self.prefer = prefer
        self.samples: list[dict[str, Any]] = []
        self.start_used_mib: float | None = None
        self.started = time.perf_counter()

    def baseline(self) -> dict[str, Any]:
        """Take the first sample so later deltas have a reference."""
        reading = self.sample("baseline")
        self.start_used_mib = reading["device_used_mib"]
        return reading

    def sample(self, tag: str) -> dict[str, Any]:
        """Read memory now and keep the sample."""
        reading = read_device_memory(self.prefer)
        reading["tag"] = tag
        reading["elapsed_s"] = round(time.perf_counter() - self.started, 3)
        self.samples.append(reading)
        return reading

    def peak(self) -> dict[str, Any]:
        """Peak device use across samples; measured is False when no sample was measured."""
        measured = [s for s in self.samples if s["measured"]]
        if not measured:
            errors = sorted({str(s.get("error")) for s in self.samples})
            return {"peak_device_used_mib": None, "peak_delta_since_start_mib": None, "samples": len(self.samples), "measured": False, "error": "; ".join(errors) or "no samples"}
        peak_used = max(float(s["device_used_mib"]) for s in measured)
        delta = (peak_used - float(self.start_used_mib)) if self.start_used_mib is not None else None
        return {
            "peak_device_used_mib": peak_used,
            "peak_delta_since_start_mib": delta,
            "peak_process_mib": max((float(s["process_mib"]) for s in measured if s["process_mib"] is not None), default=None),
            "device_total_mib": max(float(s["device_total_mib"]) for s in measured),
            "source": measured[-1]["source"],
            "attribution": measured[-1]["attribution"],
            "samples": len(self.samples),
            "measured": True,
        }
