"""Background compute sampler: CPU, RAM, disk, network and the granted GPU, for the closing usage plot."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import psutil


def _nvml():
    """Return an initialised NVML module, or None when the binding or driver is unavailable."""
    try:
        import pynvml  # noqa: PLC0415

        pynvml.nvmlInit()
        return pynvml
    except Exception:  # noqa: BLE001 - NVML raises library-specific errors; absence is not a failure here
        return None


@dataclass
class Sampler:
    """Samples host and device counters on a cadence and labels each sample with the active phase."""

    interval_s: float = 5.0
    device_uuid: str = ""
    samples: list[dict[str, Any]] = field(default_factory=list)
    phase: str = "startup"
    _thread: threading.Thread | None = field(default=None, repr=False)
    _stop: threading.Event = field(default_factory=threading.Event, repr=False)

    def set_phase(self, phase: str) -> None:
        """Label subsequent samples with the section that is running."""
        self.phase = phase

    def _handle(self, nvml):
        if nvml is None:
            return None
        try:
            if self.device_uuid:
                return nvml.nvmlDeviceGetHandleByUUID(self.device_uuid.encode())
            return nvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:  # noqa: BLE001 - a UUID the job cannot see is expected outside an allocation
            return None

    def _loop(self) -> None:
        nvml = _nvml()
        handle = self._handle(nvml)
        disk_before = psutil.disk_io_counters()
        net_before = psutil.net_io_counters()
        started = time.perf_counter()
        while not self._stop.is_set():
            memory = psutil.virtual_memory()
            disk_now = psutil.disk_io_counters()
            net_now = psutil.net_io_counters()
            sample = {
                "elapsed_s": time.perf_counter() - started,
                "phase": self.phase,
                "cpu_pct": psutil.cpu_percent(interval=None),
                "ram_used_gib": (memory.total - memory.available) / 2**30,
                "disk_read_mib": (disk_now.read_bytes - disk_before.read_bytes) / 2**20 if disk_now and disk_before else 0.0,
                "disk_write_mib": (disk_now.write_bytes - disk_before.write_bytes) / 2**20 if disk_now and disk_before else 0.0,
                "net_recv_mib": (net_now.bytes_recv - net_before.bytes_recv) / 2**20 if net_now and net_before else 0.0,
                "gpu_util_pct": 0.0,
                "gpu_mem_mib": 0.0,
            }
            if handle is not None:
                try:
                    sample["gpu_util_pct"] = float(nvml.nvmlDeviceGetUtilizationRates(handle).gpu)
                    sample["gpu_mem_mib"] = float(nvml.nvmlDeviceGetMemoryInfo(handle).used) / 2**20
                except Exception:  # noqa: BLE001 - a transient NVML read must not end the sampler
                    pass
            self.samples.append(sample)
            self._stop.wait(self.interval_s)

    def start(self) -> Sampler:
        """Start sampling in the background."""
        self._thread = threading.Thread(target=self._loop, name="dtlib-telemetry", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> pd.DataFrame:
        """Stop sampling and return what was measured."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval_s * 3)
        return self.frame()

    def frame(self) -> pd.DataFrame:
        """Return the samples as a dataframe."""
        return pd.DataFrame(self.samples)

    def peak_gpu_mib(self) -> float:
        """Return the highest device memory this run observed, which is the number a budget is judged on."""
        return max((s["gpu_mem_mib"] for s in self.samples), default=0.0)

    def write(self, path: Path) -> Path:
        """Persist the samples so the closing plot is reproducible from disk."""
        frame = self.frame()
        temporary = path.with_suffix(path.suffix + ".tmp")
        frame.to_parquet(temporary, index=False)
        temporary.replace(path)
        return path
