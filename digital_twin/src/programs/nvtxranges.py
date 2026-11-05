#!/usr/bin/env python
"""NVTX push/pop ranges bound directly to the image's libnvToolsExt, plus wall-clock accumulation per range name.

Every range is emitted through the C API so Nsight Systems sees it when a profiler is attached, and timed on the
host clock so the capture and sweep reports carry the same named stages whether or not a profiler ran. Emission
costs one ctypes call per edge, which is noise against a render step; there is no knob to turn it off.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import time
from contextlib import contextmanager
from typing import Any

# The pinned isaac-sim image ships NVTX inside the ml_archive pip prebundle; DT_NVTX_LIBRARY overrides the path.
NVTX_LIBRARY = os.environ.get("DT_NVTX_LIBRARY", "/isaac-sim/extsDeprecated/omni.isaac.ml_archive/pip_prebundle/nvidia/nvtx/lib/libnvToolsExt.so.1")
# Where later images moved it (6.1.0 carries it under isaacsim.pip.nv); tried after the knob, comma-separated.
NVTX_LIBRARY_ALSO = [c for c in os.environ.get("DT_NVTX_LIBRARY_ALSO", "/isaac-sim/exts/isaacsim.pip.nv/pip_prebundle/nvidia/nvtx/lib/libnvToolsExt.so.1").split(",") if c]

_lib: Any = None
_load_error: str = ""
_totals: dict[str, dict[str, float]] = {}


def _load() -> None:
    """Bind the NVTX C API once; a missing library is a loud error at first use, never a silent no-op."""
    global _lib, _load_error
    candidates = [NVTX_LIBRARY, *NVTX_LIBRARY_ALSO]
    found = ctypes.util.find_library("nvToolsExt")
    if found:
        candidates.append(found)
    for candidate in candidates:
        try:
            library = ctypes.CDLL(candidate)
        except OSError as exc:
            _load_error = f"{candidate}: {exc}"
            continue
        library.nvtxRangePushA.argtypes = [ctypes.c_char_p]
        library.nvtxRangePushA.restype = ctypes.c_int
        library.nvtxRangePop.argtypes = []
        library.nvtxRangePop.restype = ctypes.c_int
        _lib = library
        print(f"[NVTX] library={candidate} status=LOADED", flush=True)
        return
    print(f"[NVTX] status=FAILED tried={candidates} last_error={_load_error}", flush=True)


_load()


def push(name: str) -> None:
    """Open an NVTX range; fails loudly when the library did not load."""
    if _lib is None:
        raise RuntimeError(f"libnvToolsExt did not load ({_load_error}); set DT_NVTX_LIBRARY to the library path inside this container")
    _lib.nvtxRangePushA(name.encode("utf-8"))


def pop() -> None:
    """Close the innermost NVTX range."""
    if _lib is None:
        raise RuntimeError(f"libnvToolsExt did not load ({_load_error}); set DT_NVTX_LIBRARY to the library path inside this container")
    _lib.nvtxRangePop()


def _record(name: str, elapsed_s: float) -> None:
    entry = _totals.setdefault(name, {"count": 0.0, "total_s": 0.0, "min_s": float("inf"), "max_s": 0.0})
    entry["count"] += 1.0
    entry["total_s"] += elapsed_s
    entry["min_s"] = min(entry["min_s"], elapsed_s)
    entry["max_s"] = max(entry["max_s"], elapsed_s)


@contextmanager
def annotate(name: str):
    """Emit one NVTX range around the body and accumulate its wall-clock under the range name."""
    push(name)
    started = time.perf_counter()
    try:
        yield
    finally:
        _record(name, time.perf_counter() - started)
        pop()


def summary() -> list[dict[str, Any]]:
    """Return per-range wall-clock statistics for the report, largest total first."""
    rows = []
    for name, entry in _totals.items():
        count = int(entry["count"])
        rows.append({
            "range": name,
            "count": count,
            "total_s": round(entry["total_s"], 6),
            "mean_s": round(entry["total_s"] / count, 6) if count else 0.0,
            "min_s": round(entry["min_s"], 6) if count else 0.0,
            "max_s": round(entry["max_s"], 6),
        })
    return sorted(rows, key=lambda row: row["total_s"], reverse=True)
