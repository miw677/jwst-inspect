"""Measure encounter persistence without changing scientific record bytes."""

import json
import time
import uuid
from pathlib import Path

from .common import atomic_json, knob, utc


def enabled():
    return bool(knob("OBS_ENCOUNTER_EXCHANGE_TIMING", 1))


def atomic_json_measured(path, payload, timing, stage):
    if not enabled():
        atomic_json(path, payload)
        return
    started = time.perf_counter()
    encoded = (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode("utf-8")
    serialized = time.perf_counter()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temporary.write_bytes(encoded)
    temporary.replace(path)
    timing[stage] = {"json_encode_s": serialized - started, "atomic_write_s": time.perf_counter() - serialized, "bytes": len(encoded)}


def retain(directory, identifier, phase, timing):
    """Keep timing beside accepted evidence without invalidating a committed interval."""
    if not enabled():
        return None
    path = Path(directory) / "performance" / (identifier + "." + phase + ".json")
    try:
        atomic_json(path, {"schema": "observatory-encounter-performance-v1", "id": identifier, "phase": phase, "created_utc": utc(), "timing": timing})
    except Exception as exc:
        print(f"Encounter performance evidence failed path={path} error={type(exc).__name__}: {exc}; scientific interval remains committed", flush=True)
        return {"path": str(path), "error": f"{type(exc).__name__}: {exc}"}
    return {"path": str(path)}
