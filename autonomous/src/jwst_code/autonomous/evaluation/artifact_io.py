"""Decode recorded values and format/publish result metadata without importing flight or training code."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time
from typing import Any
import uuid


def read_scalar(record: dict[str, Any], key: str, default: float = 0.0) -> float:
    """Read a float from a scalar or one-element container, using the supplied default for a missing field."""
    import numpy as np

    value = record.get(key, default)
    if isinstance(value, str) and value.lower() in {"true", "false"}:
        value = value.lower() == "true"
    if isinstance(value, (list, tuple, np.ndarray)):
        array = np.asarray(value)
        if array.size != 1:
            raise ValueError(f"{key} must be scalar, got shape {array.shape}")
        value = array.reshape(-1)[0]
    return float(value)


def read_flag(record: dict[str, Any], key: str) -> bool:
    """Read a telemetry flag; missing/empty optional CSV fields from older producers default to false."""
    value = record.get(key)
    if value is None or isinstance(value, str) and not value.strip():
        return False
    return bool(read_scalar(record, key, 0.0))


def gate_section(applicable, checks, *, status=None, reason="", **details):
    """Keep section applicability, measured outcome and explanatory text distinct for every consumer."""
    if not applicable:
        status = "not_applicable"
    elif status is None:
        status = "unavailable" if any(value is None for value in checks.values()) else (
            "passed" if all(checks.values()) else "failed")
    passed = True if status == "passed" else False if status in {"failed", "incomplete"} else None
    return dict(applicable=bool(applicable), status=status, passed=passed, checks=checks, reason=reason, **details)


def read_json(path, default=None):
    """Use the default only for a missing file; malformed or unreadable evidence remains an error."""
    try:
        return json.loads(_retry_windows_sharing(lambda: Path(path).read_text(encoding="utf-8")))
    except FileNotFoundError:
        return default


def json_safe(value: Any) -> Any:
    """Replace non-finite floats in telemetry dictionaries/lists with JSON null."""
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def atomic_json(path: Path, value: Any, *, nonfinite="null", sort_keys=False) -> None:
    """Publish one complete, synced JSON file; training callers explicitly reject non-finite values.

    Telemetry retains its historical null conversion. Strict experiment metadata uses
    nonfinite="error" so invalid training numbers cannot silently become acceptable records.
    Each writer owns an exclusively created temporary file; failures retain the previous destination.
    """
    if nonfinite not in ("null", "error"):
        raise ValueError("JSON nonfinite policy must be null or error")
    payload = json_safe(value) if nonfinite == "null" else value
    serialized = json.dumps(payload, allow_nan=False, indent=2, sort_keys=sort_keys)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            stream.write(serialized)
            stream.flush()
            os.fsync(stream.fileno())
        _retry_windows_sharing(lambda: os.replace(temporary, path))
    finally:
        temporary.unlink(missing_ok=True)


def _retry_windows_sharing(operation):
    """Allow a concurrent Windows reader/replace to release its handle; permanent denials still raise."""
    for attempt in range(6):
        try:
            return operation()
        except PermissionError as exc:
            if os.name != "nt" or getattr(exc, "winerror", None) not in (5, 32, 33) or attempt == 5:
                raise
            time.sleep(0.01 * 2 ** attempt)
