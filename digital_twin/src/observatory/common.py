"""Configuration, atomic evidence and structured activity reporting."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
import sys
import threading
import time
import traceback
import uuid
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path


def activity_json_default(value):
    return dict(value) if isinstance(value, Mapping) else str(value)


def knob(name, default):
    return type(default)(os.environ.get(name, default))


# the value OBS_KERNEL_ROOT or an OBS_INPUT_ROOT_<SUBJECT> knob takes to read that subject from the attempt's own inputs instead of the shared dataset
ATTEMPT_INPUTS = "attempt"


def kernel_directory(root, config):
    """The directory holding the SPICE kernels: the shared raw dataset the configuration names (OBS_KERNEL_ROOT overrides it), or the attempt's own inputs."""
    # a scene configuration written before kernel_root existed (a hydrated earlier publication) defers to the package's
    root_key = config["kernel_root"] if "kernel_root" in config else package_configuration().get("kernel_root")
    named = os.environ.get("OBS_KERNEL_ROOT") or str(root_key or "")
    return Path(root) / "inputs/kernels" if named in ("", ATTEMPT_INPUTS) else Path(named)


def package_configuration():
    """The observatory configuration of the package this module belongs to."""
    from .layout import package_root

    return json.loads((package_root() / "config/observatory/observatory.json").read_text())


def environment_flight_state(config):
    """The pinned flight state whose environment layer carries the calibrated sunlight, checked against its recorded digest."""
    # a scene configuration written before the pin existed (a hydrated earlier publication) defers to the package's
    entry = config["environment_flight_state"] if "environment_flight_state" in config else package_configuration().get("environment_flight_state")
    if not entry:
        raise ValueError("the observatory configuration names no environment_flight_state")
    path = Path(entry["path"])
    if not path.is_file() or path.stat().st_size != entry["bytes"] or sha256(path) != entry["sha256"]:
        raise ValueError(f"environment flight state {path} does not match its pinned digest")
    return json.loads(path.read_text())


def input_directory(root, subject, config=None):
    """The directory holding one raw input subject: the shared raw dataset the configuration names under input_roots (OBS_INPUT_ROOT_<SUBJECT> overrides it, `attempt` selects the attempt's own inputs), or the attempt's own inputs."""
    config = package_configuration() if config is None else config
    if subject == "kernels":
        return kernel_directory(root, config)
    roots = config["input_roots"] if "input_roots" in config else package_configuration().get("input_roots")
    named = os.environ.get(f"OBS_INPUT_ROOT_{subject.upper()}") or str((roots or {}).get(subject) or "")
    return Path(root) / "inputs" / subject if named in ("", ATTEMPT_INPUTS) else Path(named)


def input_path(root, relative, config=None):
    """An attempt-relative path from the configuration; one under inputs/<subject>/ resolves through that subject's directory."""
    parts = Path(relative).parts
    if len(parts) > 2 and parts[0] == "inputs":
        return input_directory(root, parts[1], config).joinpath(*parts[2:])
    return Path(root) / relative


def shared_input_subjects(root, config=None):
    """Every raw input subject that resolves outside the attempt, mapped to its shared directory; hydration and materialization leave these out of the attempt."""
    config = package_configuration() if config is None else config
    subjects = {"kernels", *((config["input_roots"] if "input_roots" in config else package_configuration().get("input_roots")) or {})}
    resolved = {subject: input_directory(root, subject, config) for subject in sorted(subjects)}
    return {subject: path for subject, path in resolved.items() if not path.is_relative_to(Path(root))}


def fetch_directory(root, subject, config=None):
    """Where a fetch recipe writes one subject: the attempt's own inputs; a subject held in a shared raw dataset is refused, because that dataset is fixed and verified against its manifest."""
    directory = input_directory(root, subject, config)
    if not directory.is_relative_to(Path(root)):
        raise SystemExit(f"refused: input subject {subject} is the shared raw dataset {directory}, verified against /data/shared/raw/manifest.csv; set OBS_INPUT_ROOT_{subject.upper()}={ATTEMPT_INPUTS} to fetch a fresh copy into the attempt")
    return directory


def utc():
    return datetime.now(UTC).isoformat()


def solver_owned(encounter):
    """True while a proximity solver owns VERITAS; stubs without the property fall back to their active flag."""
    return bool(getattr(encounter, "solver_owned", getattr(encounter, "active", False)))


def action_parameters(actions):
    result = {}
    for name, handler in actions.items():
        parameters = []
        extra = False
        for parameter in inspect.signature(handler).parameters.values():
            if parameter.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                extra = extra or parameter.kind is inspect.Parameter.VAR_KEYWORD
                continue
            row = {"name": parameter.name, "required": parameter.default is inspect.Parameter.empty}
            if not row["required"]:
                row["default"] = parameter.default
            if parameter.annotation is not inspect.Parameter.empty:
                row["annotation"] = str(parameter.annotation)
            parameters.append(row)
        result[name] = {
            "parameters": parameters,
            "accepts_extra_keywords": extra,
            "result_protocol": "success, error, or accepted with operation identifier; poll observatory.operation for accepted work",
        }
    return result


# Cache contracts: a cache is keyed by the version of the algorithm that writes it, never by the bytes of the module (D-244).
# Bump a version when the written output changes; module hashes ride in manifests as provenance only.
CACHE_CONTRACTS = {
    "terrain_sources": "terrain-sources-v1",
    "terrain_tiles": "terrain-tiles-v2",
    "terrain_routes": "terrain-routes-v1",
    "ocean_selection": "ocean-selection-v1",
    "coastal_candidates": "coastal-candidates-v1",
    "path_pyramid": "path-pyramid-v1",
}


def cache_contract(name):
    return CACHE_CONTRACTS[name]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(knob("OBS_HASH_BLOCK_BYTES", 1048576)), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


class NativeLogAlerts:
    """Page retained native warnings and errors without changing the log."""

    _level = re.compile(r"^.*?\[(?:Fatal|Error|Warning|Warn|Info|Verbose|Debug|Trace)\]", re.IGNORECASE)
    _severity = re.compile(r"\[(Fatal|Error|Warning|Warn|Info|Verbose|Debug|Trace)\]", re.IGNORECASE)

    def __init__(self, path_getter, session):
        self.path_getter = path_getter
        self.session = session

    @staticmethod
    def _cursor(stream, file_id, offset, severity):
        anchor_bytes = knob("OBS_ALERTS_CURSOR_ANCHOR_BYTES", 128)
        if anchor_bytes <= 0:
            raise ValueError("OBS_ALERTS_CURSOR_ANCHOR_BYTES must be positive")
        start = max(0, offset - anchor_bytes)
        stream.seek(start)
        return {
            "file_id": file_id,
            "offset": offset,
            "continuation_severity": severity,
            "anchor_start": start,
            "anchor_sha256": hashlib.sha256(stream.read(offset - start)).hexdigest(),
        }

    def page(self, cursor=None, limit=None, max_bytes=None):
        base = {"schema": "observatory-alerts-v1", "session": self.session, "pid": os.getpid()}
        try:
            limit = knob("OBS_ALERTS_PAGE_ENTRIES", 100) if limit is None else limit
            max_bytes = knob("OBS_ALERTS_PAGE_BYTES", 262144) if max_bytes is None else max_bytes
            for name, value, ceiling in [
                ("limit", limit, knob("OBS_ALERTS_MAX_PAGE_ENTRIES", 1000)),
                ("max_bytes", max_bytes, knob("OBS_ALERTS_MAX_PAGE_BYTES", 4194304)),
            ]:
                if type(value) is not int or not 0 < value <= ceiling:
                    raise ValueError(f"{name} must be an integer in 1..{ceiling}; detected={value}")
            configured = self.path_getter()
            if not configured:
                raise FileNotFoundError("Kit /log/file has not been configured")
            path = Path(configured).expanduser().absolute()
            base["log_path"] = str(path)
            with path.open("rb") as stream:
                stat = os.fstat(stream.fileno())
                file_id = f"{stat.st_dev}:{stat.st_ino}"
                size = stat.st_size
                base.update(file_id=file_id, file_size=size)
                reset = self._cursor(stream, file_id, 0, None)
                offset = 0
                severity = None
                if cursor is not None:
                    if not isinstance(cursor, dict) or type(cursor.get("offset")) is not int or cursor["offset"] < 0:
                        raise ValueError("cursor must contain a nonnegative integer offset")
                    offset = cursor["offset"]
                    severity = cursor.get("continuation_severity")
                    if severity not in (None, "warning", "error"):
                        raise ValueError("cursor continuation_severity is invalid")
                    if cursor.get("file_id") != file_id or offset > size:
                        return {
                            **base,
                            "status": "error",
                            "code": "stale_log_cursor",
                            "message": "Native log identity changed or cursor exceeds current file size; retained log was not cleared",
                            "reset_cursor": reset,
                        }
                    observed = self._cursor(stream, file_id, offset, severity)
                    if offset and (cursor.get("anchor_start") != observed["anchor_start"] or cursor.get("anchor_sha256") != observed["anchor_sha256"]):
                        return {
                            **base,
                            "status": "error",
                            "code": "stale_log_cursor",
                            "message": "Native log bytes preceding the cursor changed; replay from reset_cursor",
                            "reset_cursor": reset,
                        }
                start = self._cursor(stream, file_id, offset, severity)
                stream.seek(offset)
                block = stream.read(min(max_bytes, size - offset))
                complete = block.rfind(b"\n") + 1
                if block and not complete and len(block) == max_bytes:
                    return {
                        **base,
                        "status": "error",
                        "code": "log_line_exceeds_page",
                        "message": "Native log line exceeds the byte page; increase max_bytes and its configured ceiling to read it without truncation",
                        "cursor": start,
                        "required_max_bytes_at_least": max_bytes + 1,
                    }
                entries = []
                scanned = 0
                for line in block[:complete].splitlines(keepends=True):
                    text = line.decode("utf-8", errors="surrogateescape")
                    matched = self._level.match(text)
                    level = self._severity.search(matched.group()).group(1).lower() if matched else None
                    if level is not None:
                        severity = "error" if level in ("fatal", "error") else "warning" if level in ("warn", "warning") else None
                    line_start = offset + scanned
                    scanned += len(line)
                    if severity:
                        entries.append({"offset": line_start, "end_offset": offset + scanned, "severity": severity, "continuation": level is None, "raw": text})
                    if len(entries) >= limit:
                        break
                next_offset = offset + scanned
                waiting = next_offset == offset + complete and complete < len(block) and offset + len(block) == size
                has_more = next_offset < size and not waiting
                return {
                    **base,
                    "status": "success",
                    "cursor": start,
                    "next_cursor": self._cursor(stream, file_id, next_offset, severity),
                    "has_more": has_more,
                    "waiting_for_newline": waiting,
                    "entries": entries,
                    "counts": {name: sum(row["severity"] == name for row in entries) for name in ("warning", "error")},
                    "counts_scope": "page",
                    "scanned_bytes": scanned,
                }
        except (OSError, ValueError, TypeError) as exc:
            return {
                **base,
                "status": "error",
                "code": "native_log_unavailable" if isinstance(exc, OSError) else "invalid_alerts_parameters",
                "message": f"{type(exc).__name__}: {exc}",
            }


class Activity:
    def __init__(self, root):
        self.path = Path(root) / "logs/activity.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.last = None
        self.last_action = None
        self.operations = OrderedDict()
        self.echo_state = {}

    def echo_allowed(self, event, now):
        """Whether this event's line goes to stdout and the Kit log; sampled events echo at most once per interval, every row still reaches activity.jsonl."""
        sampled = {name for name in str(knob("OBS_ACTIVITY_ECHO_SAMPLED_EVENTS", "physics.snapshot,camera.origin_rebased")).split(",") if name}
        if event not in sampled:
            return True, 0
        interval = float(knob("OBS_ACTIVITY_ECHO_INTERVAL_S", 1.0))
        state = self.echo_state.setdefault(event, {"last": float("-inf"), "suppressed": 0})
        if now - state["last"] < interval:
            state["suppressed"] += 1
            return False, state["suppressed"]
        suppressed, state["last"], state["suppressed"] = state["suppressed"], now, 0
        return True, suppressed

    def emit(self, event, **values):
        row = {"utc": utc(), "event": event, **values}
        line = json.dumps(row, default=activity_json_default, allow_nan=False)
        row = json.loads(line)
        with self.lock:
            with self.path.open("a") as f:
                f.write(line + "\n")
            self.last = row
            if event.startswith("action."):
                self.last_action = row
                if values.get("operation"):
                    operation = values["operation"]
                    self.operations[operation] = {**self.operations.get(operation, {}), **row}
                    self.operations.move_to_end(operation)
                    while len(self.operations) > knob("OBS_ACTION_HISTORY_LIMIT", 256):
                        self.operations.popitem(last=False)
            echo, suppressed = self.echo_allowed(event, time.monotonic())
        if not echo:
            return row
        if suppressed:
            # the echoed line says how many rows of this event the Console did not see since the last echo; the file has all of them
            line = json.dumps({**row, "echo_suppressed_rows": suppressed}, allow_nan=False)
        print(f"[observatory] {line}", flush=True)
        carb = sys.modules.get("carb")
        if carb is not None:
            if event.endswith((".failed", ".error")) and not values.get("refused"):
                carb.log_error(line)
            elif event.endswith((".warning", ".cancelled")) or values.get("refused"):
                carb.log_warn(line)
            else:
                carb.log_info(line)
        return row

    def action(self, name, source, params, fn, snapshot):
        operation = uuid.uuid4().hex
        started = time.perf_counter()
        self.emit("action.started", operation=operation, action=name, source=source, params=params, before=snapshot())
        try:
            result = fn(**params)
            if isinstance(result, PendingAction):
                result.future.observatory_operation = operation
                self.emit("action.accepted", operation=operation, action=name, source=source, details=result.details)

                def completed(future):
                    if future.cancelled():
                        self.emit(
                            "action.cancelled", operation=operation, action=name, source=source, elapsed_s=time.perf_counter() - started, after=snapshot()
                        )
                        return
                    try:
                        value = future.result()
                        self.emit(
                            "action.completed",
                            status="success",
                            operation=operation,
                            action=name,
                            source=source,
                            result=value,
                            elapsed_s=time.perf_counter() - started,
                            after=snapshot(),
                        )
                    except Exception as exc:
                        self.emit(
                            "action.failed",
                            status="error",
                            operation=operation,
                            action=name,
                            source=source,
                            message=f"{type(exc).__name__}: {exc}",
                            traceback=traceback.format_exc(),
                            elapsed_s=time.perf_counter() - started,
                        )

                result.future.add_done_callback(completed)
                return {"status": "accepted", "operation": operation, "action": name, "result": result.details}
            row = {"status": "success", "operation": operation, "action": name, "result": result, "after": snapshot()}
            self.emit("action.completed", elapsed_s=time.perf_counter() - started, **row)
            return row
        except ActionRefused as exc:
            # a refusal keeps the error status and terminal event every caller waits on, and reaches the Console as a warning
            row = {"status": "error", "refused": True, "operation": operation, "action": name, "message": f"{type(exc).__name__}: {exc}"}
            self.emit("action.failed", elapsed_s=time.perf_counter() - started, **row)
            return row
        except Exception as exc:
            row = {"status": "error", "operation": operation, "action": name, "message": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
            self.emit("action.failed", elapsed_s=time.perf_counter() - started, **row)
            return row

    def progress(self, future, **values):
        operation = getattr(future, "observatory_operation", None)
        if operation:
            self.emit("action.progress", operation=operation, **values)

    def operation(self, identifier):
        if identifier not in self.operations:
            raise KeyError(f"operation {identifier} is outside the live history; read the retained activity.jsonl")
        return json.loads(json.dumps(self.operations[identifier], default=activity_json_default, allow_nan=False))


class ActionRefused(RuntimeError):
    """An action requested before its prerequisites hold: the runtime declined it and nothing failed."""


@dataclass
class PendingAction:
    future: object
    details: dict
