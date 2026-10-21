"""Persistent interactive session and per-flight records, shared by native UI, Dashboard and CLI.

The worker owns one Isaac application/allocation. This module exchanges durable Start/Close requests
and allocates per-flight records without importing or driving the native application.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import time
import uuid

from autonomous.evaluation.artifact_io import atomic_json, read_json
from interface.flight_control import require_bc_flight_capabilities
from interface.run_config import validate_config
from interface.task_storage import TaskStorage

SESSION_COMMANDS = {"start", "close_session"}
SESSION_OPEN = {"starting", "running", "paused", "idle", "closing"}
RESOURCE_FIELDS = ("stream", "gpu_slices", "wall_time_minutes", "wall_time_override")


def session_directory(metrics):
    """Resolve a session pointer written by the worker; never follow arbitrary external paths."""
    metrics = Path(metrics).resolve()
    link = read_json(metrics / "session_link.json", {})
    if not link:
        return None
    directory = Path(link["directory"]).resolve()
    # All flights of this session are sibling run directories, including the CLI mode/policy layout.
    if directory.parent != metrics.parent.parent or directory.is_symlink():
        raise ValueError("Invalid flight session path")
    return directory


def read_session(metrics):
    """Return authoritative session state alongside the immutable individual flight status."""
    directory = session_directory(metrics)
    state = read_json(directory / "session.json", {}) if directory else {}
    if state.get("state") == "idle" and (directory / "start_request.json").exists():
        state = {**state, "state": "starting", "start_pending": True}
    return state


def request_session(metrics, command, *, config=None):
    """Reserve Start once across processes, or latch an irreversible session-close request."""
    directory = session_directory(metrics)
    if directory is None:
        raise ValueError("This run has no reusable interactive session")
    state = read_json(directory / "session.json", {})
    if state.get("state") not in SESSION_OPEN:
        raise ValueError("The interactive session has ended; launch a new session")
    if command == "close_session":
        if config is not None:
            raise ValueError("Close session has no configuration")
        atomic_json(directory / "close_session.json", {"at": time.time()})
        return
    if command != "start" or state["state"] != "idle" or (directory / "close_session.json").exists():
        raise ValueError("Start is available only after the current flight has finished")
    settings = validate_config(config if config is not None else state["config"], check_files=True)
    for field in (*RESOURCE_FIELDS, "controller", "checkpoint"):
        if settings[field] != state["config"][field]:
            raise ValueError(f"Close the current session before changing {field}")
    require_bc_flight_capabilities(settings)       # the native panel's Start bypasses FlightTasks.start
    request = {"session_id": state["id"], "revision": state["revision"], "config": settings}
    try:
        with (directory / "start_request.json").open("x", encoding="utf-8") as stream:
            json.dump(request, stream, allow_nan=False)
    except FileExistsError as exc:
        raise ValueError("Start is already requested") from exc


class FlightSession:
    """Own durable session state; the GPU worker alone creates and advances its flight records."""

    def __init__(self, args, config):
        self.directory = Path(args.out_dir).resolve().parent
        self.directory.mkdir(parents=True, exist_ok=True)
        self.item = read_json(self.directory / "comparison.json")
        self.state = {"id": uuid.uuid4().hex, "state": "starting", "revision": 0, "config": config,
                      "current_run_id": self.item["id"] if self.item else args.run_id,
                      "metrics": str(Path(args.out_dir).resolve()), "created_at": time.time()}
        self._published = 0.0
        self.bind(args)
        self.publish("starting")

    def bind(self, args):
        """Link a new flight to its original session without modifying an older flight's files."""
        self.metrics = Path(args.out_dir).resolve()
        self.metrics.mkdir(parents=True, exist_ok=True)
        atomic_json(self.metrics / "session_link.json", {"directory": str(self.directory)})
        self.state["metrics"] = str(self.metrics)

    def closing(self):
        """Read the latched close request, independent of ordinary per-flight Stop."""
        return (self.directory / "close_session.json").exists()

    def publish(self, state, *, error=None):
        """Publish transitions immediately and a lightweight heartbeat at most once per second."""
        if self.state["state"] == state and time.monotonic() - self._published < 1 and error is None:
            return
        self.state.update(state=state, updated_at=time.time())
        if error is not None:
            self.state["error"] = error
        atomic_json(self.directory / "session.json", self.state)
        self._published = time.monotonic()

    def next_config(self):
        """Consume an exclusive Start only for the current idle revision, rejecting replayed requests."""
        path = self.directory / "start_request.json"
        try:
            request = read_json(path)
        except json.JSONDecodeError:
            return None  # Writer still owns its exclusive reservation.
        if request is None:
            return None
        if (self.closing() or request.get("session_id") != self.state["id"]
                or request.get("revision") != self.state["revision"]):
            path.unlink(missing_ok=True)
            return None
        self.publish("starting")  # Lock the UI before removing the request reservation.
        path.unlink()
        self.state["revision"] += 1
        return request["config"]

    def new_flight(self, args, config):
        """Create a fresh managed result and inherit only this session's allocation and stream receipt."""
        if self.item:
            storage = TaskStorage(self.item.get("storage_root", self.directory.parent),
                                  layout=self.item.get("storage_layout", "dashboard"))
            run_id, directory = storage.create("flight", f"{config['controller']}_webrtc")
            previous = read_json(self.metrics.parent / "comparison.json", self.item)["children"][0]
            child = {key: value for key, value in previous.items() if key in {
                "backend", "job_id", "owns_allocation", "signal_port", "media_port", "stream_host",
                "worker_log_layout", "result_layout", "stream_width", "stream_height"}}
            child.update(id=run_id + "_" + config["scene"], scene=config["scene"], state="running",
                         session_directory=str(self.directory))
            item = {"id": run_id, "created_at": time.time(), "config": config, "children": [child],
                    "storage_root": str(storage.root), "storage_layout": storage.layout}
            atomic_json(directory / "comparison.json", item)
            args.run_id = child["id"]
        else:
            root = os.environ.get('JWST_OUTPUT_ROOT')
            storage = TaskStorage(root, layout='cli') if root else TaskStorage(self.directory.parent)
            run_id, directory = storage.create("flight", f"{config['controller']}_webrtc")
            args.run_id = run_id
        stream = read_json(self.metrics / "stream.json")
        args.out_dir = str(directory / "metrics")
        args.group2_option = config['capture'].get('option', 'optionA')
        capture_root = storage.capture_root(run_id, option=args.group2_option) if config['controller'] == 'scripted' else None
        args.group2_storage_root = str(capture_root) if capture_root else ''
        args.group2_retention_root = str(capture_root.parent) if capture_root else ''
        args.group2_manual_storage_root = (str(storage.capture_root(run_id, 'manual_capture', option=args.group2_option))
                                           if config['controller'] == 'scripted' else '')
        args.u2_handoff_root = (str(storage.handoff_root(run_id))
                               if config['controller'] in {'scripted', 'bc'} and config.get('u2_handoff', False) else '')
        self.bind(args)
        atomic_json(self.metrics / "config.json", config)
        if stream:
            atomic_json(self.metrics / "stream.json", {**stream, "run_id": args.run_id})
        self.state.update(config=config, current_run_id=run_id)
        self._published = 0.0
        self.publish("starting")


