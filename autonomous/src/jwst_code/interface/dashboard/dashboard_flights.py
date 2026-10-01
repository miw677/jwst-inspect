"""Manage flight records, read results and apply cooperative pause/resume/stop commands.

FlightTasks owns the API-side task lifecycle; FlightControl applies durable commands
inside the worker. Simulation, policy decisions and backend commands remain elsewhere.
"""
from __future__ import annotations

from contextlib import nullcontext
import json
from pathlib import Path
import re
import signal
import subprocess
import threading
import time
import uuid

from autonomous.evaluation.recorder import atomic_json
from autonomous.environment.task_rules import FLIGHT_COMMAND_PHASES, allowed_flight_commands
from interface.dashboard.dashboard_config import validate_config
from interface.dashboard.dashboard_workstation import (
    TERMINAL as SLURM_TERMINAL,
    STREAM_TCP_BASE,
    STREAM_UDP_BASE,
    STREAM_SLOTS,
    WorkstationBackend,
    read_json,
)
from interface.policy_registry import POLICIES
from interface.task_storage import TaskStorage


# ---- Task, control and result contracts -------------------------------------------------------

TERMINAL = {"completed", "stopped", "failed", "cancelled", "interrupted"}
FLIGHT_COMMANDS = frozenset(FLIGHT_COMMAND_PHASES)
CONTROL_COMMANDS = {"pause", "resume", "stop"} | FLIGHT_COMMANDS
DOWNLOAD_ARTIFACTS = {"telemetry.csv", "episodes.csv", "gate.json", "manifest.json", "worker.log"}
ARCHIVE_FIELDS = ("cadence_steps", "episode_id", "episode_key", "pairs", "last_control_step", "status")
HISTORY_LIMIT = 100
POLL_INTERVAL_S = 3
PAUSE_POLL_INTERVAL_S = 0.1
MAX_TELEMETRY_LINES = 10000
MAX_TELEMETRY_LINE_BYTES = 65537


class FlightTasks:
    """Manage one active flight and expose current or historical worker results."""

    # ---- Initialization and available capabilities -------------------------------------------

    def __init__(self, root, *, project=None, execute=subprocess.run, layout="dashboard"):
        """Create the record root and backend; allow an isolated scheduler transport."""
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.storage = TaskStorage(self.root, layout=layout)
        self.project = Path(project or Path(__file__).resolve().parents[2]).resolve()
        self.backend = WorkstationBackend(self.root, self.project, execute=execute)
        self.lock = threading.RLock()
        self._last_poll = 0.0

    @property
    def execute(self):
        """Return the backend command transport used by scheduler operations."""
        return self.backend.execute

    @execute.setter
    def execute(self, value):
        """Replace the command transport without replacing task state."""
        self.backend.execute = value

    def capabilities(self):
        """Describe available backends, browser streaming and implemented policy choices."""
        available = self.backend.capabilities()
        can_launch = available["slurm"]
        launch_reason = None if can_launch else (
            "Launch on the workstation through Slurm. Local browsing and saved results are available."
        )
        return {
            "can_launch": can_launch, "launch_reason": launch_reason,
            "gpu_limits": self.backend.limits(),
            "automatic_gpu_plan": self.backend.needs_plan(),
            "controllers": {policy.name: policy.available for policy in POLICIES},
            "perception": False, "r2p": False,
            "stream_client": (self.project / "interface/dashboard/dashboard_static/vendor/stream.js").is_file(),
            "live_capture": can_launch,
            "capture_reason": None if can_launch else "Live capture requires a GPU Slurm worker.",
        }

    # ---- Task lifecycle: create, request control, reconcile backend state ---------------------

    def start(self, raw):
        """Validate settings, persist a task and submit its GPU Slurm worker exactly once."""
        config = validate_config(raw, check_files=True)
        available = self.capabilities()
        if not available["can_launch"]:
            raise ValueError(available["launch_reason"])
        if config["stream"] and not available["stream_client"]:
            raise ValueError("Build the WebRTC browser client before starting a streamed run")

        self.backend.validate_allocation(config["gpu_slices"], config["wall_time_minutes"])
        with self.lock, self.backend.submission_guard():
            if getattr(self, "learning", None) and self.learning.has_active_job():
                raise ValueError("Finish or cancel the current learning job before starting a flight")
            # One active run owns the image cadence sequence and stream port.
            if any(child["state"] not in TERMINAL for item in self.list() for child in item["children"]):
                raise ValueError("Finish the current run before starting another")

            mode = "webrtc" if config["stream"] else "headless"
            run_id, directory = self.storage.create("flight", f"{config['controller']}_{mode}")
            item = {"id": run_id, "created_at": time.time(), "config": config, "children": []}
            scene = config["scene"]
            child = {
                "id": run_id + "_" + scene, "scene": scene,
                "backend": "slurm",
                "state": "waiting", "result_layout": "metrics", "job_id": None,
                "signal_port": None, "media_port": None, "stream_host": "",
            }
            item["children"].append(child)
            atomic_json(directory / "comparison.json", item)

            try:
                self.backend.submit_flight(directory, child, config)
                atomic_json(directory / "comparison.json", item)
            except Exception as exc:
                # Preserve an uncertain submission so another click cannot duplicate the job.
                for child in item["children"]:
                    if child["state"] == "waiting":
                        child.update(state="failed", error=str(exc))
                atomic_json(directory / "comparison.json", item)
                exc.run_id = run_id
                raise
            return self.get(run_id)

    def control(self, run_id, command):
        """Publish a worker command; only cancel jobs that have not started executing."""
        if command not in CONTROL_COMMANDS:
            raise ValueError("Invalid control command")
        with self.lock:
            directory = self._run_directory(run_id)
            item = read_json(directory / "comparison.json")
            if item is None:
                raise FileNotFoundError("Run not found")

            for child in item["children"]:
                folder = self.backend.output_folder(directory, child)
                status = read_json(folder / "status.json", {"state": child["state"]})
                if child["state"] in TERMINAL or status["state"] in TERMINAL:
                    continue
                if child.get("backend") == "seat":
                    raise ValueError("This historical run used the retired team-seat service; start a new run")

                FlightControl.request(folder, command)
                if command == "stop":
                    if self.backend.request_preparation_stop(child):
                        continue
                    if child["state"] == "waiting":
                        child["state"] = "cancelled"
                    elif child["state"] == "queued" and status["state"] == "queued" and child["job_id"]:
                        # A just-started worker receives the durable request instead of a hard kill.
                        self.backend.cancel_pending(child["job_id"])

            atomic_json(directory / "comparison.json", item)
            return self.get(run_id)

    def poll(self):
        """Periodically reconcile owned Slurm workers and retain historical result records."""
        if not self.capabilities()["can_launch"] or time.monotonic() - self._last_poll < POLL_INTERVAL_S:
            return
        with self.lock:
            self._last_poll = time.monotonic()
            # Poll durable records directly; display-only manifests and stream ports are not needed here.
            for run_id in self._recent_run_ids():
                directory = self._run_directory(run_id)
                item = read_json(directory / "comparison.json")
                for child in item["children"]:
                    if child["state"] not in TERMINAL:
                        self._poll_slurm_worker(directory, child)
                atomic_json(directory / "comparison.json", item)

    # ---- Status and numerical result readers -------------------------------------------------

    def get(self, run_id):
        """Combine a task record with worker status, manifest and validated stream ports."""
        directory = self._run_directory(run_id)
        item = read_json(directory / "comparison.json")
        if item is None:
            raise FileNotFoundError("Run not found")
        item["directory"] = str(directory)
        for child in item["children"]:
            folder = self.backend.output_folder(directory, child)
            gpu = read_json(directory / 'gpu/status.json', {}) if child.get('gpu_request') else {}
            if gpu:
                child['gpu_preparation'] = gpu
                if gpu.get('state') != 'completed':
                    child.update(state=gpu['state'], error=gpu.get('error'))
            fallback_status = {
                "state": child["state"], "saved_rows": 0, "latest": None,
                "summaries": [], "error": child.get("error"),
            }
            child["status"] = read_json(folder / "status.json", fallback_status)
            if gpu and gpu.get('state') in ('failed', 'cancelled', 'submission_unknown'):
                child['status'].update(state=gpu['state'], error=gpu.get('error'))
            if child["state"] in TERMINAL and child["status"]["state"] not in TERMINAL:
                child["status"]["state"] = "interrupted"
                child["status"]["error"] = "Worker ended before final status; durable telemetry is retained."
            status = child["status"]
            phase = (status.get("latest") or {}).get("phase", "")
            status["available_flight_commands"] = (
                list(allowed_flight_commands(phase)) if status["state"] == "running" else []
            )
            child["manifest"] = read_json(folder / "manifest.json")

            stream = read_json(folder / "stream.json")
            if stream and stream.get("run_id") == child["id"] and stream.get("job_id") == child["job_id"]:
                port = stream.get("signal_port")
                host = stream.get("stream_host", child.get("stream_host", ""))
                if (
                    isinstance(host, str) and re.fullmatch(r"[0-9]+(?:\.[0-9]+){3}", host)
                    and isinstance(port, int) and STREAM_TCP_BASE <= port < STREAM_TCP_BASE + STREAM_SLOTS
                    and stream.get("media_port") == STREAM_UDP_BASE + port - STREAM_TCP_BASE
                ):
                    child.update(stream_host=host, signal_port=port, media_port=stream["media_port"])
                    child["stream_width"] = stream.get("width")
                    child["stream_height"] = stream.get("height")
        return item

    def list(self):
        """Return at most 100 task views, newest by creation time rather than file modification."""
        return [self.get(run_id) for run_id in self._recent_run_ids()]

    def telemetry(self, run_id, scene, cursor=0, limit=2000, episode=None):
        """Read complete JSONL records from a byte cursor, optionally stopping at an episode boundary."""
        item = self.get(run_id)
        child = next((child for child in item["children"] if child["scene"] == scene), None)
        if child is None:
            raise ValueError("Scene does not belong to run")
        path = self.backend.output_folder(self._run_directory(run_id), child) / "telemetry.jsonl"
        if not path.exists():
            return {"rows": [], "cursor": 0, "more": False}

        rows = []
        episode_done = False
        incomplete = False
        with path.open("rb") as stream:
            stream.seek(max(0, min(int(cursor), path.stat().st_size)))
            # The limit counts scanned lines, including earlier episodes that are skipped.
            for _ in range(min(MAX_TELEMETRY_LINES, max(1, limit))):
                line_start = stream.tell()
                line = stream.readline(MAX_TELEMETRY_LINE_BYTES)
                if not line.endswith(b"\n"):
                    stream.seek(line_start)
                    incomplete = True
                    break
                value = json.loads(line)
                if episode is not None and value["episode_id"] > episode:
                    stream.seek(line_start)
                    episode_done = True
                    break
                if episode is None or value["episode_id"] == episode:
                    rows.append(value)
            next_cursor = stream.tell()
        more = not (episode_done or incomplete) and next_cursor < path.stat().st_size
        return {"rows": rows, "cursor": next_cursor, "more": more}

    def artifact_path(self, run_id, scene, name):
        """Resolve an allowed download under its managed metrics or log directory."""
        if name not in DOWNLOAD_ARTIFACTS:
            raise ValueError("Invalid artifact")
        child = next((child for child in self.get(run_id)["children"] if child["scene"] == scene), None)
        if child is None:
            raise ValueError("Invalid scene")
        folder = self.backend.output_folder(self._run_directory(run_id), child).resolve()
        separate_logs = name == "worker.log" and child.get("result_layout") == "metrics"
        artifact_root = folder.parent / "logs" if separate_logs else folder
        if name == "worker.log" and child.get("worker_log_layout") == "run_root":
            artifact_root = folder.parent
        path = artifact_root / name
        if (
            artifact_root.resolve() != artifact_root or not path.is_file()
            or path.is_symlink() or path.resolve().parent != artifact_root
        ):
            raise FileNotFoundError("Artifact not yet available")
        return path

    # ---- Paired images: live cache first, retained archives after shutdown ---------------------

    def latest_pair(self, run_id):
        """Return this run's latest managed RGB pair, falling back to its retained archives."""
        from interface.group2.group2_storage import read_latest, validate_storage_path

        item = self.get(run_id)
        child = next((child for child in item["children"] if child["scene"] == "group1"), None)
        if child is None:
            return None
        boundary, current_root = self.backend.image_paths(self._run_directory(run_id), child)
        legacy_root = self.root / "images/group1"
        image_root = Path(
            child["status"].get("image_root") or (current_root if current_root.exists() else legacy_root)
        )
        # Worker status may name only this run's cache or the historical shared cache.
        if image_root.absolute() not in (current_root, legacy_root):
            return None
        image_root = validate_storage_path(boundary if image_root == current_root else self.root, image_root)
        pair = read_latest(image_root)
        capture_run_id = self._capture_run_id(child)
        if pair and pair["record"].get("run_id") == capture_run_id:
            return pair
        return self._read_retained_pair(run_id, capture_run_id)

    def archives(self, run_id):
        """List current and historical image episodes, marking which belong to this run."""
        from interface.group2.group2_storage import run_archives, validate_storage_path

        child = next((child for child in self.get(run_id)["children"] if child["scene"] == "group1"), None)
        capture_run_id = self._capture_run_id(child) if child else None
        archive_root, current_capture = self.backend.image_paths(self._run_directory(run_id), child)
        legacy_root = (self.root / "images/group1").resolve()
        episodes = []

        for folder, record in run_archives(archive_root):
            entry = {key: record.get(key) for key in ARCHIVE_FIELDS}
            entry.update(
                relative_path=folder.relative_to(archive_root).as_posix(), archive_root=str(archive_root),
                belongs_to_run=folder.parent == current_capture and record.get("run_id") == capture_run_id,
            )
            episodes.append(entry)

        # Historical shared archives remain readable; new writers never evict them.
        for path in legacy_root.glob("cadence_*/episode_*/episode.json"):
            try:
                record = read_json(validate_storage_path(legacy_root, path))
                if record:
                    entry = {key: record.get(key) for key in ARCHIVE_FIELDS}
                    entry.update(
                        bucket=path.parent.parent.name, episode_key=path.parent.name, archive_root=str(self.root),
                        relative_path=path.parent.relative_to(self.root).as_posix(),
                        belongs_to_run=record.get("run_id") == capture_run_id,
                    )
                    episodes.append(entry)
            except FileNotFoundError:
                continue
        return {"episodes": episodes}

    # ---- Record paths and backend-specific state reconciliation -------------------------------

    def _run_directory(self, run_id):
        """Resolve current and historical flight paths through the shared storage contract."""
        return self.storage.directory(run_id, "flight")

    def _recent_run_ids(self):
        """Select the newest durable IDs without reading display-only worker artifacts."""
        # Polling rewrites comparison.json, so mtime cannot determine history order.
        records = [read_json(path) for path in self.storage.records("flight")]
        newest = sorted(records, key=lambda record: record["created_at"], reverse=True)[:HISTORY_LIMIT]
        return [record["id"] for record in newest]


    def _poll_slurm_worker(self, directory, child):
        """Reconcile scheduler state with durable worker completion, preserving partial results."""
        status = read_json(self.backend.output_folder(directory, child) / "status.json", {})
        gpu = read_json(directory / 'gpu/status.json', {}) if child.get('gpu_request') else {}
        if gpu and gpu.get('state') in ('failed', 'cancelled', 'submission_unknown'):
            child.update(state=gpu['state'], error=gpu.get('error'))
            return
        if child.get("backend") == "seat":
            # Read old results without reviving the retired broker or treating its name as a Slurm ID.
            child["state"] = status.get("state") if status.get("state") in TERMINAL else "interrupted"
            return
        if not child["job_id"]:
            return
        if child.get("owns_allocation") is False and status.get("state") in TERMINAL:
            # A borrowed allocation may keep running after this worker exits; its receipt owns completion.
            child["state"] = status["state"]
            return
        state = self.backend.query_job(child["job_id"])
        if state in SLURM_TERMINAL:
            child["slurm_state"] = state
            if status.get("state") in TERMINAL:
                child["state"] = status["state"]
            elif state == "CANCELLED" and not status:
                child["state"] = "cancelled"
            else:
                child["state"] = "interrupted"
        else:
            child["state"] = (gpu.get('state', 'preparing') if child.get('gpu_request')
                              else "queued" if state in {"PENDING", "CONFIGURING"} else "running")

    # ---- Capture identity and retained-pair selection -----------------------------------------

    @staticmethod
    def _capture_run_id(child):
        """Read the capture run basename from its manifest, accepting Windows and POSIX paths."""
        manifest = child.get("manifest") or {}
        output = manifest.get("runtime", {}).get("group2_capture", {}).get("output", "")
        return output.replace("\\", "/").rsplit("/", 1)[-1]

    def _read_retained_pair(self, run_id, capture_run_id):
        """Choose the newest archived episode/step for this run and read both validated RGB files."""
        from interface.group2.group2_storage import RGB_FIELDS, validate_storage_path

        candidate = None
        for entry in self.archives(run_id)["episodes"]:
            if not entry["belongs_to_run"] or entry["last_control_step"] is None:
                continue
            archive_root = Path(entry["archive_root"])
            step_folder = archive_root / entry["relative_path"] / f"step_{entry['last_control_step']:08d}"
            record = read_json(validate_storage_path(archive_root, step_folder / "frame.json"))
            if not record or record.get("run_id") != capture_run_id:
                continue
            order = (record["episode_id"], record["control_step"])
            if candidate is None or order > candidate[0]:
                candidate = (order, record, step_folder, archive_root)

        if candidate is None:
            return None
        _, record, folder, archive_root = candidate
        try:
            rgb_bytes = {
                key: validate_storage_path(archive_root, folder / name).read_bytes()
                for key, name in RGB_FIELDS.items()
            }
            return {"record": record, "rgb_bytes": rgb_bytes}
        except FileNotFoundError:
            return None


class FlightControl:
    """Apply durable commands at control-step boundaries while keeping Isaac responsive."""

    # ---- Lifecycle and command input ---------------------------------------------------------

    def __init__(self, root):
        """Bind the command file and install cooperative stop handlers on the main thread."""
        self.path = Path(root) / "control.json"
        self.stop_requested = False
        self.pause_context = nullcontext
        self.handlers = {}
        self._consumed_flight_request = None
        if threading.current_thread() is threading.main_thread():
            for name in ("SIGINT", "SIGTERM", "SIGUSR1"):
                sig = getattr(signal, name, None)
                if sig is not None:
                    self.handlers[sig] = signal.getsignal(sig)
                    signal.signal(sig, self._request_stop_from_signal)

    @staticmethod
    def request(root, command):
        """Publish lifecycle state or a one-shot maneuver bound to the current episode and retreat."""
        if command not in CONTROL_COMMANDS:
            raise ValueError("Invalid control command")
        path = Path(root) / "control.json"
        control = read_json(path, {"command": "resume"})
        if command in FLIGHT_COMMANDS:
            status = read_json(Path(root) / "status.json", {})
            latest = status.get("latest") or {}
            if (
                status.get("state") != "running" or control.get("command") in {"pause", "stop"}
                or command not in allowed_flight_commands(latest.get("phase", ""))
            ):
                raise ValueError(f"{command} is unavailable in the current flight state")
            control["flight_request"] = {
                "id": uuid.uuid4().hex, "command": command,
                "episode_id": latest["episode_id"], "abort_id": latest.get("abort_id", 0),
            }
        else:
            control["command"] = command
            control.pop("flight_request", None)
        control["at"] = time.time()
        atomic_json(path, control)

    def consume_flight_request(self):
        """Read a maneuver once; rejected or superseded requests are never retried after phase changes."""
        request = read_json(self.path, {}).get("flight_request")
        if not request or request.get("id") == self._consumed_flight_request:
            return None
        self._consumed_flight_request = request.get("id")
        return request

    def command(self):
        """Read the latest command; a process signal overrides it with an irreversible stop."""
        if self.stop_requested:
            return "stop"
        try:
            return json.loads(self.path.read_text(encoding="utf-8")).get("command", "resume")
        except FileNotFoundError:
            return "resume"

    # ---- Control-step execution and responsive user pause ----------------

    def checkpoint(self, recorder):
        """Block at a paused step, service display updates and return whether flight may continue."""
        command = self.command()
        if command == "pause":
            self.consume_flight_request()
            with self.pause_context() as service_display:
                recorder.flush(state="paused")
                while command == "pause":
                    if service_display is not None:
                        service_display()
                    time.sleep(PAUSE_POLL_INTERVAL_S)
                    command = self.command()
        if command == "stop":
            return False
        if recorder.state == "paused":
            recorder.flush(state="running")
        return True


    # ---- Handler cleanup and signal callback ------------------------------------------------

    def close(self):
        """Restore every process signal handler replaced by this control instance."""
        for sig, handler in self.handlers.items():
            signal.signal(sig, handler)

    def _request_stop_from_signal(self, *_):
        """Latch a stop request; saving and shutdown occur later at the worker's control boundary."""
        self.stop_requested = True
