"""Manage flight records, read results and apply cooperative pause/resume/stop commands.

FlightTasks owns the shared Dashboard/CLI task lifecycle. FlightControl owns durable worker commands;
simulation, policy decisions and backend commands remain elsewhere.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import threading
import time

from autonomous.evaluation.artifact_io import atomic_json, read_json
from autonomous.evaluation.metrics import load_inspection_history
from interface.flight_control import (
    CONTROL_COMMANDS, FlightControl, available_flight_commands, bc_maneuver_support, require_bc_flight_capabilities,
)
from interface.flight_session import SESSION_OPEN, read_session
from interface.run_config import validate_config
from gpu.slurm_jobs import TERMINAL as SLURM_TERMINAL
from interface.workstation_backend import (
    STREAM_TCP_BASE,
    STREAM_UDP_BASE,
    STREAM_SLOTS,
    WorkstationBackend,
)
from interface.policy_registry import POLICIES
from interface.task_storage import TaskStorage


# ---- Task, control and result contracts -------------------------------------------------------

TERMINAL = {"completed", "stopped", "failed", "cancelled", "interrupted"}
DOWNLOAD_ARTIFACTS = {
    "telemetry.csv", "telemetry.jsonl", "episodes.csv", "gate.json", "manifest.json", "worker.log",
    "inspection_tasks.json", "propellant_ledger.csv", "surface_samples.json", "surface_samples.npz",
    "solar_dynamics.csv",
}
ARCHIVE_FIELDS = ("cadence_steps", "episode_id", "episode_key", "pairs", "last_control_step", "status")
HISTORY_LIMIT = 100
POLL_INTERVAL_S = 3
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
        self.project = Path(project or Path(__file__).resolve().parents[1]).resolve()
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
        require_bc_flight_capabilities(config)
        available = self.capabilities()
        if not available["can_launch"]:
            raise ValueError(available["launch_reason"])
        if config["stream"] and not available["stream_client"]:
            raise ValueError("Build the WebRTC browser client before starting a streamed run")

        self.backend.validate_allocation(config["gpu_slices"], config["wall_time_minutes"])
        with self.lock, self.backend.submission_guard():
            if getattr(self, "learning", None) and self.learning.has_active_job():
                raise ValueError("Finish or cancel the current learning job before starting a flight")
            existing = self.list()
            live = next((item for item in existing if item.get("session", {}).get("state") in SESSION_OPEN), None)
            if live is not None:
                return self.control(live["id"], "start", config=config)
            # One active run owns the image cadence sequence and stream port.
            if any(child["state"] not in TERMINAL for item in existing for child in item["children"]):
                raise ValueError("Finish the current run before starting another")

            mode = "webrtc" if config["stream"] else "headless"
            run_id, directory = self.storage.create("flight", f"{config['controller']}_{mode}")
            item = {"id": run_id, "created_at": time.time(), "config": config, "children": [],
                    "storage_root": str(self.root), "storage_layout": self.storage.layout}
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

    def control(self, run_id, command, **parameters):
        """Share flight/session commands; Stop is cooperative. Close cancels an idle or starting worker's allocation;
        a worker that is flying, or finalizing a finished flight's deliverables, is asked to stop and exits by itself."""
        if command not in CONTROL_COMMANDS:
            raise ValueError("Invalid control command")
        with self.lock:
            directory = self._run_directory(run_id)
            item = read_json(directory / "comparison.json")
            if item is None:
                raise FileNotFoundError("Run not found")
            for child in item["children"]:
                folder = self.backend.output_folder(directory, child)
                if command == "start":
                    FlightControl.request(folder, command, **parameters)
                    continue
                if command == "close_session":
                    if parameters:
                        raise ValueError("Close session has no parameters")
                    session_state = read_session(folder).get("state")
                    if session_state in SESSION_OPEN:
                        FlightControl.request(folder, command)
                        if session_state == "running":
                            # The U2 package and the capture archive are closed after the flight's own status says
                            # completed (minutes for a dense capture: every saved image is hashed); a cancel here left
                            # them unfinalized (2026-10-19). The flight stops cooperatively and the worker exits at the end.
                            FlightControl.request(folder, "stop")
                            continue
                    else:
                        FlightControl.request(folder, "stop")
                    if not self.backend.request_preparation_stop(child) and child.get("job_id"):
                        if child.get("owns_allocation") is not False:
                            self.backend.cancel_job(child["job_id"])
                    continue
                status = read_json(folder / "status.json", {"state": child["state"]})
                if child["state"] in TERMINAL or status["state"] in TERMINAL:
                    continue
                if child.get("backend") == "seat":
                    raise ValueError("This historical run used the retired team-seat service; start a new run")

                FlightControl.request(folder, command, **parameters)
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
                    if (child["state"] not in TERMINAL or read_session(self.backend.output_folder(directory, child)).get("state") in SESSION_OPEN):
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
        history_root = self.storage.history_boundary(directory)
        item['handoff_packages'] = TaskStorage(history_root, include_history=False).handoff_packages(run_id)
        item['capture_packages'] = self.backend.capture_packages(directory)
        for child in item["children"]:
            folder = self.backend.output_folder(directory, child)
            session = read_session(folder)
            if session:
                item["session"] = session
                if child.get("slurm_state") in SLURM_TERMINAL:
                    item["session"] = {**session, "state": "closed"}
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
            operator = read_json(folder / "operator_status.json")
            if operator is not None:
                status["operator"] = operator
            capture = read_json(folder / "capture_status.json")
            if capture is not None:
                status["capture"] = {**capture, "busy": capture.get("busy", False)
                                     or (folder / "photo_request.json").exists()}
            status["available_flight_commands"] = available_flight_commands(
                status, operator=operator, config=item.get("config"),
                lifecycle_command=read_json(folder / "control.json", {}).get("command"),
            )
            support = bc_maneuver_support(item.get("config"))
            if support:
                status["maneuver_support"] = support      # the page explains disabled Hover / Abort with its reason
            child["manifest"] = read_json(folder / "manifest.json")
            child["available_artifacts"] = []
            for name in sorted(DOWNLOAD_ARTIFACTS):
                try:
                    self._child_artifact_path(directory, child, name)
                except FileNotFoundError:
                    continue
                child["available_artifacts"].append(name)
            for name, field in (("gate.json", "gate"), ("inspection_tasks.json", "inspection_tasks")):
                child[field] = read_json(folder / name) if name in child["available_artifacts"] else None
            expected_run = (child["manifest"] or {}).get("run_id")
            if child["inspection_tasks"] is not None:
                load_inspection_history(folder, run_id=expected_run)
            gate = child["gate"]
            if gate is not None and (gate.get("schema") == "jwst-gate-v2" or gate.get("run_id")):
                if not expected_run or gate.get("run_id") != expected_run:
                    raise ValueError("Gate run_id differs from the telemetry manifest")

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
        item = self.get(run_id)
        child = next((child for child in item["children"] if child["scene"] == scene), None)
        if child is None:
            raise ValueError("Invalid scene")
        if name not in DOWNLOAD_ARTIFACTS:
            if scene == 'group1':
                for package in item['capture_packages']:
                    for delivery in package['deliveries']:
                        for artifact in delivery['available_files']:
                            if artifact['artifact'] == name:
                                return Path(artifact['path'])
            raise ValueError("Invalid artifact")
        return self._child_artifact_path(self._run_directory(run_id), child, name)

    def _child_artifact_path(self, directory, child, name):
        """Share managed-file checks between availability listings and actual downloads."""
        folder = self.backend.output_folder(directory, child).resolve()
        separate_logs = name == "worker.log" and child.get("result_layout") == "metrics"
        artifact_root = folder.parent / "logs" if separate_logs else folder
        if name == "worker.log" and child.get("worker_log_layout") == "run_root":
            artifact_root = folder.parent
            session_root = child.get("session_directory")
            if session_root and Path(session_root).resolve().parent == folder.parent.parent:
                artifact_root = Path(session_root).resolve()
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
        directory = self._run_directory(run_id)
        history_root = self.storage.history_boundary(directory)
        legacy_root = history_root / 'images/group1'
        image_root = Path(
            child["status"].get("image_root") or (current_root if current_root.exists() else legacy_root)
        )
        # Worker status may name only this run's cache or the historical shared cache.
        if image_root.absolute() not in (current_root, legacy_root):
            return None
        image_root = validate_storage_path(boundary if image_root == current_root else history_root, image_root)
        pair = read_latest(image_root)
        capture_run_id = self._capture_run_id(child)
        if not pair or pair["record"].get("run_id") != capture_run_id:
            pair = self._read_retained_pair(run_id, capture_run_id)
        manual_boundary, manual_path = self.backend.manual_image_path(self._run_directory(run_id), child)
        manual_root = validate_storage_path(manual_boundary, manual_path)
        manual = read_latest(manual_root)
        manual_record = manual['record'] if manual else {}
        manual_identity_matches = (manual_record.get('run_id') == capture_run_id if manual_record.get('run_id') else
                                   manual_record.get('flight_context', {}).get('run_id') == child.get('id'))
        if manual and manual_identity_matches and (not pair or (
                                   manual["record"]["episode_id"], manual["record"]["control_step"],
                                   manual["record"].get("captured_at", "")) >=
                                  (pair["record"]["episode_id"], pair["record"]["control_step"],
                                   pair["record"].get("captured_at", ""))):
            return manual
        return pair

    def archives(self, run_id):
        """List current and historical image episodes, marking which belong to this run."""
        from interface.group2.group2_storage import run_archives, validate_storage_path

        child = next((child for child in self.get(run_id)["children"] if child["scene"] == "group1"), None)
        capture_run_id = self._capture_run_id(child) if child else None
        archive_root, current_capture = self.backend.image_paths(self._run_directory(run_id), child)
        directory = self._run_directory(run_id)
        history_root = self.storage.history_boundary(directory)
        legacy_root = (history_root / 'images/group1').resolve()
        episodes = []

        for folder, record in run_archives(archive_root):
            entry = {key: record.get(key) for key in ARCHIVE_FIELDS}
            entry.update(
                relative_path=folder.relative_to(archive_root).as_posix(), archive_root=str(archive_root),
                option=archive_root.parent.name if archive_root.parent.name in {'optionA', 'optionB'} else None,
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
                        bucket=path.parent.parent.name, episode_key=path.parent.name, archive_root=str(history_root),
                        option=None,
                        relative_path=path.parent.relative_to(history_root).as_posix(),
                        belongs_to_run=record.get("run_id") == capture_run_id,
                    )
                    episodes.append(entry)
            except FileNotFoundError:
                continue
        return {"episodes": episodes, "capture_packages": self.backend.capture_packages(directory)}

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
            session = read_session(self.backend.output_folder(directory, child))
            child["state"] = (status["state"] if session and status.get("state") in TERMINAL else
                              gpu.get('state', 'preparing') if child.get('gpu_request')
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
