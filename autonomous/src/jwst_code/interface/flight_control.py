"""Shared durable flight commands for CLI, Dashboard and native Isaac controls; no simulation imports."""
from __future__ import annotations

from contextlib import nullcontext
import json
import math
from pathlib import Path
import signal
import threading
import time
import uuid

from autonomous.evaluation.artifact_io import atomic_json, read_json
from autonomous.environment.task_rules import FLIGHT_COMMAND_PHASES, allowed_flight_commands

FLIGHT_COMMANDS = frozenset(FLIGHT_COMMAND_PHASES) | {"inspection_task", "region_history"}
OPERATOR_COMMANDS = frozenset({"manual", "automatic", "brake", "turn_stop", "look_at_target", "manual_speed",
                               "lighting", "reset_lighting", "manual_input"})
CONTROL_COMMANDS = {"start", "pause", "resume", "stop", "close_session", "take_photo"} | FLIGHT_COMMANDS | OPERATOR_COMMANDS
PAUSE_POLL_INTERVAL_S = 0.1
FILL_LIGHT_PARAMETERS = {
    f"fill_{direction}_brightness": direction
    for direction in ("positive_x", "negative_x", "positive_y", "negative_y", "positive_z", "negative_z")
}


def available_flight_commands(status, *, operator=None, lifecycle_command="resume", config=None, restore_total=False):
    """Share worker-authoritative permissions across CLI and both UIs, with a conservative headless fallback.

    A command list from the current episode/step is authoritative, including an empty list. Older operator
    snapshots cannot hide newer headless telemetry. Legacy maneuvers keep their phase rules; optional regional
    commands require explicit capability, automatic ownership and clear close-up/fuel guards when no list exists.
    The controller/scene rule is structural only: a BC flight also loses every command its model's capability
    records do not open (p5_validate_flight owns that rule), for all entrances alike.
    """
    if status.get("state") != "running" or lifecycle_command in {"pause", "stop"}:
        return []
    latest, operator = status.get("latest") or {}, operator or {}
    same_episode = latest.get("episode_id") is not None and operator.get("episode_id") == latest["episode_id"]
    latest_step, operator_step = latest.get("step", 0), operator.get("step", -1)
    current_operator = (same_episode and isinstance(operator_step, (int, float))
                        and isinstance(latest_step, (int, float)) and operator_step >= latest_step)
    state = {**latest, **operator} if current_operator else latest
    ownership = operator if operator.get("episode_id") in (None, latest.get("episode_id")) else {}
    phase = state.get("phase", "")
    allowed = list(allowed_flight_commands(phase))
    explicit = state.get("available_commands")
    supported = config is None or (config.get("controller") in {"scripted", "bc"} and config.get("scene") == "group1"
                                    and config.get("group1_scene_mode") in {"jwst", "solar"})
    automatic = state.get("control_mode") == "automatic" and not ownership.get("active")
    regional_safe = (supported and phase in {"inspect", "hover"} and automatic
                     and state.get("recovery_state") not in {"retreat", "return", "failed"}
                     and ownership.get("recovery_state") not in {"retreat", "return", "failed"}
                     and state.get("close_up_active") is not True and state.get("propellant_reserve_active") is not True)
    if isinstance(explicit, list):
        # The worker already checked guards absent from its operator snapshot; do not infer extra permissions.
        if regional_safe and (state.get("region_inspection_available") is True or restore_total):
            allowed.extend(("inspection_task", "region_history"))
        allowed = [command for command in allowed if command in explicit]
    elif (regional_safe and state.get("close_up_active") is False
          and state.get("propellant_reserve_active") is False):
        if state.get("region_inspection_available") is True:
            allowed.extend(("inspection_task", "region_history"))
        elif restore_total:
            allowed.append("inspection_task")
    if state.get("inspection_mode") == "segment_total_nbv" and state.get("inspection_task_status") == "completed":
        allowed = [command for command in allowed if command != "continue_inspection"]
    support = bc_maneuver_support(config)
    if support:
        allowed = [command for command in allowed if command not in support["unsupported_commands"]]
    return allowed


def bc_maneuver_support(config):
    """Maneuvers the flight's BC model learned (learning_results caches the rule); None for other controllers.

    The controller check comes first so Scripted and PPO flights never import the BC modules.
    """
    if not isinstance(config, dict) or config.get("controller") != "bc":
        return None
    from interface.learning_results import flight_maneuver_support

    return flight_maneuver_support(config)


def require_bc_flight_capabilities(config):
    """Refuse a BC launch its model was not checked for: one gate for Dashboard, CLI and the native session.

    Total inspection stays open to every saved model, as before capability records. A component (Segment NBV)
    launch needs the viewpoint and region_static checks and their 95% coverage target; a timed close-up is never
    part of BC training. Region check flights start through run_autonomous, before those records exist.
    """
    support = bc_maneuver_support(config)
    if support is None:
        return
    if config["close_up"]["trigger_step"] >= 0:
        raise ValueError("BC flights never run a timed close-up; set close_up.trigger_step to -1")
    if config["inspection_mode"] == "segment_total_nbv":
        if not support["families"]["region_launch"]:
            raise ValueError("Component inspection is not available for this BC model. " + (support["reason"] or ""))
        _require_checked_region_target(config["segment_coverage_target"])


class FlightControl:
    """Apply durable commands at control-step boundaries while keeping Isaac responsive."""

    # ---- Lifecycle and command input ---------------------------------------------------------

    def __init__(self, root, *, session=None):
        """Bind the command file and install cooperative stop handlers on the main thread."""
        self.path = Path(root) / "control.json"
        self.session = session
        self.stop_requested = False
        self.pause_context = nullcontext
        self.handlers = {}
        self._consumed_flight_request = None
        self._operator_seen = set()
        self._operator_poll = self._operator_publish = 0.0
        self.operator_status = {}
        self.capture_status = {}
        self._capture_publish = 0.0
        self._input = None
        self.motion_reset = False
        self._ignore_requests_before_ns = time.time_ns()
        if threading.current_thread() is threading.main_thread():
            for name in ("SIGINT", "SIGTERM", "SIGUSR1"):
                sig = getattr(signal, name, None)
                if sig is not None:
                    self.handlers[sig] = signal.getsignal(sig)
                    signal.signal(sig, self._request_stop_from_signal)

    @staticmethod
    def request(root, command, **parameters):
        """Publish lifecycle state or a one-shot maneuver bound to the current episode and retreat."""
        if command not in CONTROL_COMMANDS:
            raise ValueError("Invalid control command")
        if command in {"start", "close_session"}:
            from interface.flight_session import request_session
            return request_session(root, command, **parameters)
        if command == "take_photo":
            if parameters:
                raise ValueError("Take photo has no parameters")
            return FlightControl.request_photo(root)
        if command in OPERATOR_COMMANDS:
            return FlightControl.request_operator(root, command, parameters)
        if command == "inspection_task":
            from autonomous.environment.segment_nbv_planner import normalize_inspection_command
            parameters = normalize_inspection_command(parameters)
        elif command == "region_history":
            from autonomous.environment.regional_inspection import normalize_history_command
            parameters = normalize_history_command(parameters)
        elif parameters:
            raise ValueError("This flight command has no parameters")
        path = Path(root) / "control.json"
        control = read_json(path, {"command": "resume"})
        if command in FLIGHT_COMMANDS:
            status = read_json(Path(root) / "status.json", {})
            latest = status.get("latest") or {}
            # Managed flights save config.json; a direct run_autonomous flight records its configuration in the
            # manifest, with the checkpoint as given and, under arguments, as the worker resolved it.
            config = read_json(Path(root) / "config.json")
            if config is None:
                manifest = read_json(Path(root) / "manifest.json", {}) or {}
                config, resolved = manifest.get("config"), (manifest.get("arguments") or {}).get("checkpoint")
                if isinstance(config, dict) and resolved:
                    config = {**config, "checkpoint": resolved}
            can_restore_total = (command == "inspection_task" and parameters.get("mode") == "total_nbv"
                                 and latest.get("inspection_mode") == "segment_total_nbv")
            allowed = available_flight_commands(
                status, operator=read_json(Path(root) / "operator_status.json", {}),
                lifecycle_command=control.get("command"), config=config, restore_total=can_restore_total,
            )
            support = bc_maneuver_support(config)
            if command not in allowed:
                if support and command in support["unsupported_commands"]:
                    from autonomous.behavior_cloning.p5_validate_flight import BC_ALWAYS_UNSUPPORTED

                    # A command no BC model flies has its own reason; otherwise a capability family is missing.
                    reason = (": " + BC_ALWAYS_UNSUPPORTED[command] if command in BC_ALWAYS_UNSUPPORTED
                              else ". " + support["reason"])
                    raise ValueError(f"{command} is not available for this flight{reason}")
                raise ValueError(f"{command} is unavailable in the current flight state")
            if support and command == "inspection_task" and parameters["mode"] == "segment_total_nbv":
                _require_checked_region_target(parameters["coverage_target"])
            control["flight_request"] = {
                "id": uuid.uuid4().hex, "command": command,
                "episode_id": latest["episode_id"], "abort_id": latest.get("abort_id", 0),
                **({"parameters": parameters} if command in {"inspection_task", "region_history"} else {}),
            }
        else:
            control["command"] = command
            control.pop("flight_request", None)
        control["at"] = time.time()
        atomic_json(path, control)
        return control.get("flight_request", {}).get("id")

    @staticmethod
    def request_photo(root):
        """Reserve one photo request across Dashboard, CLI and Isaac without queuing repeated clicks."""
        root = Path(root)
        state = read_json(root / "capture_status.json", {})
        command = read_json(root / "control.json", {}).get("command")
        if (not state.get("available") or state.get("state") != "running" or command in {"pause", "stop"}
                or time.time() - state.get("published_at", 0) > 10):
            raise ValueError(state.get("reason") or "Take photo requires a running camera-enabled flight")
        if state.get("busy"):
            raise ValueError("An RT/PT pair is being captured; wait until it finishes")
        request = {"id": uuid.uuid4().hex, "episode_id": state["episode_id"], "at": time.time()}
        try:
            with (root / "photo_request.json").open("x", encoding="utf-8") as stream:
                json.dump(request, stream)
        except FileExistsError as exc:
            raise ValueError("A photo is already queued or being captured") from exc
        return request["id"]

    def publish_capture(self, *, force=False, **state):
        """Expose photo readiness and saved results without changing flight control or automatic cadence."""
        force = force or any(self.capture_status.get(key) != value for key, value in state.items()
                             if key in {"state", "available", "episode_id", "busy"})
        self.capture_status.update(state, published_at=time.time())
        if force or time.monotonic() - self._capture_publish >= 0.2:
            atomic_json(self.path.parent / "capture_status.json", self.capture_status)
            self._capture_publish = time.monotonic()

    def consume_photo_request(self, episode):
        """Accept the reserved request once at a physical step boundary, rejecting stale episode requests."""
        try:
            request = read_json(self.path.parent / "photo_request.json")
        except json.JSONDecodeError:
            return None  # A different process is still writing its exclusive request file.
        if request is None:
            return None
        if (request.get("episode_id") != episode or request.get("at", 0) * 1e9 <= self._ignore_requests_before_ns
                or time.time() - request.get("at", 0) > 30 or not self.capture_status.get("available")):
            self.finish_photo(error="Photo request expired, flight changed or camera unavailable")
            return None
        self.publish_capture(force=True, busy=True, request_id=request["id"], error="")
        return request

    def finish_photo(self, *, record=None, error=""):
        """Keep the last successful photo identity and release the one-shot reservation after completion."""
        result = {}
        if record is not None:
            result["last_photo"] = {key: record[key] for key in (
                "capture_id", "captured_at", "episode_id", "control_step", "sim_time_s",
                "realtime_rgb", "pathtraced_rgb",
            )}
        self.publish_capture(force=True, busy=False, error=error, **result)
        (self.path.parent / "photo_request.json").unlink(missing_ok=True)

    @staticmethod
    def request_operator(root, command, parameters):
        """Queue a discrete request or replace a short-lived input, bound to one live manual session."""
        root = Path(root)
        state = read_json(root / "operator_status.json", {})
        lifecycle = read_json(root / "control.json", {})
        if (not state.get("enabled") or state.get("state") != "running"
                or lifecycle.get("command") in {"pause", "stop"}
                or time.time() - state.get("published_at", 0) > 5):
            raise ValueError("Manual controls require an active standalone Scripted flight")
        parameters = validate_operator_parameters(command, parameters, state)
        request = {"id": uuid.uuid4().hex, "command": command, "parameters": parameters,
                   "episode_id": state["episode_id"], "at": time.time(), "at_ns": time.time_ns()}
        if command == "manual_input":
            if not state.get("active"):
                raise ValueError("Take manual control before sending movement input")
            request.update(session=state["session"], expires_at=request["at"] + parameters.pop("duration_s"))
            atomic_json(root / "manual_input.json", request)
        else:
            # One file per discrete command avoids lost updates between GUI and CLI writers.
            folder = root / "operator_requests"
            folder.mkdir(exist_ok=True)
            atomic_json(folder / f"{time.time_ns():020d}_{request['id']}.json", request)
        return request["id"]

    def operator_requests(self):
        """Consume discrete commands once and poll held input without producing a heartbeat file history."""
        if time.monotonic() - self._operator_poll < 0.05:
            return [], self._input
        self._operator_poll = time.monotonic()
        requests = []
        for path in sorted((self.path.parent / "operator_requests").glob("*.json")):
            if path.name not in self._operator_seen:
                self._operator_seen.add(path.name)
                request = read_json(path, {})
                try:
                    if request.get("at_ns", 0) <= self._ignore_requests_before_ns:
                        raise ValueError("Request predates this flight or was interrupted by Pause")
                    if request.get("command") not in OPERATOR_COMMANDS - {"manual_input"}:
                        raise ValueError("Unknown operator command")
                    validate_operator_parameters(request["command"], request["parameters"], self.operator_status)
                    requests.append(request)
                except (ValueError, KeyError, TypeError) as exc:
                    self.acknowledge_operator(request, accepted=False, reason=str(exc))
        self._input = read_json(self.path.parent / "manual_input.json", None)
        if self._input:
            try:
                validate_operator_parameters("manual_input", self._input["parameters"], self.operator_status)
            except (ValueError, KeyError, TypeError):
                self._input = None
        return requests, self._input

    def publish_operator(self, state, *, force=False):
        """Publish the worker's authoritative controls state for the native panel and external CLI."""
        self.operator_status = {**state, "published_at": time.time()}
        if force or time.monotonic() - self._operator_publish >= 0.2:
            atomic_json(self.path.parent / "operator_status.json", self.operator_status)
            self._operator_publish = time.monotonic()

    def acknowledge_operator(self, request, *, accepted, reason=""):
        """Retain command outcomes; continuous input is represented by commanded actions in telemetry."""
        record = {**request, "accepted": accepted, "reason": reason, "applied_at": time.time()}
        with (self.path.parent / "operator_events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        self.operator_status["last_command"] = record

    def consume_flight_request(self):
        """Read a maneuver once; rejected or superseded requests are never retried after phase changes."""
        request = read_json(self.path, {}).get("flight_request")
        if not request or request.get("id") == self._consumed_flight_request:
            return None
        self._consumed_flight_request = request.get("id")
        return request

    def command(self):
        """Read the latest command; a process signal overrides it with an irreversible stop."""
        if self.session is not None and self.session.closing():
            self.session.publish("closing")
            return "stop"
        if self.stop_requested:
            return "stop"
        try:
            command = json.loads(self.path.read_text(encoding="utf-8")).get("command", "resume")
        except FileNotFoundError:
            command = "resume"
        if self.session is not None and self.session.state["state"] not in {"idle", "starting"}:
            self.session.publish("paused" if command == "pause" else "running")
        return command

    # ---- Control-step execution and responsive user pause ----------------

    def checkpoint(self, recorder):
        """Block at a paused step, service display updates and return whether flight may continue."""
        command = self.command()
        if command == "pause":
            self.consume_flight_request()
            self.motion_reset = True
            for request in self.operator_requests()[0]:
                self.acknowledge_operator(request, accepted=False, reason="Paused before command execution")
            with self.pause_context() as service_display:
                recorder.flush(state="paused")
                while command == "pause":
                    if service_display is not None:
                        service_display()
                    time.sleep(PAUSE_POLL_INTERVAL_S)
                    command = self.command()
            self._ignore_requests_before_ns = time.time_ns()
            self._input = None
        if command == "stop":
            return False
        if recorder.state == "paused":
            recorder.flush(state="running")
        return True


    # ---- Handler cleanup and signal callback ------------------------------------------------

    def close(self):
        """Restore every process signal handler replaced by this control instance."""
        try:
            try:
                if self.capture_status:
                    if (self.path.parent / "photo_request.json").exists():
                        self.finish_photo(error="Flight stopped before the photo completed")
                    self.publish_capture(force=True, state="closed", available=False)
            finally:
                if self.operator_status:
                    self.publish_operator({**self.operator_status, "state": "closed", "active": False}, force=True)
        finally:
            for sig, handler in self.handlers.items():
                signal.signal(sig, handler)

    def _request_stop_from_signal(self, *_):
        """Latch a stop request; saving and shutdown occur later at the worker's control boundary."""
        self.stop_requested = True
        if self.session is not None:
            atomic_json(self.session.directory / "close_session.json", {"at": time.time()})


def parse_command_parameters(args):
    """Decode live CLI values once; KEY=VALUE flags avoid nested JSON quoting in Windows PowerShell."""
    parameters = json.loads(args.get("command_params", "{}"))
    if not isinstance(parameters, dict):
        raise ValueError("--command-params must be a JSON object")
    for item in args.get("command_arg") or []:
        name, separator, value = item.partition("=")
        if not separator or not name or name in parameters:
            raise ValueError("--command-arg needs a unique KEY=VALUE")
        try:
            parameters[name] = (json.loads(value) if name in {"config", "enabled"} else
                                value.split(",") if name == "regions" else
                                value if name in {"mode", "planning_mode", "completion_rule"} else
                                [float(part) for part in value.split(",")] if name in {"move", "turn"}
                                else float(value))
        except ValueError as exc:
            raise ValueError(f"Invalid command argument: {name}") from exc
        if name == "enabled" and type(parameters[name]) is not bool:
            raise ValueError("enabled must be true or false")
    return parameters


def validate_operator_parameters(command, parameters, state):
    """Validate CPU-side units and finite limits before a request reaches the physical controller."""
    parameters = dict(parameters)
    fields = {
        "manual_speed": {"speed_mps", "turn_degps"},
        "lighting": {"lamp_brightness", "fill_brightness", *FILL_LIGHT_PARAMETERS},
        "manual_input": {"move", "turn", "duration_s"},
    }.get(command, set())
    if parameters.keys() - fields:
        raise ValueError(f"Unexpected parameters for {command}")
    if command in {"manual_speed", "lighting"} and not parameters:
        raise ValueError(f"{command} needs a setting")
    for name, value in parameters.items():
        if name in {"move", "turn"}:
            if (not isinstance(value, (list, tuple)) or len(value) != 3
                    or any(isinstance(v, bool) or not isinstance(v, (int, float))
                           or not math.isfinite(v) or abs(v) > 1 for v in value)):
                raise ValueError(f"{name} needs three normalized values in [-1, 1]")
            continue
        maximum = 2 if name in FILL_LIGHT_PARAMETERS else {"speed_mps": state.get("max_speed_mps", 0),
                   "turn_degps": state.get("max_turn_degps", 0), "duration_s": 2,
                   "lamp_brightness": 4, "fill_brightness": 2}[name]
        if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
                or not 0 <= value <= maximum or name in {"speed_mps", "turn_degps", "duration_s"} and value == 0):
            raise ValueError(f"{name} must be finite and within its allowed range (maximum {maximum})")
    if command == "manual_input":
        parameters.setdefault("move", [0, 0, 0])
        parameters.setdefault("turn", [0, 0, 0])
        parameters.setdefault("duration_s", 0.4)
    return parameters


def _require_checked_region_target(coverage_target):
    """A BC component task (at launch or in flight) uses only the coverage target its region checks measured."""
    from autonomous.behavior_cloning.p5_region_checks import REGION_COVERAGE_TARGET

    if coverage_target != REGION_COVERAGE_TARGET:
        raise ValueError(f"BC component inspection uses the checked {REGION_COVERAGE_TARGET:.0%} coverage target")
